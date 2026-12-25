import ctypes
import json
import sys

import numpy as np
import xgboost as xgb
from xgboost import core, data

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 5)).astype(np.float32)
y = (X[:, 0] + X[:, 1] > 0).astype(np.float32)
qdm = xgb.QuantileDMatrix(X, label=y, max_bin=16)
assert type(qdm.handle) is ctypes.c_void_p and qdm.max_bin == 16


# 따라가기: core.SingleBatchInternalIter
class CountingIter(core.SingleBatchInternalIter):
    def __init__(self, **kwargs):
        self.events = []
        super().__init__(**kwargs)

    def reset(self):
        self.events.append("reset")
        super().reset()

    def next(self, input_data):
        staged = self._temporary_data is not None
        has_batch = super().next(input_data)
        self.events.append(("batch", staged) if has_batch else "end")
        return has_batch


it = CountingIter(data=X, label=y)
assert isinstance(it, xgb.DataIter) and it.kwargs == {"data": X, "label": y} and it._release is False
# 따라가기: core.DataIter.proxy
proxy = it.proxy
assert type(proxy) is core._ProxyDMatrix and type(proxy.handle) is ctypes.c_void_p and proxy.handle.value
# 따라가기: core.DataIter.get_callbacks
reset_callback, next_callback = it.get_callbacks(True)
assert isinstance(reset_callback, ctypes._CFuncPtr) and isinstance(next_callback, ctypes._CFuncPtr)
# 따라가기: core.make_jcargs
config = core.make_jcargs(nthread=qdm.nthread, missing=qdm.missing, max_bin=qdm.max_bin, max_quantile_blocks=None)
assert json.loads(config.replace(b"NaN", b"null"))["max_bin"] == 16
raw_handle = ctypes.c_void_p()
python_calls_inside_c_call = []
sys.setprofile(lambda frame, event, arg: event == "call" and python_calls_inside_c_call.append(frame.f_code))
# 네이티브: src/c_api/c_api.cc :: XGQuantileDMatrixCreateFromCallback
# 네이티브: src/data/data.cc :: new data::IterativeDMatrix(iter, proxy, ref, reset, next, missing, nthread, max_bin)
# 네이티브: src/data/iterative_dmatrix.cc :: IterativeDMatrix::IterativeDMatrix
# 네이티브: src/data/proxy_dmatrix.h :: reset_(iter_)
# 네이티브: src/data/proxy_dmatrix.h :: next_(iter_)
# 네이티브: src/data/iterative_dmatrix.cc :: void IterativeDMatrix::InitFromCPU
# 네이티브: src/data/quantile_dmatrix.cc :: void GetDataShape
# 네이티브: src/data/quantile_dmatrix.cc :: void MakeSketches
# 네이티브: src/common/quantile.cc :: HostSketchContainer::PushAdapterBatch
# 네이티브: src/common/quantile.cc :: HistogramCuts HostSketchContainer::MakeCuts
# 네이티브: src/data/gradient_index.cc :: GHistIndexMatrix::GHistIndexMatrix(MetaInfo const &info, common::HistogramCuts &&cuts
# 네이티브: src/data/gradient_index.h :: void PushAdapterBatch(
# 네이티브: src/data/gradient_index.cc :: void GHistIndexMatrix::PushAdapterBatchColumns
ret = core._LIB.XGQuantileDMatrixCreateFromCallback(
    None, proxy.handle, None, reset_callback, next_callback, config, ctypes.byref(raw_handle)
)
sys.setprofile(None)
# 따라가기: core.DataIter.reraise
it.reraise()
core._check_call(ret)
constructor_first_batch = ["reset", ("batch", False)]
get_data_shape = ["end", "reset"]
make_sketches, push_ghist_index, push_columns = ([("batch", True), "end", "reset"] for _ in range(3))
assert it.events == constructor_first_batch + get_data_shape + make_sketches + push_ghist_index + push_columns
assert sum(1 for e in it.events if e[0] == "batch") == 4 and it.events.count("reset") == 5

# 따라가기: core.DataIter._reset_wrapper
# 따라가기: core.DataIter._next_wrapper
# 따라가기: data._proxy_transform
# 따라가기: data.dispatch_proxy_set_data
# 따라가기: core._ProxyDMatrix._ref_data_from_array
# 따라가기: core.DMatrix.set_label
callback_chain = [
    core.DataIter._reset_wrapper,
    core.DataIter._next_wrapper,
    data._proxy_transform,
    data.dispatch_proxy_set_data,
    core._ProxyDMatrix._ref_data_from_array,
    core.DMatrix.set_label,
]
first_seen = [python_calls_inside_c_call.index(f.__code__) for f in callback_chain]
assert first_seen == sorted(first_seen)
assert python_calls_inside_c_call.count(data._proxy_transform.__code__) == 1
# 네이티브: src/c_api/c_api.cc :: XGProxyDMatrixSetDataDense
assert python_calls_inside_c_call.count(core._ProxyDMatrix._ref_data_from_array.__code__) == 4
# 네이티브: src/c_api/c_api.cc :: XGDMatrixSetInfoFromInterface
assert python_calls_inside_c_call.count(core.DMatrix.set_label.__code__) == 4

n_rows = core.c_bst_ulong()
# 네이티브: src/c_api/c_api.cc :: XGDMatrixNumRow
core._check_call(core._LIB.XGDMatrixNumRow(raw_handle, ctypes.byref(n_rows)))
assert n_rows.value == qdm.num_row() == 200 and raw_handle.value != qdm.handle.value
direct_qdm = xgb.QuantileDMatrix(raw_handle)
assert direct_qdm.handle is raw_handle

# 따라가기: xgb.QuantileDMatrix.get_quantile_cut
indptr, cut_values = qdm.get_quantile_cut()
assert indptr.dtype == np.uint64 and indptr.size == X.shape[1] + 1 and cut_values.dtype == np.float32
bins_per_feature = np.diff(indptr) - 1
assert np.all(bins_per_feature <= 16) and np.all(np.isneginf(cut_values[indptr[:-1].astype(np.int64)]))
assert np.array_equal(direct_qdm.get_quantile_cut()[1], cut_values) and np.array_equal(direct_qdm.get_label(), y)

booster = xgb.train({"tree_method": "hist", "max_bin": 16}, qdm, 2)
assert booster.num_boosted_rounds() == 2 and booster.predict(qdm).shape == (200,)

try:
    # 네이티브: src/data/quantile_dmatrix.h :: InvalidTreeMethod
    xgb.train({"tree_method": "exact"}, qdm, 1)
except xgb.core.XGBoostError as e:
    exact_error = str(e)
else:
    raise AssertionError
assert "Only `hist` tree method can use `QuantileDMatrix`." in exact_error
