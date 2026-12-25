import ctypes
import json

import numpy as np
import xgboost as xgb
from xgboost import _data_utils, core, data

X = np.arange(12, dtype=np.float32).reshape(4, 3)
y = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32)
dtrain = xgb.DMatrix(X, label=y)
assert type(dtrain.handle) is ctypes.c_void_p and not hasattr(dtrain, "data")

# 따라가기: data.dispatch_data_backend
handle1, names1, types1 = data.dispatch_data_backend(
    data=X, missing=dtrain.missing, threads=dtrain.nthread, feature_names=None, feature_types=None
)
# 따라가기: data._from_numpy_array
handle2, names2, types2 = data._from_numpy_array(
    data=X, missing=dtrain.missing, nthread=dtrain.nthread, feature_names=None, feature_types=None
)
assert type(handle1) is type(handle2) is ctypes.c_void_p and handle1.value != handle2.value
assert names1 is names2 is types1 is types2 is None

# 따라가기: _data_utils.array_interface
x_interface = _data_utils.array_interface(X)
x_pointer, x_readonly = json.loads(x_interface)["data"]
assert x_pointer == X.__array_interface__["data"][0] == X.ctypes.data and x_readonly is False
assert json.loads(x_interface)["shape"] == [4, 3] and json.loads(x_interface)["typestr"] == "<f4"
# 따라가기: core.make_jcargs
dense_config = core.make_jcargs(missing=float(dtrain.missing), nthread=int(dtrain.nthread))
assert json.loads(dense_config.replace(b"NaN", b"null")) == {"missing": None, "nthread": -1}
raw_handle = ctypes.c_void_p()
# 네이티브: src/c_api/c_api.cc :: XGDMatrixCreateFromDense
# 네이티브: src/data/adapter.h :: class ArrayAdapter
# 네이티브: src/data/data.cc :: new data::SimpleDMatrix(adapter, missing, nthread)
# 네이티브: src/data/simple_dmatrix.cc :: SimpleDMatrix::SimpleDMatrix(AdapterT* adapter
core._check_call(core._LIB.XGDMatrixCreateFromDense(x_interface, dense_config, ctypes.byref(raw_handle)))
assert raw_handle.value is not None and raw_handle.value != dtrain.handle.value

# 따라가기: xgb.DMatrix.set_info
xgb.DMatrix.set_info(dtrain, label=y)
# 따라가기: xgb.DMatrix.set_label
xgb.DMatrix.set_label(dtrain, y)
# 따라가기: data.dispatch_meta_backend
data.dispatch_meta_backend(dtrain, y, "label", "float")
# 따라가기: data._meta_from_numpy
data._meta_from_numpy(y, "label", "float", dtrain.handle)
y_interface = _data_utils.array_interface(y)
assert json.loads(y_interface)["data"][0] == y.ctypes.data and json.loads(y_interface)["shape"] == [4]
# 네이티브: src/c_api/c_api.cc :: XGDMatrixSetInfoFromInterface
# 네이티브: src/data/data.cc :: void MetaInfo::SetInfoFromHost
core._check_call(core._LIB.XGDMatrixSetInfoFromInterface(raw_handle, core.c_str("label"), y_interface))

n_rows = core.c_bst_ulong()
# 네이티브: src/c_api/c_api.cc :: XGDMatrixNumRow
core._check_call(core._LIB.XGDMatrixNumRow(raw_handle, ctypes.byref(n_rows)))
assert n_rows.value == dtrain.num_row() == 4 and dtrain.num_col() == 3

# 따라가기: xgb.DMatrix.get_label
label_back = dtrain.get_label()
label_ref = ctypes.c_char_p()
# 네이티브: src/c_api/c_api.cc :: XGDMatrixGetInfoRef
core._check_call(core._LIB.XGDMatrixGetInfoRef(raw_handle, core.c_str("label"), ctypes.byref(label_ref)))
label_interface = json.loads(label_ref.value)
assert label_interface["shape"] == [4] and label_interface["data"][0] != y.ctypes.data
# 따라가기: _data_utils.from_array_interface
raw_label_back = _data_utils.from_array_interface(label_interface)
assert np.array_equal(raw_label_back, y) and np.array_equal(label_back, y)

short_label = np.zeros(3, dtype=np.float32)
try:
    dtrain.set_label(short_label)
except xgb.core.XGBoostError as e:
    user_error = str(e)
else:
    raise AssertionError
assert "Invalid size for `label`" in user_error and "n_samples:4" in user_error

# 네이티브: src/data/data.cc :: CopyTensorInfoImpl(ctx, arr, &this->labels)
# 네이티브: src/data/data.cc :: void ReshapeInfo
ret = core._LIB.XGDMatrixSetInfoFromInterface(
    raw_handle, core.c_str("label"), _data_utils.array_interface(short_label)
)
assert ret == -1
# 네이티브: src/c_api/c_api_error.cc :: XGBGetLastError
last_error = core._LIB.XGBGetLastError()
assert type(last_error) is bytes and b"Invalid size for `label`" in last_error
# 따라가기: core._check_call
try:
    core._check_call(ret)
except xgb.core.XGBoostError as e:
    assert type(e) is xgb.core.XGBoostError and str(e) == last_error.decode()
else:
    raise AssertionError
assert dtrain.num_row() == 4 and np.array_equal(dtrain.get_label(), short_label)
dtrain.set_label(y)
assert np.array_equal(dtrain.get_label(), y)
