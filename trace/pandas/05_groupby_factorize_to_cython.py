import numpy as np
import pandas as pd
from pandas._libs import groupby as libgroupby
from pandas.core import algorithms
from pandas.core.groupby.generic import SeriesGroupBy
from pandas.core.groupby.groupby import GroupBy
from pandas.core.groupby.grouper import _factorize_monotonic
from pandas.core.groupby.ops import BaseGrouper, WrappedCythonOp
from pandas.core.indexes.api import default_index
from pandas.core.internals.managers import SingleBlockManager

df = pd.DataFrame({"k": [3, 1, 3, 2, 1], "v": [1.0, 2.0, 3.0, 4.0, 5.0]})
gb = df.groupby("k")
# 따라가기: Grouping._cache
codes_ready_before_sum = "_codes_and_uniques" in gb._grouper.groupings[0]._cache
result = gb["v"].sum()
python_calls = []
applied = gb["v"].apply(lambda s: python_calls.append(len(s)) or s.sum())

sgb = gb["v"]
# 따라가기: GroupBy._grouper
grouper = sgb._grouper
# 따라가기: BaseGrouper.groupings
grouping = grouper.groupings[0]
assert isinstance(grouper, BaseGrouper) and grouper is gb._grouper
assert not codes_ready_before_sum
# 따라가기: Grouping._codes_and_uniques
cached_codes, cached_uniques = grouping._codes_and_uniques
assert cached_codes.tolist() == [2, 0, 2, 1, 0]

# 따라가기: GroupBy._cython_agg_general
out0 = GroupBy._cython_agg_general(sgb, "sum", numeric_only=False, min_count=0, skipna=True)
assert out0.equals(result)
# 따라가기: SeriesGroupBy._get_data_to_aggregate
mgr = SeriesGroupBy._get_data_to_aggregate(sgb, numeric_only=False, name="sum")
values = mgr.array
# 따라가기: BaseGrouper._cython_operation
out1 = BaseGrouper._cython_operation(grouper, values, "sum", axis=0, min_count=0, skipna=True)
assert np.array_equal(out1, result.to_numpy())
# 따라가기: BaseGrouper.is_monotonic
assert not grouper.is_monotonic

# 따라가기: Grouping.grouping_vector
keys = grouping.grouping_vector
# 따라가기: _factorize_monotonic
assert _factorize_monotonic(keys, True) is None
# 따라가기: algorithms.factorize
codes, uniques = algorithms.factorize(keys, sort=True, use_na_sentinel=True)
# 따라가기: algorithms.factorize_array
raw_codes, raw_uniques = algorithms.factorize_array(keys, use_na_sentinel=True)
# 따라가기: algorithms._get_hashtable_algo
hash_klass, hvalues = algorithms._get_hashtable_algo(keys)
assert hash_klass.__name__ == "Int64HashTable"
# 네이티브: pandas/_libs/hashtable_class_helper.pxi.in :: cdef class {{name}}HashTable(HashTable)
table = hash_klass(len(hvalues))
ht_uniques, ht_codes = table.factorize(hvalues, na_sentinel=-1, na_value=None, mask=None, ignore_na=True)
assert ht_codes.tolist() == raw_codes.tolist() == [0, 1, 0, 2, 1]
assert ht_uniques.tolist() == raw_uniques.tolist() == [3, 1, 2]
# 따라가기: algorithms.safe_sort
sorted_uniques, sorted_codes = algorithms.safe_sort(raw_uniques, raw_codes, use_na_sentinel=True, assume_unique=True, verify=False)
assert sorted_codes.tolist() == codes.tolist() == [2, 0, 2, 1, 0]
assert sorted_uniques.tolist() == uniques.tolist() == [1, 2, 3]
# 따라가기: Grouping.codes
assert np.array_equal(grouping.codes, codes)
# 따라가기: Grouping.uniques
assert np.array_equal(grouping.uniques, uniques)

# 따라가기: BaseGrouper.codes
assert np.array_equal(grouper.codes[0], codes)
# 따라가기: BaseGrouper.ids
comp_ids = grouper.ids
# 따라가기: BaseGrouper.ngroups
ngroups = grouper.ngroups
# 따라가기: BaseGrouper.result_index
assert grouper.result_index.equals(result.index) and ngroups == 3
# 따라가기: WrappedCythonOp
op = WrappedCythonOp(how="sum", has_dropped_na=grouper.has_dropped_na)
assert (op.kind, op.how) == ("aggregate", "sum")
# 따라가기: WrappedCythonOp.cython_operation
out2 = op.cython_operation(values=values, axis=0, min_count=0, comp_ids=comp_ids, ngroups=ngroups, skipna=True)
# 따라가기: WrappedCythonOp._cython_op_ndim_compat
out3 = op._cython_op_ndim_compat(values, min_count=0, ngroups=ngroups, comp_ids=comp_ids, mask=None, skipna=True)
# 따라가기: WrappedCythonOp._call_cython_op
out4 = op._call_cython_op(values[None, :], min_count=0, ngroups=ngroups, comp_ids=comp_ids, mask=None, result_mask=None, skipna=True)
assert np.array_equal(out2, out3) and np.array_equal(out3, out4[0])
# 따라가기: WrappedCythonOp._get_cython_function
func = WrappedCythonOp._get_cython_function("aggregate", "sum", values.dtype, True)
# 따라가기: WrappedCythonOp._CYTHON_FUNCTIONS
assert WrappedCythonOp._CYTHON_FUNCTIONS["aggregate"]["sum"] == "group_sum"
assert func is libgroupby.group_sum

out = np.empty((ngroups, 1), dtype=np.float64)
counts = np.zeros(ngroups, dtype=np.int64)
# 네이티브: pandas/_libs/groupby.pyx :: def group_sum(
libgroupby.group_sum(out=out, counts=counts, values=values[None, :].T, labels=comp_ids, min_count=0, mask=None, result_mask=None, is_datetimelike=False, initial=0, skipna=True)
assert out[:, 0].tolist() == result.tolist() == [7.0, 4.0, 4.0]
assert counts.tolist() == [2, 1, 2]

# 따라가기: SingleBlockManager.from_array
new_mgr = SingleBlockManager.from_array(out[:, 0], default_index(ngroups))
# 따라가기: SeriesGroupBy._wrap_agged_manager
res = sgb._wrap_agged_manager(new_mgr)
# 따라가기: GroupBy._wrap_aggregated_output
final = sgb._wrap_aggregated_output(res)
assert final.equals(result) and final.name == "v"

assert applied.equals(result)
assert len(python_calls) == ngroups and python_calls == [2, 1, 2]
