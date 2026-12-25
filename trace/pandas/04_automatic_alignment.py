import operator

import numpy as np
import pandas as pd
from pandas._libs import algos as libalgos
from pandas.core import base, generic
from pandas.core.array_algos import take
from pandas.core.arraylike import OpsMixin
from pandas.core.computation import expressions
from pandas.core.dtypes.concat import concat_compat
from pandas.core.indexes.base import Index, _maybe_try_sort
from pandas.core.ops import array_ops

s1 = pd.Series([10, 20, 30], index=[1, 2, 3])
s2 = pd.Series([1, 2, 3], index=[3, 4, 2])
result = s1 + s2

assert result.index.tolist() == [1, 2, 3, 4]
assert result.dtype == np.float64
assert np.isnan(result[1]) and np.isnan(result[4])

# 따라가기: OpsMixin.__add__
r_add = OpsMixin.__add__(s1, s2)
# 따라가기: pd.Series._arith_method
r_arith = pd.Series._arith_method(s1, s2, operator.add)
assert r_add.equals(result) and r_arith.equals(result)

# 따라가기: pd.Series._align_for_op
left_a, right_a = pd.Series._align_for_op(s1, s2)
assert not s1.index.equals(s2.index)
# 따라가기: generic.NDFrame.align
left_b, right_b = generic.NDFrame.align(s1, s2)
# 따라가기: generic.NDFrame._align_series
left_c, right_c, join_c = generic.NDFrame._align_series(s1, s2, join="outer")
assert left_a.equals(left_b) and left_b.equals(left_c)

# 따라가기: Index.join
join_index, lidx, ridx = s1.index.join(s2.index, how="outer", return_indexers=True)
# 따라가기: Index.is_monotonic_increasing
assert s1.index.is_monotonic_increasing and not s2.index.is_monotonic_increasing
assert s1.index.is_unique and s2.index.is_unique

# 따라가기: Index._join_via_get_indexer
j_index, j_lidx, j_ridx = Index._join_via_get_indexer(s1.index, s2.index, "outer", True)
# 따라가기: Index.union
union_index = s1.index.union(s2.index, sort=True)
# 따라가기: Index._union
union_values = Index._union(s1.index, s2.index, sort=True)
# 따라가기: Index.get_indexer
in_self = s1.index.get_indexer(s2.index)
# 따라가기: Index._engine
# 네이티브: pandas/_libs/index.pyx :: def get_indexer(self, ndarray values) -> np.ndarray:
in_self_native = s1.index._engine.get_indexer(s2.index._get_engine_target())
assert in_self.tolist() == in_self_native.tolist() == [2, -1, 1]
missing = (in_self == -1).nonzero()[0]
other_diff = s2.index._values.take(missing)
# 따라가기: concat_compat
combined = concat_compat((s1.index._values, other_diff))
# 따라가기: _maybe_try_sort
sorted_union = _maybe_try_sort(combined, True)
assert sorted_union.tolist() == union_values.tolist() == union_index.tolist() == [1, 2, 3, 4]

# 따라가기: Index.get_indexer_for
lidx_for = s1.index.get_indexer_for(union_index)
ridx_for = s2.index.get_indexer_for(union_index)
assert lidx.tolist() == j_lidx.tolist() == lidx_for.tolist() == [0, 1, 2, -1]
assert ridx.tolist() == j_ridx.tolist() == ridx_for.tolist() == [-1, 2, 0, 1]
assert join_index.equals(j_index) and join_index.equals(join_c)

# 따라가기: pd.Series._reindex_indexer
left = pd.Series._reindex_indexer(s1, join_index, lidx)
right = pd.Series._reindex_indexer(s2, join_index, ridx)
# 따라가기: take.take_nd
left_values = take.take_nd(s1._values, lidx, allow_fill=True, fill_value=None)
# 따라가기: take._take_preprocess_indexer_and_fill_value
out_dtype, fill_value, mask_info = take._take_preprocess_indexer_and_fill_value(
    s1._values, lidx, None, True
)
assert s1.dtype == np.int64 and out_dtype == np.float64 and np.isnan(fill_value)
assert mask_info[1]
# 따라가기: take._get_take_nd_function
func = take._get_take_nd_function(1, s1._values.dtype, out_dtype, axis=0, mask_info=mask_info)
# 네이티브: pandas/_libs/algos_take_helper.pxi.in :: def take_1d_{{name}}_{{dest}}
assert func is libalgos.take_1d_int64_float64
out = np.empty(len(lidx), dtype=out_dtype)
func(s1._values, lidx, out, fill_value, allow_fill=True)
assert np.array_equal(out, left_values, equal_nan=True)
assert np.array_equal(left._values, out, equal_nan=True)
assert left.dtype == np.float64 and right.dtype == np.float64

# 따라가기: base.IndexOpsMixin._arith_method
r_base = base.IndexOpsMixin._arith_method(left, right, operator.add)
# 따라가기: array_ops.arithmetic_op
res_values = array_ops.arithmetic_op(left._values, right._values, operator.add)
# 따라가기: array_ops._na_arithmetic_op
res_na = array_ops._na_arithmetic_op(left._values, right._values, operator.add)
# 따라가기: expressions.evaluate
res_eval = expressions.evaluate(operator.add, left._values, right._values)
res_np = operator.add(left._values, right._values)
assert np.array_equal(res_values, res_np, equal_nan=True)
assert np.array_equal(res_na, res_eval, equal_nan=True)

# 따라가기: pd.Series._construct_result
final = left._construct_result(res_values, name=None, other=right)
assert final.equals(result) and r_base.equals(result)
