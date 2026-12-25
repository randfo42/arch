import numpy as np
from numpy._core import _methods, fromnumeric

a = np.arange(12, dtype=np.float64).reshape(3, 4)
s = np.sum(a, axis=0)
s_method = a.sum(axis=0)
m = a.mean(axis=1)
m_func = np.mean(a, axis=1)

# 따라가기: fromnumeric.sum
s1 = np.sum._implementation(a, axis=0)
# 따라가기: fromnumeric._wrapreduction
s2 = fromnumeric._wrapreduction(
    a, np.add, "sum", 0, None, None,
    keepdims=np._NoValue, initial=np._NoValue, where=np._NoValue,
)
# 네이티브: numpy/_core/src/umath/ufunc_object.c :: ufunc_reduce
# 네이티브: numpy/_core/src/umath/ufunc_object.c :: PyUFunc_GenericReduction
# 네이티브: numpy/_core/src/umath/ufunc_object.c :: PyUFunc_Reduce
# 네이티브: numpy/_core/src/umath/reduction.c :: PyUFunc_ReduceWrapper
# 네이티브: numpy/_core/src/umath/ufunc_object.c :: reduce_loop
s3 = np.add.reduce(a, 0, None, None)
assert np.array_equal(s, s1) and np.array_equal(s, s2) and np.array_equal(s, s3)
assert s.tolist() == [12.0, 15.0, 18.0, 21.0]

reduce_descrs = np.add.resolve_dtypes((None, a.dtype, None), reduction=True)
assert reduce_descrs == (np.dtype("f8"), np.dtype("f8"), np.dtype("f8"))
# 따라가기: np.add.identity
add_identity = np.add.identity
assert add_identity == 0

where_mask = a > 3
s_where = np.sum._implementation(a, axis=0, where=where_mask)
assert np.array_equal(s_where, np.add.reduce(a, 0, None, None, where=where_mask))
assert s_where.tolist() == [12.0, 14.0, 16.0, 18.0]
assert np.add.reduce(a, 0, None, None, initial=100.0).tolist() == [112.0, 115.0, 118.0, 121.0]
assert np.add.reduce(a, 0, None, None, True).shape == (1, 4)
assert np.add.accumulate(a, axis=0)[-1].tolist() == s.tolist()
assert np.add.reduceat(a[0], [0, 2]).tolist() == [1.0, 5.0]

# 네이티브: numpy/_core/src/multiarray/methods.c :: array_sum
# 네이티브: numpy/_core/src/multiarray/methods.c :: NPY_FORWARD_NDARRAY_METHOD
# 따라가기: _methods._sum
s4 = _methods._sum(a, 0)
# 따라가기: _methods.umr_sum
s5 = _methods.umr_sum(a, 0, None, None, False, np._NoValue, True)
assert _methods.umr_sum == np.add.reduce
assert np.array_equal(s_method, s4) and np.array_equal(s_method, s5)

# 따라가기: fromnumeric.mean
m2 = np.mean._implementation(a, axis=1)
# 네이티브: numpy/_core/src/multiarray/methods.c :: array_mean
m_slot = np.ndarray.mean(a, axis=1)
# 따라가기: _methods._mean
m1 = _methods._mean(a, axis=1)
arr = np.asanyarray(a)
assert arr is a
# 따라가기: _methods._count_reduce_items
rcount = _methods._count_reduce_items(arr, 1, keepdims=False, where=True)
assert type(rcount) is np.intp and rcount == 4
row_sums = _methods.umr_sum(arr, 1, None, None, False, where=True)
# 따라가기: _methods.um.true_divide
m3 = _methods.um.true_divide(row_sums, rcount, out=row_sums, casting="unsafe", subok=False)
assert m3 is row_sums
for m_step in (m_func, m2, m_slot, m1, m3):
    assert np.array_equal(m, m_step)
assert m.tolist() == [1.5, 5.5, 9.5]

n = 10**6
tenths32 = np.full(n, 0.1, dtype=np.float32)
exact = n * float(np.float32(0.1))
# 네이티브: numpy/_core/src/umath/ufunc_object.c :: try_reduce_contiguous
# 네이티브: numpy/_core/src/umath/loops_arithm_fp.dispatch.c.src :: NPY_CPU_DISPATCH_CURFX(@TYPE@_@kind@)
# 네이티브: numpy/_core/src/umath/loops_utils.h.src :: @TYPE@_pairwise_sum
pairwise_total = np.add.reduce(tenths32)
sequential_total = np.add.accumulate(tenths32)[-1]
assert pairwise_total.dtype == sequential_total.dtype == np.float32
assert abs(float(pairwise_total) - exact) < 1.0
assert abs(float(sequential_total) - exact) > 100.0

# 따라가기: np.minimum.identity
minimum_identity = np.minimum.identity
assert minimum_identity is None
assert np.add.reduce(np.array([])) == 0.0
assert np.minimum.reduce(np.array([]), initial=np.inf) == np.inf
try:
    np.minimum.reduce(np.array([]))
except ValueError as e:
    assert "zero-size array to reduction operation minimum which has no identity" in str(e)
else:
    raise AssertionError
