import numpy as np
from numpy._core import fromnumeric
from numpy.lib import _stride_tricks_impl

a = np.arange(6, dtype=np.int64).reshape(2, 3)
t = a.T
t_func = np.transpose(a)
bc = np.broadcast_to(np.arange(3), (2, 3))

# 따라가기: fromnumeric.transpose
t1 = fromnumeric.transpose(a)
# 따라가기: fromnumeric._wrapfunc
t2 = fromnumeric._wrapfunc(a, "transpose", None)
# 네이티브: numpy/_core/src/multiarray/methods.c :: array_transpose
# 네이티브: numpy/_core/src/multiarray/shape.c :: PyArray_Transpose
# 네이티브: numpy/_core/src/multiarray/ctors.c :: PyArray_NewFromDescrAndBase
# 네이티브: numpy/_core/src/multiarray/ctors.c :: PyArray_SetBaseObject
t3 = np.ndarray.transpose(a)
# 네이티브: numpy/_core/src/multiarray/getset.c :: array_transpose_get
t4 = a.T

data_ptr = a.__array_interface__["data"][0]
for view in (t, t_func, t1, t2, t3, t4):
    assert view.shape == (3, 2)
    # 따라가기: ndarray.strides
    assert view.strides == a.strides[::-1] == (8, 24)
    assert view.__array_interface__["data"][0] == data_ptr
    assert view.base is a.base
    assert np.shares_memory(view, a)

assert a.flags.c_contiguous and not a.flags.f_contiguous
# 따라가기: ndarray.flags
assert t.flags.f_contiguous and not t.flags.c_contiguous

# 네이티브: numpy/_core/src/multiarray/multiarraymodule.c :: array_ascontiguousarray
t_c = np.ascontiguousarray(t)
assert t_c.flags.c_contiguous and t_c.strides == (16, 8)
assert t_c.base is None and not np.shares_memory(t_c, a)
assert np.ascontiguousarray(a) is a

# 네이티브: numpy/_core/src/multiarray/shape.c :: _reshape_with_copy_arg
a_flat = a.reshape(-1)
# 네이티브: numpy/_core/src/multiarray/shape.c :: _attempt_nocopy_reshape
t_flat = t.reshape(-1)
assert np.shares_memory(a_flat, a)
assert not np.shares_memory(t_flat, a)
assert t_flat.tolist() == [0, 3, 1, 4, 2, 5]
try:
    t.reshape(-1, copy=False)
except ValueError as e:
    assert "Unable to avoid creating a copy" in str(e)
else:
    raise AssertionError

row = np.arange(3)
# 따라가기: _stride_tricks_impl.broadcast_to
bc1 = _stride_tricks_impl.broadcast_to(row, (2, 3))
# 따라가기: _stride_tricks_impl._broadcast_to
bc2 = _stride_tricks_impl._broadcast_to(row, (2, 3), subok=False, readonly=True)
# 네이티브: numpy/_core/src/multiarray/nditer_pywrap.c :: npyiter_init
it = np.nditer(
    (row,), flags=["multi_index", "refs_ok", "zerosize_ok"],
    op_flags=["readonly"], itershape=(2, 3), order="C")
with it:
    # 네이티브: numpy/_core/src/multiarray/nditer_api.c :: NpyIter_GetIterView
    # 따라가기: np.nditer.itviews
    bc_view = it.itviews[0]
# 따라가기: _stride_tricks_impl._maybe_view_as_subclass
bc3 = _stride_tricks_impl._maybe_view_as_subclass(row, bc_view)

for b in (bc1, bc2, bc3):
    assert b.shape == (2, 3) and b.strides == (0, 8)
    assert b.base is row
    assert not b.flags.writeable
    assert b.tolist() == bc.tolist() == [[0, 1, 2], [0, 1, 2]]
assert bc.strides == (0, 8) and not bc.flags.writeable
try:
    bc[0, 0] = 99
except ValueError as e:
    assert "read-only" in str(e)
else:
    raise AssertionError

series = np.arange(5, dtype=np.int64)
windows = np.lib.stride_tricks.sliding_window_view(series, 3)
# 따라가기: _stride_tricks_impl.sliding_window_view
w1 = _stride_tricks_impl.sliding_window_view(series, 3)
# 따라가기: _stride_tricks_impl.as_strided
w2 = _stride_tricks_impl.as_strided(series, shape=(3, 3), strides=(8, 8), writeable=False)
for w in (windows, w1, w2):
    assert w.shape == (3, 3) and w.strides == (8, 8)
    assert not w.flags.writeable and np.shares_memory(w, series)
    assert w.tolist() == [[0, 1, 2], [1, 2, 3], [2, 3, 4]]
# 따라가기: _stride_tricks_impl.DummyArray
assert isinstance(w2.base, _stride_tricks_impl.DummyArray) and w2.base.base is series

# 따라가기: _stride_tricks_impl.broadcast_shapes
assert _stride_tricks_impl.broadcast_shapes(a.shape, row.shape) == (2, 3)
# 따라가기: _stride_tricks_impl._broadcast_shape
assert _stride_tricks_impl._broadcast_shape(*(np.empty(x, dtype=_stride_tricks_impl._size0_dtype) for x in (a.shape, row.shape))) == (2, 3)
# 네이티브: numpy/_core/src/multiarray/iterators.c :: arraymultiter_new
multi = np.broadcast(a, row)
assert multi.shape == (2, 3) and multi.numiter == 2 and multi.size == 6
assert (a + row).shape == multi.shape
