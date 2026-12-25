import numpy as np
from numpy._core import fromnumeric
from numpy.lib import _stride_tricks_impl

a = np.arange(12, dtype=np.int64)
b = np.reshape(a, (3, 4))
strided = np.lib.stride_tricks.as_strided(a, shape=(3, 4), strides=(32, 8))

# 네이티브: numpy/_core/src/multiarray/multiarraymodule.c :: array_arange
# 네이티브: numpy/_core/src/multiarray/ctors.c :: PyArray_ArangeObj
a_direct = np.arange(12, dtype=np.int64)
assert a.flags.owndata and a.base is None
assert a.shape == (12,) and a.strides == (8,) and a.dtype.itemsize == 8 and a.nbytes == 96

assert np.reshape is fromnumeric.reshape
assert type(np.reshape) is np._core._multiarray_umath._ArrayFunctionDispatcher
# 네이티브: numpy/_core/src/multiarray/arrayfunction_override.c :: dispatcher_vectorcall
b_public = fromnumeric.reshape(a, (3, 4))
# 따라가기: fromnumeric._reshape_dispatcher
relevant_args = fromnumeric._reshape_dispatcher(a, (3, 4))
assert relevant_args == (a,)
# 따라가기: fromnumeric.reshape
b_impl = fromnumeric.reshape._implementation(a, (3, 4))
# 따라가기: fromnumeric._wrapfunc
b_wrap = fromnumeric._wrapfunc(a, "reshape", (3, 4), order="C")
# 따라가기: np.ndarray.reshape
# 네이티브: numpy/_core/src/multiarray/methods.c :: array_reshape
# 네이티브: numpy/_core/src/multiarray/shape.c :: _reshape_with_copy_arg
# 네이티브: numpy/_core/src/multiarray/ctors.c :: PyArray_NewFromDescr_int
b_method = np.ndarray.reshape(a, (3, 4), order="C")
for b_step in (b_public, b_impl, b_wrap, b_method, a.reshape(3, 4)):
    assert np.array_equal(b_step, b)
    assert b_step.base is a

assert b.shape == (3, 4) and b.ndim == 2
# 따라가기: np.ndarray.strides
assert b.strides == (4 * b.itemsize, b.itemsize) == (32, 8)
assert b.dtype == a.dtype and b.itemsize == a.itemsize and b.nbytes == a.nbytes
assert b.base is a
# 따라가기: np.ndarray.flags
assert not b.flags.owndata and b.flags.c_contiguous and b.flags.writeable
# 따라가기: np.ndarray.__array_interface__
buffer_address = a.__array_interface__["data"][0]
assert b.__array_interface__["data"][0] == buffer_address
# 따라가기: np.ndarray.ctypes
assert a.ctypes.data == b.ctypes.data == buffer_address
assert np.shares_memory(a, b)

raw_bytes = a.tobytes()
for i in range(3):
    for j in range(4):
        byte_offset = i * b.strides[0] + j * b.strides[1]
        element = np.frombuffer(raw_bytes, dtype=np.int64, count=1, offset=byte_offset)[0]
        assert element == b[i, j]
        assert int.from_bytes(a.data.cast("B")[byte_offset:byte_offset + 8], "little", signed=True) == b[i, j]

b[1, 2] = -100
assert a[1 * 4 + 2] == -100
b[1, 2] = 6

# 따라가기: np.ndarray
# 네이티브: numpy/_core/src/multiarray/arrayobject.c :: array_new
header_only = np.ndarray(shape=(3, 4), dtype=np.int64, buffer=a)
assert header_only.base is a and not header_only.flags.owndata
assert header_only.strides == b.strides
assert header_only.__array_interface__["data"][0] == buffer_address
assert np.array_equal(header_only, b)

# 따라가기: _stride_tricks_impl.as_strided
strided_direct = _stride_tricks_impl.as_strided(a, shape=(3, 4), strides=(32, 8))
for s in (strided, strided_direct):
    assert np.array_equal(s, b) and s.ctypes.data == buffer_address

base = np.array(a, copy=None, subok=False)
assert base is a
interface = dict(base.__array_interface__)
interface["shape"] = (3, 4)
interface["strides"] = (32, 8)
# 따라가기: _stride_tricks_impl.DummyArray
dummy = _stride_tricks_impl.DummyArray(interface, base=base)
# 네이티브: numpy/_core/src/multiarray/ctors.c :: PyArray_FromInterface
from_interface = np.asarray(dummy)
from_interface._set_dtype(base.dtype)
# 따라가기: _stride_tricks_impl._maybe_view_as_subclass
view = _stride_tricks_impl._maybe_view_as_subclass(base, from_interface)
assert view.base is dummy and dummy.base is a
assert type(strided.base) is _stride_tricks_impl.DummyArray and strided.base.base is a
assert view.strides == strided.strides == b.strides
assert view.ctypes.data == buffer_address and np.array_equal(view, b)

view[0, 0] = 99
assert a[0] == 99 and b[0, 0] == 99
view[0, 0] = 0

try:
    # 네이티브: numpy/_core/src/multiarray/shape.c :: _fix_unknown_dimension
    # 네이티브: numpy/_core/src/multiarray/shape.c :: raise_reshape_size_mismatch
    np.reshape(a, (5, 3))
    raise AssertionError("reshape should fail")
except ValueError as err:
    assert str(err) == "cannot reshape array of size 12 into shape (5,3)"

assert np.array_equal(a, a_direct)
