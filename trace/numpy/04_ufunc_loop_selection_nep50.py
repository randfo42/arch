import warnings

import numpy as np
from numpy._core._exceptions import _UFuncInputCastingError, _UFuncOutputCastingError

a = np.arange(4, dtype=np.int32)
b = np.ones(4, dtype=np.float32)
out = a + b

# 네이티브: numpy/_core/src/multiarray/number.c :: .nb_add = array_add,
# 네이티브: numpy/_core/src/multiarray/number.c :: PyArray_GenericBinaryFunction(m1, m2, n_ops.add)
out_slot = np.ndarray.__add__(a, b)
# 네이티브: numpy/_core/src/umath/ufunc_object.c :: ufunc_generic_vectorcall
# 네이티브: numpy/_core/src/umath/ufunc_object.c :: ufunc_generic_fastcall
# 네이티브: numpy/_core/src/umath/dispatching.cpp :: promote_and_get_ufuncimpl
# 네이티브: numpy/_core/src/umath/loops_arithm_fp.dispatch.c.src :: NPY_CPU_DISPATCH_CURFX(@TYPE@_@kind@)
out_ufunc = np.add(a, b)
assert np.array_equal(out, out_slot) and np.array_equal(out, out_ufunc)

# 따라가기: np.add.nargs
assert (np.add.nin, np.add.nout, np.add.nargs) == (2, 1, 3)
# 따라가기: np.add.types
registered_loops = np.add.types
assert "ff->f" in registered_loops and "dd->d" in registered_loops
assert not any(t.startswith("if") for t in registered_loops)

# 네이티브: numpy/_core/src/umath/ufunc_object.c :: py_resolve_dtypes_generic
# 따라가기: np.add.resolve_dtypes
chosen = np.add.resolve_dtypes((a.dtype, b.dtype, None))
assert chosen == (np.dtype(np.float64),) * 3
assert out.dtype == chosen[2] == np.result_type(a, b) == np.promote_types(np.int32, np.float32)
assert not np.can_cast(np.int32, np.float32, casting="safe")
assert np.can_cast(np.int32, np.float64, casting="safe")

loop_dd = "".join(c.char for c in chosen[:2]) + "->" + chosen[2].char
assert loop_dd == "dd->d" and loop_dd in registered_loops

forced_ff = np.add.resolve_dtypes((a.dtype, b.dtype, None), signature=(np.float32, np.float32, np.float32))
assert forced_ff == (np.dtype(np.float32),) * 3
out_ff = np.add(a, b, signature="ff->f")
assert out_ff.dtype == np.float32
assert np.add(a, b, dtype=np.float32).dtype == np.float32

try:
    np.add(a, b, dtype=np.float32, casting="safe")
    raise AssertionError
except _UFuncInputCastingError as e:
    assert isinstance(e, TypeError)

out_buffer = np.empty(4, dtype=np.float64)
assert np.add(a, b, out=out_buffer) is out_buffer

try:
    np.add(a, b, out=np.empty(4, dtype=np.int32))
    raise AssertionError
# 따라가기: _UFuncOutputCastingError
except _UFuncOutputCastingError as e:
    assert isinstance(e, TypeError)
    # 따라가기: e.casting
    assert e.casting == "same_kind"

u8 = np.arange(3, dtype=np.uint8)
# 네이티브: numpy/_core/src/umath/ufunc_object.c :: npy_mark_tmp_array_if_pyscalar
assert (u8 + 2).dtype == np.uint8
assert np.add.resolve_dtypes((u8.dtype, int, None)) == (np.dtype(np.uint8),) * 3
assert np.result_type(np.uint8, 2) == np.uint8
assert np.result_type(np.uint8, np.int64(2)) == np.int64
assert (u8 + np.int64(2)).dtype == np.int64
assert type(np.float32(3) + 3.0) is np.float32

try:
    # 네이티브: numpy/_core/src/multiarray/arraytypes.c.src :: @TYPE@_safe_pyint_setitem
    np.array([1], np.uint8) + 300
    raise AssertionError
except OverflowError as e:
    assert "out of bounds for uint8" in str(e)

scalar = np.uint8(255)
# 네이티브: numpy/_core/src/umath/scalarmath.c.src :: .nb_add = (binaryfunc)@name@_add,
assert type(scalar).__add__ is not np.ndarray.__add__
with warnings.catch_warnings(record=True) as scalar_warnings:
    warnings.simplefilter("always")
    # 네이티브: numpy/_core/src/umath/scalarmath.c.src :: @name@_@oper@(PyObject *a, PyObject *b)
    scalar_sum = scalar + 1
    array_sum = np.array([255], np.uint8) + 1
assert type(scalar_sum) is np.uint8 and scalar_sum == 0 and array_sum[0] == 0
assert [str(w.message) for w in scalar_warnings] == ["overflow encountered in scalar add"]
