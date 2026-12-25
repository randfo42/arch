import numpy as np
from numpy._core import _internal
from numpy.lib import mixins

class Tagged(mixins.NDArrayOperatorsMixin):
    def __init__(self, value, unit):
        self.value, self.unit, self.calls = np.asarray(value), unit, []
    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        self.calls.append((ufunc, method, inputs, kwargs))
        raw_inputs = [x.value if isinstance(x, Tagged) else x for x in inputs]
        return Tagged(getattr(ufunc, method)(*raw_inputs, **kwargs), self.unit)

arr = np.arange(3)
t = Tagged([10, 20, 30], "kg")
# 네이티브: numpy/_core/src/umath/ufunc_object.c :: ufunc_generic_vectorcall
# 네이티브: numpy/_core/src/umath/ufunc_object.c :: ufunc_generic_fastcall
# 네이티브: numpy/_core/src/umath/override.c :: PyUFunc_CheckOverride
# 네이티브: numpy/_core/src/umath/override.c :: get_array_ufunc_overrides
# 네이티브: numpy/_core/src/common/ufunc_override.c :: PyUFuncOverride_GetNonDefaultArrayUfunc
out = np.add(arr, t)
summed = np.add.reduce(t, axis=0)
via_operator = arr + t
assert isinstance(out, Tagged) and out.unit == "kg" and out.value.tolist() == [10, 21, 32]
assert t.calls[0][:3] == (np.add, "__call__", (arr, t)) and t.calls[0][3] == {}
assert t.calls[1][:3] == (np.add, "reduce", (t,)) and t.calls[1][3] == {"axis": 0}
assert t.calls[2][:3] == (np.add, "__call__", (arr, t)) and via_operator.value.tolist() == [10, 21, 32]
# 따라가기: Tagged.__array_ufunc__
direct = Tagged.__array_ufunc__(t, np.add, "__call__", arr, t)
assert direct.value.tolist() == out.value.tolist() and t.calls[-1] == t.calls[0]

buf = np.empty(3, dtype=np.int64)
np.add(arr, t, out=buf)
assert t.calls[-1][3]["out"] == (buf,)
np.add(arr, t, buf)
assert t.calls[-1][3]["out"] == (buf,)
# 네이티브: numpy/_core/src/umath/ufunc_object.c :: PyUFunc_GenericReduction
# 네이티브: numpy/_core/src/umath/override.c :: copy_positional_args_to_kwargs
np.add.reduce(t, 0)
assert t.calls[-1][1] == "reduce" and t.calls[-1][3] == {"axis": 0}

# 네이티브: numpy/_core/src/multiarray/number.c :: array_add
# 네이티브: numpy/_core/src/common/binop_override.h :: binop_should_defer
# 네이티브: numpy/_core/src/multiarray/number.c :: PyArray_GenericBinaryFunction
via_slot = np.ndarray.__add__(arr, t)
assert t.calls[-1][:3] == (np.add, "__call__", (arr, t)) and via_slot.value.tolist() == [10, 21, 32]

plus_one = t + 1
# 따라가기: mixins._binary_method
assert Tagged.__add__.__code__ is mixins._binary_method(np.add, "add").__code__
# 따라가기: mixins._disables_array_ufunc
assert mixins._disables_array_ufunc(1) is False
assert t.calls[-1][:3] == (np.add, "__call__", (t, 1)) and plus_one.value.tolist() == [11, 21, 31]

class Opaque:
    __array_ufunc__ = None
    def __radd__(self, other):
        return "Opaque.__radd__"

opaque = Opaque()
assert arr + opaque == "Opaque.__radd__"
# 네이티브: numpy/_core/src/common/binop_override.h :: binop_should_defer
assert np.ndarray.__add__(arr, opaque) is NotImplemented
try:
    # 네이티브: numpy/_core/src/umath/override.c :: get_array_ufunc_overrides
    np.add(arr, opaque)
    raise AssertionError("np.add should refuse __array_ufunc__ = None")
except TypeError as err:
    assert str(err) == "operand 'Opaque' does not support ufuncs (__array_ufunc__=None)"

class Decline:
    seen = []
    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        Decline.seen.append(type(self).__name__)
        return NotImplemented

class SubDecline(Decline):
    pass

class OtherDecline:
    __array_ufunc__ = Decline.__array_ufunc__

left, right = Decline(), SubDecline()
try:
    np.add(left, right)
    raise AssertionError("all overrides declined")
except TypeError as err:
    assert Decline.seen == ["SubDecline", "Decline"]
    # 따라가기: _internal.array_ufunc_errmsg_formatter
    assert str(err) == _internal.array_ufunc_errmsg_formatter(None, np.add, "__call__", left, right)
Decline.seen.clear()
try:
    np.add(OtherDecline(), Decline())
    raise AssertionError("all overrides declined")
except TypeError:
    assert Decline.seen == ["OtherDecline", "Decline"]

class Meters(np.ndarray):
    def __array_finalize__(self, obj):
        self.unit = getattr(obj, "unit", "m")

class LoggedMeters(Meters):
    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        raw_inputs = [x.view(np.ndarray) if isinstance(x, Meters) else x for x in inputs]
        return super().__array_ufunc__(ufunc, method, *raw_inputs, **kwargs).view(LoggedMeters)

meters = np.arange(3.0).view(Meters)
# 네이티브: numpy/_core/src/multiarray/arraywrap.c :: npy_find_array_wrap
# 네이티브: numpy/_core/src/multiarray/arraywrap.c :: npy_apply_wrap
# 네이티브: numpy/_core/src/multiarray/methods.c :: array_wraparray
wrapped = np.add(meters, 1)
assert type(wrapped) is Meters and wrapped.unit == "m"
assert type(wrapped.base) is np.ndarray and wrapped.base.flags.owndata
# 따라가기: np.ndarray.__array_wrap__
assert type(np.ndarray.__array_wrap__(meters, np.add(meters.view(np.ndarray), 1))) is Meters
logged = np.arange(3.0).view(LoggedMeters)
logged_sum = np.add(logged, 1)
assert type(logged_sum) is LoggedMeters and logged_sum.tolist() == [1.0, 2.0, 3.0]
# 따라가기: np.ndarray.__array_ufunc__
# 네이티브: numpy/_core/src/multiarray/methods.c :: array_ufunc
assert np.ndarray.__array_ufunc__(logged, np.add, "__call__", logged, 1) is NotImplemented
