import inspect

import numpy as np
from numpy._core import _internal, _multiarray_umath, fromnumeric, multiarray, overrides, shape_base

HANDLED_FUNCTIONS = {}
received = []


class DuckArray:
    def __init__(self, data):
        self.data = np.asarray(data)

    def __array_function__(self, func, types, args, kwargs):
        received.append((func, types, args, kwargs))
        if func not in HANDLED_FUNCTIONS or not all(issubclass(t, DuckArray) for t in types):
            return NotImplemented
        return HANDLED_FUNCTIONS[func](*args, **kwargs)


def implements(np_function):
    def register(duck_impl):
        HANDLED_FUNCTIONS[np_function] = duck_impl
        return duck_impl
    return register


@implements(np.concatenate)
def duck_concatenate(arrays, axis=0):
    return DuckArray(np.concatenate([a.data for a in arrays], axis=axis))


@implements(np.mean)
def duck_mean(a, axis=None):
    return np.mean(a.data, axis=axis)


@implements(np.stack)
def duck_stack(arrays, axis=0):
    return DuckArray(np.stack([a.data for a in arrays], axis=axis))


d1, d2 = DuckArray([1.0, 2.0]), DuckArray([3.0, 4.0])
joined = np.concatenate([d1, d2])
# 네이티브: numpy/_core/src/multiarray/arrayfunction_override.c :: dispatcher_vectorcall
# 네이티브: numpy/_core/src/multiarray/arrayfunction_override.c :: call_array_function
avg = np.mean(d1)
stacked = np.stack([d1, d2])
assert np.array_equal(joined.data, [1, 2, 3, 4]) and avg == 1.5 and stacked.data.shape == (2, 2)
assert [func for func, *_ in received] == [np.concatenate, np.mean, np.stack]

# 네이티브: numpy/_core/src/multiarray/arrayfunction_override.c :: PyArrayFunctionDispatcher_Type
assert type(np.mean) is _multiarray_umath._ArrayFunctionDispatcher is overrides._ArrayFunctionDispatcher
# 따라가기: fromnumeric.mean
assert np.mean is fromnumeric.mean
assert inspect.getsourcefile(np.mean._implementation) == fromnumeric.__file__
# 따라가기: overrides.array_function_dispatch
rebuilt_mean = overrides.array_function_dispatch(fromnumeric._mean_dispatcher)(np.mean._implementation)
assert type(rebuilt_mean) is type(np.mean) and rebuilt_mean._implementation is np.mean._implementation

# 따라가기: multiarray.concatenate
assert np.concatenate is multiarray.concatenate and type(np.concatenate) is type(np.mean)
# 네이티브: numpy/_core/src/multiarray/multiarraymodule.c :: array_concatenate
assert np.concatenate._implementation is _multiarray_umath.concatenate
# 따라가기: multiarray.array_function_from_c_func_and_dispatcher
assert multiarray.array_function_from_c_func_and_dispatcher.func is overrides.array_function_from_dispatcher

mean_func, mean_types, mean_args, mean_kwargs = received[1]
assert mean_func is np.mean and mean_types == (DuckArray,) and mean_args == (d1,) and mean_kwargs == {}
# 따라가기: fromnumeric._mean_dispatcher
relevant_args = fromnumeric._mean_dispatcher(d1)
assert relevant_args == (d1, None, None)
# 네이티브: numpy/_core/src/multiarray/arrayfunction_override.c :: get_implementing_args_and_methods
implementing_args = _multiarray_umath._get_implementing_args(relevant_args)
assert implementing_args == [d1]
types = tuple(type(arg) for arg in implementing_args)
# 따라가기: DuckArray.__array_function__
avg_direct = d1.__array_function__(np.mean, types, (d1,), {})
assert avg_direct == avg

a1, a2 = np.array([1.0, 2.0]), np.array([3.0, 4.0])
assert _multiarray_umath._get_implementing_args([a1, a2]) == [a1]
# 따라가기: np.concatenate._implementation
plain_fast_path = np.concatenate._implementation([a1, a2])
assert np.array_equal(plain_fast_path, np.concatenate([a1, a2])) and np.array_equal(plain_fast_path, joined.data)

class LoggedArray(np.ndarray):
    seen = []

    def __array_function__(self, func, types, args, kwargs):
        LoggedArray.seen.append(func)
        return super().__array_function__(func, types, args, kwargs)
n_before = len(received)
assert np.stack([d1, d2]).data.shape == (2, 2) and len(received) == n_before + 1
# 따라가기: shape_base.stack
logged_stack = shape_base.stack([a1.view(LoggedArray), a2.view(LoggedArray)])
assert LoggedArray.seen == [np.stack, np.concatenate]
assert np.array_equal(logged_stack, np.stack._implementation([a1, a2]))
logged = a1.view(LoggedArray)
# 네이티브: numpy/_core/src/multiarray/methods.c :: array_function
# 네이티브: numpy/_core/src/multiarray/arrayfunction_override.c :: array_function_method_impl
via_super = np.ndarray.__array_function__(logged, np.mean, (LoggedArray,), (logged,), {})
assert via_super == np.mean._implementation(a1) == 1.5
assert np.ndarray.__array_function__(logged, np.mean, (LoggedArray, DuckArray), (logged,), {}) is NotImplemented

try:
    # 네이티브: numpy/_core/src/multiarray/arrayfunction_override.c :: set_no_matching_types_error
    np.median(d1)
    raise AssertionError("median should not dispatch")
except TypeError as err:
    assert received[-1][0] is np.median and "no implementation found for 'numpy.median'" in str(err)
    # 따라가기: _internal.array_function_errmsg_formatter
    assert str(err) == _internal.array_function_errmsg_formatter(np.median, (DuckArray,))

HANDLED_FUNCTIONS[np.asarray] = lambda a: DuckArray(a)
# 네이티브: numpy/_core/src/multiarray/multiarraymodule.c :: array_asarray
# 네이티브: numpy/_core/src/multiarray/arrayfunction_override.c :: array_implement_c_array_function_creation
like_result = np.asarray([5, 6], like=d1)
assert type(like_result) is DuckArray and received[-1] == (np.asarray, (DuckArray,), ([5, 6],), {})
assert np.asarray([5, 6], like=a1).__class__ is np.ndarray
