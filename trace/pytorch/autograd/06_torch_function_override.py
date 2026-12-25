import torch
import torch.nn.functional as F
from torch._tensor import _convert
from torch.overrides import _get_overloaded_args, get_default_nowrap_functions, handle_torch_function, has_torch_function_unary

seen_calls = []


class Logged(torch.Tensor):
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        seen_calls.append((func, types, kwargs))
        return super().__torch_function__(func, types, args, kwargs)


t = torch.ones(2).as_subclass(Logged)
plain = torch.ones(2)
seen_calls.clear()
out = torch.add(t, 1)
relu_out = F.relu(t)
assert seen_calls == [(torch.add, (Logged,), None), (F.relu, (Logged,), {"inplace": False})]
assert type(out) is Logged and type(relu_out) is Logged
assert type(torch.add(plain, 1)) is torch.Tensor

seen_calls.clear()
# 네이티브: tools/autograd/gen_python_functions.py :: _r.has_torch_function()
# 네이티브: torch/csrc/utils/python_arg_parser.cpp :: dispatch_on_subclass
# 따라가기: Logged.__torch_function__
add_via_subclass = Logged.__torch_function__(torch.add, (Logged,), (t, 1))
add_kwargs_from_c = seen_calls[0][2]
assert add_kwargs_from_c is None
assert type(add_via_subclass) is Logged

# 따라가기: torch.Tensor.__torch_function__
base_torch_function = torch.Tensor.__torch_function__.__func__
add_via_base = base_torch_function(Logged, torch.add, (Logged,), (t, 1), add_kwargs_from_c)
assert type(add_via_base) is Logged

kwargs = {} if add_kwargs_from_c is None else add_kwargs_from_c
assert base_torch_function(Logged, torch.add, (Logged, torch.nn.Parameter), (t, 1), kwargs) is NotImplemented
# 따라가기: torch._C.DisableTorchFunctionSubclass
# 네이티브: torch/csrc/utils/disable_torch_function.cpp :: DisableTorchFunctionSubclass__enter
with torch._C.DisableTorchFunctionSubclass():
    raw_add = torch.add(t, 1, **kwargs)
    # 따라가기: torch.overrides.get_default_nowrap_functions
    add_is_nowrap = torch.add in get_default_nowrap_functions()
    # 따라가기: torch._tensor._convert
    add_converted = _convert(raw_add, Logged)
assert not add_is_nowrap
assert type(raw_add) is torch.Tensor
assert type(add_converted) is Logged
assert torch.equal(add_converted.as_subclass(torch.Tensor), out.as_subclass(torch.Tensor))

seen_calls.clear()
# 따라가기: torch.overrides.has_torch_function_unary
# 네이티브: torch/csrc/utils/disable_torch_function.cpp :: THPModule_has_torch_function_unary
assert has_torch_function_unary(t) is True
assert has_torch_function_unary(plain) is False
# 따라가기: torch.overrides.handle_torch_function
relu_via_handle = handle_torch_function(F.relu, (t,), t, inplace=False)
assert seen_calls == [(F.relu, (Logged,), {"inplace": False})]
assert type(relu_via_handle) is Logged

# 따라가기: torch.overrides._get_overloaded_args
overloaded_args = _get_overloaded_args((t,))
assert len(overloaded_args) == 1 and overloaded_args[0] is t
relu_types = tuple(map(type, overloaded_args))
assert relu_types == (Logged,)
assert torch._C._is_torch_function_mode_enabled() is False
# 따라가기: Logged.__torch_function__
relu_via_subclass = overloaded_args[0].__torch_function__(F.relu, relu_types, (t,), {"inplace": False})
assert type(relu_via_subclass) is Logged

with torch._C.DisableTorchFunctionSubclass():
    # 따라가기: F.relu
    relu_reentry = F.relu(t, inplace=False)
    subclass_check_inside = has_torch_function_unary(t)
    # 네이티브: aten/src/ATen/native/native_functions.yaml :: func: relu(Tensor self) -> Tensor
    raw_relu = torch.relu(t)
    relu_converted = _convert(raw_relu, Logged)
assert type(relu_reentry) is torch.Tensor
assert subclass_check_inside is False
assert type(raw_relu) is torch.Tensor
assert type(relu_converted) is Logged
assert torch.equal(relu_converted.as_subclass(torch.Tensor), relu_out.as_subclass(torch.Tensor))
