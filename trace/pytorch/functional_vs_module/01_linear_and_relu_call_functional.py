import types

import torch
import torch.nn.functional as F
from torch import nn

torch.manual_seed(0)
x = torch.randn(3, 4)
layer = nn.Linear(4, 2)
act = nn.ReLU()
out = act(layer(x))

# 따라가기: nn.Module.__call__
assert nn.Module.__call__ is nn.Module._wrapped_call_impl
# 따라가기: nn.Module._wrapped_call_impl
h_wrapped = nn.Module._wrapped_call_impl(layer, x)
# 따라가기: nn.Module._call_impl
h_call_impl = nn.Module._call_impl(layer, x)
# 따라가기: nn.Linear.forward
h_forward = nn.Linear.forward(layer, x)

# 따라가기: nn.Module.__getattr__
linear_weight = nn.Module.__getattr__(layer, "weight")
linear_bias = nn.Module.__getattr__(layer, "bias")
# 따라가기: layer._parameters
assert list(layer._parameters) == ["weight", "bias"]
assert linear_weight is layer._parameters["weight"]
assert linear_bias is layer._parameters["bias"]
assert "weight" not in layer.__dict__

# 따라가기: F.linear
assert F.linear is torch._C._nn.linear
assert isinstance(F.linear, types.BuiltinFunctionType)
# 네이티브: tools/autograd/templates/python_nn_functions.cpp :: "torch._C._nn"
# 네이티브: aten/src/ATen/native/native_functions.yaml :: - func: linear(Tensor input, Tensor weight, Tensor? bias=None) -> Tensor
# 네이티브: aten/src/ATen/native/Linear.cpp :: Tensor linear(const Tensor& input
h = torch._C._nn.linear(x, linear_weight, linear_bias)
assert torch.equal(h, h_wrapped)
assert torch.equal(h, h_call_impl)
assert torch.equal(h, h_forward)

# 따라가기: nn.ReLU.forward
out_forward = nn.ReLU.forward(act, h)
# 따라가기: act.inplace
assert act.inplace is False
# 따라가기: F.relu
assert isinstance(F.relu, types.FunctionType)
out_functional = F.relu(h, inplace=act.inplace)
# 따라가기: F.has_torch_function_unary
assert F.has_torch_function_unary is torch._C._has_torch_function_unary
# 네이티브: torch/csrc/utils/disable_torch_function.cpp :: THPModule_has_torch_function_unary
assert not torch._C._has_torch_function_unary(h)
# 따라가기: torch.relu
assert torch.relu is torch._C._VariableFunctions.relu
# 네이티브: tools/autograd/templates/python_torch_functions.cpp :: gatherTorchFunctions
# 네이티브: aten/src/ATen/native/native_functions.yaml :: - func: relu(Tensor self) -> Tensor
# 네이티브: aten/src/ATen/native/Activation.cpp :: Tensor relu(const Tensor & self)
out_native = torch.relu(h)
assert torch.equal(out, out_forward)
assert torch.equal(out, out_functional)
assert torch.equal(out, out_native)

stateful_param_names = [name for name, _ in layer.named_parameters()]
assert stateful_param_names == ["weight", "bias"]
# 따라가기: act._parameters
assert len(act._parameters) == 0
# 따라가기: act._buffers
assert len(act._buffers) == 0
assert list(act.parameters()) == []

functional_only = F.relu(F.linear(x, layer.weight, layer.bias))
assert torch.equal(out, functional_only)

other_weight = torch.randn(2, 4)
other_bias = torch.zeros(2)
same_function_other_state = F.relu(F.linear(x, other_weight, other_bias))
assert same_function_other_state.shape == out.shape
assert not torch.equal(same_function_other_state, out)
assert torch.allclose(same_function_other_state, torch.clamp_min(x @ other_weight.T, 0))
