import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import stateless
from torch.nn.utils._named_member_accessor import NamedMemberAccessor, swap_tensor

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 1))
x = torch.randn(5, 4)
params = {k: v.detach() for k, v in model.named_parameters()}
new_params = {k: v * 2 for k, v in params.items()}
out = torch.func.functional_call(model, new_params, (x,))

original_weight = model[0]._parameters["weight"]
assert isinstance(original_weight, nn.Parameter)
assert not out.requires_grad and model(x).requires_grad

# 따라가기: stateless._functional_call
out_stateless = stateless._functional_call(model, new_params, (x,), None, tie_weights=True, strict=False)

# 따라가기: stateless._reparametrize_module
with stateless._reparametrize_module(model, new_params, tie_weights=True, strict=False):
    # 따라가기: nn.Module._parameters
    swapped_weight = model[0]._parameters["weight"]
    assert swapped_weight is new_params["0.weight"]
    assert not isinstance(swapped_weight, nn.Parameter)
    # 따라가기: nn.Module._call_impl
    out_inside = nn.Module._call_impl(model, x)
assert model[0]._parameters["weight"] is original_weight
assert model[0].weight is original_weight

# 따라가기: stateless._untie_named_tensors_map
untied_params = stateless._untie_named_tensors_map(model, new_params)
assert untied_params is not new_params
assert all(untied_params[k] is v for k, v in new_params.items())
# 따라가기: NamedMemberAccessor
accessor = NamedMemberAccessor(model)
first_three = {k: v for k, v in untied_params.items() if k != "2.bias"}
# 따라가기: NamedMemberAccessor.swap_tensors_dict
orig_tensors, missing_keys = accessor.swap_tensors_dict(first_three, allow_missing=True)
assert missing_keys == [] and orig_tensors["0.weight"] is original_weight
# 따라가기: NamedMemberAccessor.memo
assert accessor.memo["0"] is model[0] and accessor.memo["2"] is model[2]
# 따라가기: swap_tensor
orig_tensors["2.bias"] = swap_tensor(accessor.memo["2"], "bias", untied_params["2.bias"])
assert model[2]._parameters["bias"] is new_params["2.bias"]
# 따라가기: nn.Module._call_impl
out_manual = nn.Module._call_impl(model, x)
# 따라가기: nn.Linear.forward
hidden = nn.Linear.forward(model[0], x)
# 따라가기: F.linear
# 네이티브: aten/src/ATen/native/native_functions.yaml :: - func: linear(Tensor input, Tensor weight, Tensor? bias=None) -> Tensor
# 네이티브: aten/src/ATen/native/Linear.cpp :: Tensor linear(const Tensor& input, const Tensor& weight
hidden_direct = F.linear(x, new_params["0.weight"], new_params["0.bias"])
assert torch.equal(hidden, hidden_direct)
restored_tensors, _ = accessor.swap_tensors_dict(orig_tensors, allow_missing=True)
assert restored_tensors["0.weight"] is new_params["0.weight"]
assert model[0]._parameters["weight"] is original_weight
assert isinstance(model[2].bias, nn.Parameter)
zero_bias = torch.zeros(1)

stateless_functions_out = F.linear(
    F.relu(F.linear(x, new_params["0.weight"], new_params["0.bias"])),
    new_params["2.weight"],
    new_params["2.bias"],
)
for result in (out_stateless, out_inside, out_manual):
    assert torch.equal(result, out)
assert torch.allclose(stateless_functions_out, out)

partial_out = torch.func.functional_call(model, {"2.bias": zero_bias}, (x,))
assert torch.allclose(partial_out, model(x) - model[2].bias.detach())

missing_bias_params = {k: v for k, v in new_params.items() if k != "2.bias"}
try:
    torch.func.functional_call(model, missing_bias_params, (x,), strict=True)
    strict_error = None
except RuntimeError as error:
    strict_error = str(error)
assert strict_error is not None and "Missing key(s): '2.bias'" in strict_error
assert model[0]._parameters["weight"] is original_weight

target = torch.randn(5, 1)


def loss_of_params(param_dict):
    return F.mse_loss(torch.func.functional_call(model, param_dict, (x,)), target)


# 따라가기: torch.func.grad
grads_by_name = torch.func.grad(loss_of_params)(params)
model.zero_grad()
F.mse_loss(model(x), target).backward()
for name, parameter in model.named_parameters():
    assert torch.allclose(grads_by_name[name], parameter.grad)
