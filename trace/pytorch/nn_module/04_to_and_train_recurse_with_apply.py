import torch
from torch import nn

model = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3), nn.Dropout(0.5))
weight_before = model[0].weight
weight_id_before = id(model[0].weight)
nbt_before = model[1].num_batches_tracked
returned = model.to(torch.float64)
model.eval()

assert returned is model
assert id(model[0].weight) == weight_id_before
assert model[0].weight is weight_before
assert model[0].weight.dtype == torch.float64
assert model[1].running_mean.dtype == torch.float64
assert model[1].num_batches_tracked.dtype == torch.int64
assert model[1].num_batches_tracked is nbt_before
assert all(m.training is False for m in model.modules())

model2 = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3), nn.Dropout(0.5))
linear2, bn2 = model2[0], model2[1]
weight2 = linear2.weight
model_direct = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3), nn.Dropout(0.5))
weight_direct = model_direct[0].weight

# 네이티브: tools/autograd/templates/python_nn_functions.cpp :: THPVariable__parse_to
device, dtype, non_blocking, convert_to_format = torch._C._nn._parse_to(torch.float64)
assert (device, dtype, non_blocking, convert_to_format) == (None, torch.float64, False, None)
assert dtype.is_floating_point or dtype.is_complex


# 따라가기: torch.Tensor.to
def convert_like_module_to(t):
    return t.to(device, dtype if t.is_floating_point() or t.is_complex() else None, non_blocking)


# 따라가기: nn.Module._apply
returned_direct = nn.Module._apply(model_direct, convert_like_module_to)
assert returned_direct is model_direct and model_direct[0].weight is weight_direct
assert model_direct[0].weight.dtype == torch.float64
assert model_direct[1].num_batches_tracked.dtype == torch.int64

# 따라가기: nn.Module.children
children_in_order = list(model2.children())
assert children_in_order == [model2[0], model2[1], model2[2]]
# 따라가기: torch.__future__.get_swap_module_params_on_conversion
swap = torch.__future__.get_swap_module_params_on_conversion()
# 따라가기: nn.Module._parameters
assert list(linear2._parameters) == ["weight", "bias"]
with torch.no_grad():
    weight2_applied = convert_like_module_to(weight2)
assert weight2_applied is not weight2 and weight2_applied.dtype == torch.float64
# 네이티브: aten/src/ATen/native/TypeProperties.cpp :: bool _has_compatible_shallow_copy_type
compatible = torch._has_compatible_shallow_copy_type(weight2, weight2_applied)
# 따라가기: torch.__future__.get_overwrite_module_params_on_conversion
overwrite = torch.__future__.get_overwrite_module_params_on_conversion()
should_use_set_data = compatible and not overwrite
assert should_use_set_data and not swap
# 네이티브: torch/csrc/autograd/python_variable.cpp :: THPVariable_set_data
weight2.data = weight2_applied
assert model2[0].weight is weight2 and weight2.dtype == torch.float64
# 따라가기: nn.Module._buffers
assert list(bn2._buffers) == ["running_mean", "running_var", "num_batches_tracked"]
for key, buf in bn2._buffers.items():
    bn2._buffers[key] = convert_like_module_to(buf)
assert bn2.running_mean.dtype == torch.float64 and bn2.num_batches_tracked.dtype == torch.int64

naive_model = nn.Sequential(nn.BatchNorm1d(3))
naive_fn = lambda t: t.to(torch.float64)
nn.Module._apply(naive_model, naive_fn)
assert naive_model[0].num_batches_tracked.dtype == torch.float64

model3 = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3))
# 따라가기: nn.Module.double
model3.double()
assert model3[0].weight.dtype == torch.float64
assert model3[1].num_batches_tracked.dtype == torch.int64
# 따라가기: nn.Module.half
model3.half()
assert model3[1].running_var.dtype == torch.float16
# 따라가기: nn.Module.float
model3.float()
assert model3[0].bias.dtype == torch.float32

visited = []
# 따라가기: nn.Module.apply
model3.apply(lambda m: visited.append(type(m).__name__))
assert visited == ["Linear", "BatchNorm1d", "Sequential"]

# 따라가기: nn.Module.train
nn.Module.train(model2, False)
# 따라가기: nn.Module.training
assert [m.training for m in model2.modules()] == [False, False, False, False]
model2.train()
assert all(m.training for m in model2.modules())
try:
    model2.train("no")
except ValueError as e:
    assert "boolean" in str(e)
else:
    raise AssertionError("expected ValueError")

tensor = torch.zeros(2)
assert tensor.to(torch.float64) is not tensor

try:
    model.to(torch.int32)
except TypeError as e:
    assert "floating point or complex" in str(e)
else:
    raise AssertionError("expected TypeError")
