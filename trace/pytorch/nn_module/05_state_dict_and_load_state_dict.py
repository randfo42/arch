from collections import OrderedDict

import torch
from torch import nn
from torch.nn.modules.module import _IncompatibleKeys

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3))
model[1].register_buffer("scratch", torch.zeros(3), persistent=False)
sd = model.state_dict()
model2 = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3))
result = model2.load_state_dict(sd)

assert list(sd) == [
    "0.weight", "0.bias",
    "1.weight", "1.bias", "1.running_mean", "1.running_var", "1.num_batches_tracked",
]
assert "1.scratch" not in sd and "scratch" in model[1]._buffers
# 따라가기: nn.Module._non_persistent_buffers_set
assert "scratch" in model[1]._non_persistent_buffers_set
# 따라가기: nn.Module._version
assert sd._metadata[""] == {"version": model._version} and sd._metadata["1"] == {"version": 2}

weight_in_sd = sd["0.weight"]
assert type(weight_in_sd) is torch.Tensor and not weight_in_sd.requires_grad
assert type(model[0].weight) is nn.Parameter
assert weight_in_sd.data_ptr() == model[0].weight.data_ptr()
with torch.no_grad():
    model[0].weight.mul_(2.0)
assert torch.equal(sd["0.weight"], model[0].weight)
snapshot = {k: v.clone() for k, v in model.state_dict().items()}
with torch.no_grad():
    model[0].weight.div_(2.0)
assert not torch.equal(snapshot["0.weight"], model[0].weight)

destination = OrderedDict()
destination._metadata = OrderedDict()
# 따라가기: nn.Module.state_dict
nn.Module.state_dict(model, destination=destination, prefix="", keep_vars=False)
assert list(destination) == list(sd)

dest = OrderedDict()
# 따라가기: nn.Module._save_to_state_dict
model._save_to_state_dict(dest, "", False)
assert list(dest) == []
# 따라가기: nn.Module._modules
for name, child in model._modules.items():
    child.state_dict(destination=dest, prefix="" + name + ".", keep_vars=False)
assert list(dest) == list(sd)
alone = OrderedDict()
# 네이티브: torch/csrc/autograd/VariableTypeManual.cpp :: Tensor detach(c10::DispatchKeySet ks, const Tensor& self)
# 네이티브: aten/src/ATen/native/TensorShape.cpp :: Tensor detach(const Tensor& self)
model[0]._save_to_state_dict(alone, "0.", False)
assert list(alone) == ["0.weight", "0.bias"] and alone["0.weight"].data_ptr() == model[0].weight.data_ptr()
kept = OrderedDict()
model[0]._save_to_state_dict(kept, "0.", True)
assert kept["0.weight"] is model[0].weight

assert result == _IncompatibleKeys(missing_keys=[], unexpected_keys=[])
assert torch.equal(model2[0].weight, model[0].weight)
assert model2[0].weight.data_ptr() != model[0].weight.data_ptr()

model3 = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3))
param_before = model3[0].weight
missing_keys, unexpected_keys, error_msgs = [], [], []
local_state_dict = {k: v for k, v in sd.items() if k.startswith("0.")}
# 따라가기: nn.Module._load_from_state_dict
# 네이티브: aten/src/ATen/native/Copy.cpp :: Tensor& copy_(Tensor& self, const Tensor& src, bool non_blocking)
model3[0]._load_from_state_dict(
    local_state_dict, "0.", sd._metadata.get("0", {}), True, missing_keys, unexpected_keys, error_msgs
)
assert model3[0].weight is param_before and type(param_before) is nn.Parameter
assert torch.equal(param_before, sd["0.weight"]) and param_before.requires_grad
assert missing_keys == [] and unexpected_keys == [] and error_msgs == []

mismatched = {k: v for k, v in sd.items() if k != "1.running_var"}
mismatched["2.weight"] = torch.zeros(3)
model4 = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3))
assert not torch.equal(model4[0].weight, sd["0.weight"])
try:
    model4.load_state_dict(mismatched, strict=True)
    raise AssertionError("expected RuntimeError")
except RuntimeError as e:
    assert 'Missing key(s) in state_dict: "1.running_var"' in str(e)
    assert 'Unexpected key(s) in state_dict: "2.weight"' in str(e)
assert torch.equal(model4[0].weight, sd["0.weight"])
assert torch.equal(model4[1].running_mean, sd["1.running_mean"])

model5 = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3))
loose = model5.load_state_dict(mismatched, strict=False)
# 따라가기: _IncompatibleKeys
assert isinstance(loose, _IncompatibleKeys)
assert loose.missing_keys == ["1.running_var"] and loose.unexpected_keys == ["2.weight"]
assert torch.equal(model5[0].weight, sd["0.weight"])

old_bn_state = {k: v for k, v in model[1].state_dict().items() if k != "num_batches_tracked"}
bn = nn.BatchNorm1d(3)
bn.num_batches_tracked.fill_(7)
bn_missing, bn_unexpected, bn_errors = [], [], []
# 따라가기: nn.modules.batchnorm._NormBase._load_from_state_dict
bn._load_from_state_dict(old_bn_state, "", {"version": 1}, True, bn_missing, bn_unexpected, bn_errors)
assert old_bn_state["num_batches_tracked"] is bn.num_batches_tracked and bn.num_batches_tracked.item() == 7
assert bn_missing == [] and torch.equal(bn.running_mean, model[1].running_mean)
current_bn = nn.BatchNorm1d(3)
v2_state = {k: v for k, v in old_bn_state.items() if k != "num_batches_tracked"}
current_bn._load_from_state_dict(v2_state, "", {"version": 2}, True, bn_missing, bn_unexpected, bn_errors)
assert bn_missing == ["num_batches_tracked"] and bn_unexpected == []
