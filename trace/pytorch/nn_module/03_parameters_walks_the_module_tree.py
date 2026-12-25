import torch
from torch import nn

model = nn.Sequential(nn.Linear(4, 3), nn.Sequential(nn.ReLU(), nn.Linear(3, 1)))
params = list(model.parameters())
names = [n for n, _ in model.named_parameters()]

# 따라가기: nn.Module.parameters
via_parameters = list(nn.Module.parameters(model, recurse=True))
# 따라가기: nn.Module.named_parameters
via_named_parameters = list(nn.Module.named_parameters(model, prefix="", recurse=True, remove_duplicate=True))
# 따라가기: nn.Module._named_members
# 따라가기: nn.Module._parameters
via_named_members = list(model._named_members(lambda module: module._parameters.items(), prefix="", recurse=True, remove_duplicate=True))
# 따라가기: nn.Module.named_modules
module_walk = list(model.named_modules(prefix="", remove_duplicate=True))
module_names = [prefix for prefix, _ in module_walk]
assert module_names == ["", "0", "1", "1.0", "1.1"]


def walk_modules(module, prefix=""):
    yield prefix, module
    for child_name, child in module._modules.items():
        yield from walk_modules(child, prefix + ("." if prefix else "") + child_name)


hand_walk = list(walk_modules(model))
assert [p for p, _ in hand_walk] == module_names
assert all(a is b for (_, a), (_, b) in zip(hand_walk, module_walk))
hand_names = [
    module_prefix + ("." if module_prefix else "") + key
    for module_prefix, module in hand_walk
    for key in module._parameters
]
assert names == hand_names == [n for n, _ in via_named_parameters] == [n for n, _ in via_named_members]
assert names == ["0.weight", "0.bias", "1.1.weight", "1.1.bias"]
assert all(a is b for a, b in zip(params, via_parameters))
assert all(a is b for a, (_, b) in zip(params, via_named_members))
relu = model[1][0]
assert len(relu._parameters) == 0 and len(module_walk) == 5

# 따라가기: nn.Module.named_children
children_names = [n for n, _ in model.named_children()]
assert children_names == list(model._modules.keys()) == ["0", "1"]
# 따라가기: nn.Module.modules
assert [m for m in model.modules()] == [m for _, m in module_walk]

with_buffers = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))
# 따라가기: nn.Module.named_buffers
buffer_names = [n for n, _ in with_buffers.named_buffers()]
# 따라가기: nn.Module._buffers
same_walk_for_buffers = [n for n, _ in with_buffers._named_members(lambda module: module._buffers.items())]
assert buffer_names == same_walk_for_buffers == ["1.running_mean", "1.running_var", "1.num_batches_tracked"]
# 따라가기: nn.Module.buffers
assert all(a is b for a, (_, b) in zip(with_buffers.buffers(), with_buffers._modules["1"]._buffers.items()))
assert [n for n, _ in with_buffers.named_parameters()] == ["0.weight", "0.bias", "1.weight", "1.bias"]

tied = nn.Sequential(nn.Linear(3, 3), nn.Linear(3, 3))
tied[1].weight = tied[0].weight
assert tied[1]._parameters["weight"] is tied[0]._parameters["weight"]
# 따라가기: torch.Tensor.__hash__
assert tied[0].weight.__hash__() == id(tied[0].weight)
tied_unique = [n for n, _ in tied.named_parameters()]
tied_all = [n for n, _ in tied.named_parameters(remove_duplicate=False)]
assert tied_unique == ["0.weight", "0.bias", "1.bias"]
assert tied_all == ["0.weight", "0.bias", "1.weight", "1.bias"]
assert len(list(tied.parameters())) == 3

shared = nn.Linear(2, 2)
twice = nn.Sequential(shared, shared)
assert list(twice._modules.keys()) == ["0", "1"]
assert [n for n, _ in twice.named_modules()] == ["", "0"]
assert [n for n, _ in twice.named_modules(remove_duplicate=False)] == ["", "0", "1"]
assert [n for n, _ in twice.named_children()] == ["0"]
assert [n for n, _ in twice.named_parameters()] == ["0.weight", "0.bias"]

model[0].bias.requires_grad_(False)
frozen_still_walked = [n for n, p in model.named_parameters() if not p.requires_grad]
assert frozen_still_walked == ["0.bias"] and len(list(model.parameters())) == 4

# 따라가기: torch.optim.SGD
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
# 따라가기: torch.optim.Optimizer.param_groups
group_params = optimizer.param_groups[0]["params"]
assert len(group_params) == len(params)
assert all(a is b for a, b in zip(group_params, params))
assert group_params[0] is model._modules["0"]._parameters["weight"]
