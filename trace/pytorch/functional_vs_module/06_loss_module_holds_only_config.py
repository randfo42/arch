import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import _reduction as _Reduction
from torch.nn.modules.loss import _Loss, _WeightedLoss

torch.manual_seed(0)
logits = torch.randn(4, 3)
target = torch.tensor([0, 2, 1, 2])
class_weight = torch.tensor([1.0, 2.0, 3.0])

criterion = nn.CrossEntropyLoss()
loss = criterion(logits, target)
weighted = nn.CrossEntropyLoss(weight=class_weight, label_smoothing=0.1)
weighted_loss = weighted(logits, target)

assert nn.CrossEntropyLoss.__mro__[1:3] == (_WeightedLoss, _Loss)
manual = nn.CrossEntropyLoss.__new__(nn.CrossEntropyLoss)
# 따라가기: nn.CrossEntropyLoss.__init__
# 따라가기: _WeightedLoss.__init__
# 따라가기: _Loss.__init__
# 따라가기: nn.Module.__init__
_Loss.__init__(manual, None, None, "mean")
assert manual.__dict__["reduction"] == "mean"
assert manual._buffers == {} and manual._parameters == {}
# 따라가기: nn.Module.register_buffer
nn.Module.register_buffer(manual, "weight", class_weight)
assert manual._buffers["weight"] is class_weight
manual.ignore_index = -100
manual.label_smoothing = 0.1
assert manual.__dict__.keys() >= {"reduction", "ignore_index", "label_smoothing"}
assert torch.equal(manual(logits, target), weighted_loss)
# 따라가기: criterion._buffers
assert criterion._buffers == {"weight": None}
assert weighted._buffers["weight"] is class_weight
assert list(criterion.parameters()) == []
assert list(weighted.parameters()) == []
assert list(criterion.state_dict()) == []
assert list(weighted.state_dict()) == ["weight"]
assert "weight" not in criterion.__dict__

# 따라가기: criterion.reduction
assert criterion.__dict__["reduction"] == criterion.reduction == "mean"
assert criterion.__dict__["ignore_index"] == -100
# 따라가기: weighted.label_smoothing
assert weighted.__dict__["label_smoothing"] == 0.1
assert "reduction" not in criterion.state_dict()

# 따라가기: nn.Module._wrapped_call_impl
loss_wrapped = nn.Module._wrapped_call_impl(criterion, logits, target)
# 따라가기: nn.Module._call_impl
loss_call_impl = nn.Module._call_impl(criterion, logits, target)
# 따라가기: nn.CrossEntropyLoss.forward
loss_forward = nn.CrossEntropyLoss.forward(criterion, logits, target)

# 따라가기: nn.Module.__getattr__
buffer_weight = nn.Module.__getattr__(weighted, "weight")
assert buffer_weight is weighted._buffers["weight"]
assert nn.Module.__getattr__(criterion, "weight") is None

# 따라가기: F.cross_entropy
loss_functional = F.cross_entropy(
    logits,
    target,
    weight=criterion.weight,
    ignore_index=criterion.ignore_index,
    reduction=criterion.reduction,
    label_smoothing=criterion.label_smoothing,
)
weighted_functional = F.cross_entropy(
    logits,
    target,
    weight=buffer_weight,
    ignore_index=weighted.ignore_index,
    reduction=weighted.reduction,
    label_smoothing=weighted.label_smoothing,
)

# 따라가기: F.has_torch_function_variadic
assert not F.has_torch_function_variadic(logits, target, None)
# 따라가기: _Reduction.get_enum
reduction_enum = _Reduction.get_enum(criterion.reduction)
assert reduction_enum == 1

# 네이티브: tools/autograd/templates/python_nn_functions.cpp :: "torch._C._nn"
# 네이티브: aten/src/ATen/native/native_functions.yaml :: CompositeImplicitAutograd: cross_entropy_loss_symint
# 네이티브: aten/src/ATen/native/LossNLL.cpp :: Tensor cross_entropy_loss_symint(
# 네이티브: aten/src/ATen/native/LossNLL.cpp :: nll_loss_nd_symint
loss_native = torch._C._nn.cross_entropy_loss(
    logits, target, None, reduction_enum, criterion.ignore_index, 0.0
)
# 네이티브: aten/src/ATen/native/LossNLL.cpp :: cross_entropy_loss_label_smoothing
weighted_native = torch._C._nn.cross_entropy_loss(
    logits, target, buffer_weight, reduction_enum, -100, 0.1
)

for same in (loss_wrapped, loss_call_impl, loss_forward, loss_functional, loss_native):
    assert torch.equal(loss, same)
assert torch.equal(weighted_loss, weighted_functional)
assert torch.equal(weighted_loss, weighted_native)
assert not torch.equal(loss, weighted_loss)

decomposed = F.nll_loss(F.log_softmax(logits, dim=1), target)
assert torch.allclose(loss, decomposed)

swapped_config = nn.CrossEntropyLoss(reduction="sum")
assert torch.allclose(swapped_config(logits, target), loss * len(target))

bad_config = nn.CrossEntropyLoss(reduction="avg")
try:
    bad_config(logits, target)
    raised = False
except ValueError as err:
    raised = "avg is not a valid value for reduction" in str(err)
assert raised
