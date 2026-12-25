import torch
from torch.autograd import Variable
from torch.autograd import _make_grads, _tensor_or_tensors_to_tuple
from torch.autograd.graph import _engine_run_backward

a = torch.tensor([1.0, 2.0], requires_grad=True)
b = a.exp()
b.add_(1)
try:
    b.sum().backward()
except RuntimeError as err:
    user_error = str(err)
assert "modified by an inplace operation" in user_error

t = torch.zeros(3)
# 네이티브: torch/csrc/autograd/python_variable.cpp :: THPVariable_get_version
version_before = t._version
# 네이티브: tools/autograd/gen_inplace_or_view_type.py :: increment_version
# 네이티브: torch/csrc/autograd/VariableTypeUtils.h :: inline void increment_version
# 네이티브: c10/core/TensorImpl.h :: void bump()
t.add_(1)
assert t._version == version_before + 1
t.mul_(2)
assert t._version == version_before + 2
# 네이티브: torch/csrc/autograd/python_variable_indexing.cpp :: THPVariable_setitem
t[1] = 5.0
assert t._version == version_before + 3
out_of_place = t + 1
assert t._version == version_before + 3 and out_of_place._version == 0

# 네이티브: torch/csrc/autograd/python_variable_indexing.cpp :: THPVariable_getitem
# 네이티브: torch/csrc/autograd/variable.cpp :: DifferentiableViewMeta::DifferentiableViewMeta
view = t[:1]
# 따라가기: torch.Tensor._base
assert view._base is t
# 네이티브: c10/core/TensorImpl.h :: void bump()
view.add_(1)
assert t._version == view._version == version_before + 4

x = torch.tensor([1.0, 2.0], requires_grad=True)
# 네이티브: tools/autograd/derivatives.yaml :: self: grad * result.conj()
# 네이티브: torch/csrc/autograd/saved_variable.cpp :: saved_version_ = variable._version();
y = x.exp()
# 따라가기: torch.Tensor.grad_fn
exp_node = y.grad_fn
assert type(exp_node).__name__ == "ExpBackward0"
version_when_saved = y._version
assert torch.equal(exp_node._saved_result, y)
y.add_(1)
version_after_inplace = y._version
assert version_after_inplace == version_when_saved + 1
assert type(y.grad_fn).__name__ == "AddBackward0"
# 따라가기: torch.autograd.graph.Node.next_functions
assert y.grad_fn.next_functions[0][0] is exp_node

# 네이티브: tools/autograd/gen_autograd_functions.py :: _saved_${name}
# 네이티브: torch/csrc/autograd/saved_variable.cpp :: Variable SavedVariable::unpack
try:
    exp_node._saved_result
except RuntimeError as err:
    getter_error = str(err)
expected_mismatch = f"is at version {version_after_inplace}; expected version {version_when_saved} instead"
assert expected_mismatch in getter_error

loss = y.sum()
# 따라가기: torch.Tensor.backward
try:
    torch.Tensor.backward(loss)
except RuntimeError as err:
    tensor_backward_error = str(err)
# 따라가기: torch.autograd.backward
try:
    torch.autograd.backward(loss)
except RuntimeError as err:
    autograd_backward_error = str(err)
assert tensor_backward_error == autograd_backward_error
loss_tuple = (loss,)
# 따라가기: torch.autograd._tensor_or_tensors_to_tuple
grad_tensors = _tensor_or_tensors_to_tuple(None, len(loss_tuple))
# 따라가기: torch.autograd._make_grads
grad_tensors = _make_grads(loss_tuple, grad_tensors, is_grads_batched=False)
assert torch.equal(grad_tensors[0], torch.ones_like(loss))
# 따라가기: torch.autograd.graph._engine_run_backward
try:
    _engine_run_backward(loss_tuple, grad_tensors, False, False, (), allow_unreachable=True, accumulate_grad=True, disallow_implicit_grad_accumulation=False)
except RuntimeError as err:
    engine_error = str(err)
assert expected_mismatch in engine_error
# 따라가기: torch.autograd.Variable._execution_engine
# 네이티브: torch/csrc/autograd/python_engine.cpp :: THPEngine_run_backward
try:
    Variable._execution_engine.run_backward(loss_tuple, grad_tensors, False, False, (), allow_unreachable=True, accumulate_grad=True, disallow_implicit_grad_accumulation=False)
except RuntimeError as err:
    raw_engine_error = str(err)
assert raw_engine_error == engine_error == autograd_backward_error
assert x.grad is None

weight = torch.tensor([1.0, 2.0], requires_grad=True)
# 네이티브: tools/autograd/gen_variable_type.py :: check_inplace({arg.name}, _any_requires_grad);
# 네이티브: torch/csrc/autograd/VariableTypeUtils.h :: a leaf Variable that requires grad is being used in an in-place operation.
try:
    weight.sub_(0.1)
except RuntimeError as err:
    leaf_error = str(err)
assert "a leaf Variable that requires grad is being used in an in-place operation." in leaf_error
assert weight._version == 0

# 따라가기: torch.autograd.grad_mode.no_grad
with torch.no_grad():
    assert not torch.is_grad_enabled()
    weight.sub_(0.1)
assert weight._version == 1 and weight.is_leaf and weight.grad_fn is None

# 네이티브: torch/csrc/autograd/init.cpp :: static PyObject* set_grad_enabled(
torch._C._set_grad_enabled(False)
weight.sub_(0.1)
torch._C._set_grad_enabled(True)
assert weight._version == 2 and weight.requires_grad and weight.grad_fn is None
