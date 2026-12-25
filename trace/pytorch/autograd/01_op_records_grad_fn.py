import torch
from torch.overrides import TorchFunctionMode

x = torch.tensor([2.0, 3.0], requires_grad=True)
y = torch.tensor([4.0, 5.0], requires_grad=True)
z = x * y


class RecordTorchFunction(TorchFunctionMode):
    def __init__(self):
        super().__init__()
        self.funcs = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        self.funcs.append(func)
        return func(*args, **(kwargs or {}))


# 따라가기: torch._C.TensorBase.__mul__
assert torch.Tensor.__mul__ is torch._C.TensorBase.__mul__
# 네이티브: tools/autograd/templates/python_variable_methods.cpp :: TypeError_to_NotImplemented_<THPVariable_mul>
z_slot = torch._C.TensorBase.__mul__(x, y)

with RecordTorchFunction() as seen:
    z_seen = x * y
# 따라가기: torch.Tensor.mul
assert seen.funcs == [torch.Tensor.mul]
# 네이티브: tools/autograd/gen_python_functions.py :: def method_impl
z_method = torch.Tensor.mul(x, y)

keys_x = torch._C._dispatch_keys(x)
assert keys_x.has(torch._C.DispatchKey.AutogradCPU)
assert keys_x.has(torch._C.DispatchKey.CPU)
# 네이티브: aten/src/ATen/native/native_functions.yaml :: - func: mul.Tensor(Tensor self, Tensor other) -> Tensor
assert torch._C._dispatch_has_kernel_for_dispatch_key("aten::mul.Tensor", "Autograd")
assert torch._C._dispatch_has_kernel_for_dispatch_key("aten::mul.Tensor", "CPU")

# 네이티브: tools/autograd/gen_variable_type.py :: def emit_body
# 네이티브: tools/autograd/derivatives.yaml :: - name: mul.Tensor(Tensor self, Tensor other) -> Tensor
# 따라가기: grad_fn
mul_backward = z.grad_fn
# 따라가기: torch.autograd.graph.Node
assert isinstance(mul_backward, torch.autograd.graph.Node)
# 네이티브: torch/csrc/autograd/node.h :: struct TORCH_API Node
assert mul_backward.name() == "MulBackward0"
assert type(mul_backward).__name__ == "MulBackward0"
assert z_slot.grad_fn is not mul_backward
assert z_method.grad_fn.name() == z_seen.grad_fn.name() == "MulBackward0"

# 네이티브: torch/csrc/autograd/function.h :: collect_next_edges
# 따라가기: next_functions
(acc_x, input_nr_x), (acc_y, input_nr_y) = mul_backward.next_functions
# 네이티브: torch/csrc/autograd/functions/accumulate_grad.h :: struct TORCH_API AccumulateGrad
assert type(acc_x).__name__ == "AccumulateGrad"
assert type(acc_y).__name__ == "AccumulateGrad"
assert input_nr_x == 0 and input_nr_y == 0
# 따라가기: variable
assert acc_x.variable is x
assert acc_y.variable is y
# 네이티브: torch/csrc/autograd/variable.cpp :: c10::intrusive_ptr<Node> grad_accumulator(const Variable& self)
assert z_slot.grad_fn.next_functions[0][0] is acc_x

# 네이티브: torch/csrc/autograd/saved_variable.h :: class TORCH_API SavedVariable
# 따라가기: _saved_self
saved_self = mul_backward._saved_self
# 따라가기: _saved_other
saved_other = mul_backward._saved_other
assert saved_self is x and saved_other is y
assert type(mul_backward._raw_saved_self).__name__ == "SavedTensor"

# 따라가기: torch._C._AutoDispatchBelowAutograd
with torch._C._AutoDispatchBelowAutograd():
    # 네이티브: aten/src/ATen/native/BinaryOps.cpp :: TORCH_IMPL_FUNC(mul_out)
    # 네이티브: aten/src/ATen/native/cpu/BinaryOpsKernel.cpp :: void mul_kernel
    z_backend_only = x * y
assert z_backend_only.grad_fn is None
assert not z_backend_only.requires_grad
assert torch.equal(z_backend_only, z.detach())

# 따라가기: is_leaf
assert x.is_leaf and y.is_leaf
assert x.grad_fn is None
assert not z.is_leaf
# 따라가기: requires_grad
assert z.requires_grad

a = torch.tensor([2.0, 3.0])
b = torch.tensor([4.0, 5.0])
c = a * b
assert c.grad_fn is None
assert c.is_leaf and not c.requires_grad
assert torch.equal(c, z.detach())
