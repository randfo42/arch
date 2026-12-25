import torch
from torch.autograd import Function
from torch.autograd.function import BackwardCFunction, FunctionMeta
from torch.autograd.graph import Node, _engine_run_backward


class Square(Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x * x

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        return 2 * x * grad_out


x = torch.randn(3, requires_grad=True)
y = Square.apply(x)
y.sum().backward(retain_graph=True)

# 따라가기: FunctionMeta.__init__
assert type(Square).__init__ is FunctionMeta.__init__
# 따라가기: Square._backward_cls
backward_cls = Square._backward_cls
assert backward_cls.__name__ == "SquareBackward"
assert backward_cls.__bases__ == (BackwardCFunction,)
assert backward_cls._forward_cls is Square

# 네이티브: torch/csrc/autograd/python_function.cpp :: THPFunction_apply
c_apply = torch._C._FunctionBase.__dict__["apply"]
# 따라가기: Function.apply
assert Function.__dict__["apply"] is c_apply
y_again = Square.apply(x)
assert torch.equal(y_again, y)

# 네이티브: torch/csrc/autograd/python_function.cpp :: PyObject_CallFunctionObjArgs(backward_cls, nullptr)
ctx = backward_cls()
# 네이티브: torch/csrc/autograd/python_function.cpp :: AutoGradMode grad_mode(false)
with torch.no_grad():
    # 따라가기: Square.forward
    out_in_forward = Square.forward(ctx, x)
assert torch.equal(out_in_forward, y)
assert not out_in_forward.requires_grad

node = y.grad_fn
assert type(node) is Square._backward_cls
assert isinstance(node, BackwardCFunction)
assert node._forward_cls is Square
# 네이티브: torch/csrc/autograd/python_function.cpp :: _save_variables
# 네이티브: torch/csrc/autograd/python_function.cpp :: THPFunction_saved_tensors
saved = node.saved_tensors
assert saved[0] is x
# 네이티브: torch/csrc/autograd/python_function.cpp :: THPFunction_next_functions
next_node, input_nr = node.next_functions[0]
assert type(next_node).__name__ == "AccumulateGrad" and next_node.variable is x
assert node.needs_input_grad == (True,)

builtin_node = (x * x).grad_fn
assert type(builtin_node).__name__ == "MulBackward0"
assert not isinstance(builtin_node, BackwardCFunction)
assert isinstance(builtin_node, Node) and isinstance(node, Node)

grad_after_user_backward = x.grad.clone()
assert torch.equal(grad_after_user_backward, 2 * x.detach())

s = y.sum()
x.grad = None
# 따라가기: torch.Tensor.backward
torch.Tensor.backward(s, retain_graph=True)
assert torch.equal(x.grad, grad_after_user_backward)

x.grad = None
# 따라가기: torch.autograd.backward
torch.autograd.backward(s, retain_graph=True)
assert torch.equal(x.grad, grad_after_user_backward)

x.grad = None
# 네이티브: torch/csrc/autograd/python_engine.cpp :: THPEngine_run_backward
# 네이티브: torch/csrc/autograd/engine.cpp :: call_function
# 네이티브: torch/csrc/autograd/python_function.cpp :: PyNode::apply
# 따라가기: _engine_run_backward
_engine_run_backward(
    (s,), (torch.ones(()),), True, False, (), allow_unreachable=True, accumulate_grad=True
)
assert torch.equal(x.grad, grad_after_user_backward)

grad_out = torch.ones(3)
# 따라가기: BackwardCFunction.apply
grad_x = node.apply(grad_out)
assert torch.equal(grad_x, grad_after_user_backward)
# 따라가기: BackwardCFunction._get_user_fn
user_fn = node._get_user_fn()
# 따라가기: Square.backward
assert user_fn is Square.backward
assert torch.equal(user_fn(node, grad_out), grad_after_user_backward)

try:
    node(grad_out)
except TypeError as err:
    assert "not callable" in str(err)
else:
    raise AssertionError
