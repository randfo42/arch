import torch
from torch.autograd import _make_grads, _tensor_or_tensors_to_tuple
from torch.autograd.graph import _engine_run_backward
from torch.autograd.variable import ImperativeEngine, Variable

x = torch.tensor([3.0, 4.0])


def fresh_graph():
    w = torch.tensor([1.0, 2.0], requires_grad=True)
    return w, (w * x).sum()


w, loss = fresh_graph()
loss.backward()
expected_grad = x
assert torch.equal(w.grad, expected_grad)

w_a, loss_a = fresh_graph()
# 따라가기: torch.Tensor.backward
torch.Tensor.backward(loss_a)
assert torch.equal(w_a.grad, expected_grad)

w_b, loss_b = fresh_graph()
# 따라가기: torch.autograd.backward
torch.autograd.backward(loss_b)
assert torch.equal(w_b.grad, expected_grad)

w_c, loss_c = fresh_graph()
outputs = (loss_c,)
# 따라가기: torch.autograd._tensor_or_tensors_to_tuple
user_grads = _tensor_or_tensors_to_tuple(None, len(outputs))
assert user_grads == (None,)
# 따라가기: torch.autograd._make_grads
# 네이티브: aten/src/ATen/native/native_functions.yaml :: func: ones_like
seed_grads = _make_grads(outputs, user_grads, is_grads_batched=False)
assert seed_grads[0].shape == loss_c.shape == torch.Size([])
assert torch.equal(seed_grads[0], torch.ones_like(loss_c))
retain_graph = False
create_graph = False
# 따라가기: torch.autograd.graph._engine_run_backward
_engine_run_backward(
    outputs, seed_grads, retain_graph, create_graph, (), allow_unreachable=True, accumulate_grad=True
)
assert torch.equal(w_c.grad, expected_grad)

w_d, loss_d = fresh_graph()
# 따라가기: torch.autograd.variable.Variable._execution_engine
engine = Variable._execution_engine
assert isinstance(engine, ImperativeEngine)
# 네이티브: torch/csrc/autograd/python_engine.cpp :: THPEngine_run_backward
# 네이티브: torch/csrc/autograd/engine.cpp :: auto Engine::execute(
# 네이티브: torch/csrc/autograd/engine.cpp :: void Engine::evaluate_function(
engine.run_backward(
    (loss_d,), (torch.ones(()),), False, False, (), allow_unreachable=True, accumulate_grad=True
)
assert torch.equal(w_d.grad, expected_grad)

manual_w, manual_loss = fresh_graph()
# 따라가기: manual_loss.grad_fn
manual_sum_node = manual_loss.grad_fn
assert type(manual_sum_node).__name__ == "SumBackward0"
# 네이티브: torch/csrc/autograd/engine.cpp :: static variable_list call_function(
# 네이티브: torch/csrc/autograd/python_cpp_function.cpp :: THPCppFunction_call
# 네이티브: tools/autograd/derivatives.yaml :: self: grad.expand_symint(self.sym_sizes())
manual_grad_wrt_product = manual_sum_node(torch.ones(()))
assert torch.equal(manual_grad_wrt_product, torch.ones(2))
# 네이티브: torch/csrc/autograd/python_cpp_function.cpp :: THPCppFunction_next_functions
# 따라가기: manual_sum_node.next_functions
manual_mul_node, manual_mul_input_nr = manual_sum_node.next_functions[0]
assert type(manual_mul_node).__name__ == "MulBackward0" and manual_mul_input_nr == 0
# 네이티브: tools/autograd/derivatives.yaml :: self: mul_tensor_backward(grad, other, self.scalar_type())
manual_grad_wrt_w, manual_grad_wrt_x = manual_mul_node(manual_grad_wrt_product)
assert torch.equal(manual_grad_wrt_w, expected_grad) and manual_grad_wrt_x is None
manual_accumulate_node, _ = manual_mul_node.next_functions[0]
manual_x_edge = manual_mul_node.next_functions[1]
assert manual_x_edge == (None, 0)
assert type(manual_accumulate_node).__name__ == "AccumulateGrad"
# 따라가기: manual_accumulate_node.variable
assert manual_accumulate_node.variable is manual_w and manual_w.grad is None
# 네이티브: torch/csrc/autograd/functions/accumulate_grad.cpp :: AccumulateGrad::apply
manual_accumulate_node(manual_grad_wrt_w)
assert torch.equal(manual_w.grad, w.grad)

# 네이티브: torch/csrc/autograd/engine.cpp :: fn.release_variables();
graph_freed = False
try:
    # 네이티브: torch/csrc/autograd/saved_variable.cpp :: TORCH_CHECK(hooks_, ERR_BACKWARD_TWICE);
    loss.backward()
except RuntimeError as err:
    graph_freed = "backward through the graph a second time" in str(err)
assert graph_freed

w_r, loss_r = fresh_graph()
loss_r.backward(retain_graph=True)
# 네이티브: torch/csrc/autograd/functions/accumulate_grad.h :: static void accumulateGrad(
loss_r.backward()
assert torch.equal(w_r.grad, expected_grad + expected_grad)
