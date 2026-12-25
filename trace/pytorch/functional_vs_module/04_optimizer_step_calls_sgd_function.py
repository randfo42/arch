import torch
from torch import nn
from torch.optim import SGD, Optimizer
from torch.optim.optimizer import _default_to_fused_or_foreach, _use_grad_for_differentiable
from torch.optim.sgd import _single_tensor_sgd, sgd
from torch.utils._foreach_utils import _get_foreach_kernels_supported_devices

torch.manual_seed(0)
model = nn.Linear(3, 2)
x = torch.randn(4, 3)
opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)

model(x).pow(2).sum().backward()
params_before_step1 = [p.detach().clone() for p in model.parameters()]
grads_step1 = [p.grad.clone() for p in model.parameters()]
assert len(opt.state) == 0
opt.step()
opt.zero_grad()
model(x).pow(2).sum().backward()
params_before_step2 = [p.detach().clone() for p in model.parameters()]
grads_step2 = [p.grad.clone() for p in model.parameters()]
bufs_before_step2 = [opt.state[p]["momentum_buffer"].clone() for p in model.parameters()]
opt.step()
params_after_step2 = [p.detach().clone() for p in model.parameters()]

# 따라가기: SGD.step
assert SGD.step.hooked is True
# 따라가기: Optimizer.profile_hook_step
assert SGD.step.__code__ is Optimizer.profile_hook_step(lambda self: None).__code__
use_grad_layer = SGD.step.__wrapped__
# 따라가기: torch.optim.optimizer._use_grad_for_differentiable
assert use_grad_layer.__code__ is _use_grad_for_differentiable(lambda self: None).__code__
raw_sgd_step = use_grad_layer.__wrapped__
assert raw_sgd_step.__qualname__ == "SGD.step"

# 따라가기: opt.defaults
assert opt.defaults["differentiable"] is False
prev_grad = torch.is_grad_enabled()
# 따라가기: torch.set_grad_enabled
# 네이티브: torch/csrc/autograd/init.cpp :: "_set_grad_enabled"
torch.set_grad_enabled(opt.defaults["differentiable"])
assert not torch.is_grad_enabled()


replay_params = [nn.Parameter(p.clone()) for p in params_before_step2]
for replay_param, grad in zip(replay_params, grads_step2):
    replay_param.grad = grad.clone()
replay_opt = SGD(replay_params, lr=0.1, momentum=0.9)
for replay_param, buf in zip(replay_params, bufs_before_step2):
    replay_opt.state[replay_param]["momentum_buffer"] = buf.clone()

# 따라가기: replay_opt.param_groups
group = replay_opt.param_groups[0]
assert group["lr"] == 0.1 and group["momentum"] == 0.9 and group["foreach"] is None
params, grads, momentum_buffer_list = [], [], []
# 따라가기: SGD._init_group
has_sparse_grad = SGD._init_group(replay_opt, group, params, grads, momentum_buffer_list)
assert has_sparse_grad is False
assert all(p is q for p, q in zip(params, replay_params))
assert all(g is p.grad for g, p in zip(grads, params))
# 따라가기: replay_opt.state
assert all(b is replay_opt.state[p]["momentum_buffer"] for b, p in zip(momentum_buffer_list, params))

# 따라가기: torch.optim.sgd.sgd
sgd(params, grads, momentum_buffer_list, weight_decay=group["weight_decay"], momentum=group["momentum"], lr=group["lr"], dampening=group["dampening"], nesterov=group["nesterov"], maximize=group["maximize"], has_sparse_grad=has_sparse_grad, foreach=group["foreach"], fused=group["fused"], grad_scale=None, found_inf=None)
assert all(torch.equal(r, p) for r, p in zip(replay_params, params_after_step2))

# 따라가기: torch.optim.optimizer._default_to_fused_or_foreach
fused, foreach = _default_to_fused_or_foreach(params, differentiable=False, use_fused=False)
# 따라가기: torch.utils._foreach_utils._get_foreach_kernels_supported_devices
assert "cpu" not in _get_foreach_kernels_supported_devices()
assert (fused, foreach) == (False, False)

inner_params = [p.clone() for p in params_before_step2]
inner_bufs = [b.clone() for b in bufs_before_step2]
# 따라가기: torch.optim.sgd._single_tensor_sgd
_single_tensor_sgd(inner_params, grads_step2, inner_bufs, None, None, weight_decay=0, momentum=0.9, lr=0.1, dampening=0, nesterov=False, maximize=False, has_sparse_grad=False)
assert all(torch.equal(r, p) for r, p in zip(inner_params, params_after_step2))

manual_param = params_before_step2[0].clone()
manual_buf = bufs_before_step2[0].clone()
# 네이티브: aten/src/ATen/native/native_functions.yaml :: - func: mul_.Tensor(Tensor(a!) self, Tensor other) -> Tensor(a!)
manual_buf.mul_(0.9)
# 네이티브: aten/src/ATen/native/native_functions.yaml :: - func: add_.Tensor(Tensor(a!) self, Tensor other, *, Scalar alpha=1) -> Tensor(a!)
manual_buf.add_(grads_step2[0], alpha=1 - 0)
# 네이티브: aten/src/ATen/native/native_functions.yaml :: - func: add_.Tensor(Tensor(a!) self, Tensor other, *, Scalar alpha=1) -> Tensor(a!)
manual_param.add_(manual_buf, alpha=-0.1)
assert torch.equal(manual_param, params_after_step2[0])
assert torch.equal(manual_buf, inner_bufs[0])

for p, momentum_buffer in zip(params, momentum_buffer_list, strict=True):
    # 따라가기: replay_opt.state
    state = replay_opt.state[p]
    state["momentum_buffer"] = momentum_buffer
model_params = list(model.parameters())
assert all(torch.equal(replay_opt.state[r]["momentum_buffer"], opt.state[p]["momentum_buffer"]) for r, p in zip(replay_params, model_params))

first_step_params = [p.clone() for p in params_before_step1]
first_step_bufs = [None, None]
sgd(first_step_params, grads_step1, first_step_bufs, weight_decay=0, momentum=0.9, lr=0.1, dampening=0, nesterov=False, maximize=False)
assert all(torch.equal(b, g) for b, g in zip(first_step_bufs, grads_step1))
assert all(torch.equal(r, p) for r, p in zip(first_step_params, params_before_step2))
torch.set_grad_enabled(prev_grad)

# 따라가기: Optimizer.zero_grad
opt.zero_grad()
assert all(p.grad is None for p in model.parameters())
# 따라가기: Optimizer.state_dict
saved = opt.state_dict()
assert list(saved) == ["state", "param_groups"]
assert list(saved["state"][0]) == ["momentum_buffer"]
assert saved["param_groups"][0]["params"] == [0, 1]
