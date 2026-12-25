import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.modules.batchnorm import _BatchNorm

torch.manual_seed(0)
x = torch.randn(8, 3)
bn = nn.BatchNorm1d(3)
out = bn(x)
bn.eval()
out_eval = bn(x)

fresh = nn.BatchNorm1d(3)
# 따라가기: nn.Module._parameters
assert list(fresh._parameters) == ["weight", "bias"]
# 따라가기: nn.Module._buffers
assert list(fresh._buffers) == ["running_mean", "running_var", "num_batches_tracked"]

# 따라가기: nn.Module._call_impl
out1 = nn.Module._call_impl(nn.BatchNorm1d(3), x)
# 따라가기: _BatchNorm.forward
out2 = _BatchNorm.forward(nn.BatchNorm1d(3), x)

state = nn.BatchNorm1d(3)
# 따라가기: nn.BatchNorm1d._check_input_dim
state._check_input_dim(x)
# 따라가기: nn.Module.__getattr__
nn.Module.__getattr__(state, "num_batches_tracked").add_(1)
assert state.num_batches_tracked.item() == 1
exponential_average_factor = state.momentum
bn_training = state.training
running_mean_passed = state._buffers["running_mean"]
running_var_passed = state._buffers["running_var"]
running_mean_before = running_mean_passed.clone()
# 따라가기: F.batch_norm
out3 = F.batch_norm(x, running_mean_passed, running_var_passed, state._parameters["weight"], state._parameters["bias"], bn_training, exponential_average_factor, state.eps)
assert not torch.equal(running_mean_passed, running_mean_before)
assert state.running_mean is running_mean_passed

# 따라가기: F._verify_batch_size
F._verify_batch_size(x.size())
try:
    F._verify_batch_size([1, 3])
    raise AssertionError
except ValueError:
    pass

weight = fresh.weight.detach().clone()
bias = fresh.bias.detach().clone()
rm4, rv4 = fresh.running_mean.clone(), fresh.running_var.clone()
# 따라가기: torch.backends.cudnn.enabled
# 네이티브: aten/src/ATen/native/native_functions.yaml :: func: batch_norm(
out4 = torch.batch_norm(x, weight, bias, rm4, rv4, True, 0.1, 1e-5, torch.backends.cudnn.enabled)
assert not torch.equal(rm4, fresh.running_mean)

rm5, rv5 = fresh.running_mean.clone(), fresh.running_var.clone()
# 네이티브: aten/src/ATen/native/Normalization.cpp :: _batch_norm_impl_index
out5, save_mean5, save_invstd5, reserve5, impl_index = torch.ops.aten._batch_norm_impl_index(x, weight, bias, rm5, rv5, True, 0.1, 1e-5, torch.backends.cudnn.enabled)
assert impl_index == 0

rm6, rv6 = fresh.running_mean.clone(), fresh.running_var.clone()
# 네이티브: aten/src/ATen/native/native_functions.yaml :: func: native_batch_norm(Tensor input
# 네이티브: aten/src/ATen/native/Normalization.cpp :: batch_norm_cpu_update_stats_template
out6, save_mean6, save_invstd6 = torch.ops.aten.native_batch_norm(x, weight, bias, rm6, rv6, True, 0.1, 1e-5)
assert torch.allclose(save_mean6, x.mean(0))
assert torch.allclose(rm6, 0.9 * fresh.running_mean + 0.1 * x.mean(0))
assert torch.allclose(rv6, 0.9 * fresh.running_var + 0.1 * x.var(0, unbiased=True))

for o in (out1, out2, out3, out4, out5, out6):
    assert torch.allclose(o, out)
for rm in (rm4, rm5, rm6, running_mean_passed):
    assert torch.allclose(rm, bn.running_mean)
assert bn.num_batches_tracked.item() == 1

bn_training_in_eval = (bn.running_mean is None) and (bn.running_var is None)
assert bn.training is False and bn_training_in_eval is False
running_mean_eval = bn.running_mean.clone()
out_eval2 = F.batch_norm(x, bn.running_mean, bn.running_var, bn.weight, bn.bias, bn_training_in_eval, bn.momentum, bn.eps)
assert torch.equal(bn.running_mean, running_mean_eval)
assert bn.num_batches_tracked.item() == 1
expected_eval = (x - bn.running_mean) / torch.sqrt(bn.running_var + bn.eps) * bn.weight + bn.bias
assert torch.allclose(out_eval, out_eval2) and torch.allclose(out_eval, expected_eval)

stateless = nn.BatchNorm1d(3, track_running_stats=False).eval()
assert stateless._buffers == {"running_mean": None, "running_var": None, "num_batches_tracked": None}
out_stateless = stateless(x)
assert torch.allclose(out_stateless, F.batch_norm(x, None, None, stateless.weight, stateless.bias, True, 0.1, stateless.eps))
