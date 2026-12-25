import torch
import torch._VF
import torch.nn.functional as F
from torch import nn

x = torch.randn(4, 8)
drop = nn.Dropout(p=0.5)
torch.manual_seed(0)
train_out = drop(x)
drop.eval()
eval_out = drop(x)

# 따라가기: nn.Module._parameters
# 따라가기: nn.Module._buffers
assert dict(drop._parameters) == {} and dict(drop._buffers) == {}
# 따라가기: nn.Module.training
module_state = (drop.p, drop.inplace, drop.training)
assert module_state == (0.5, False, False)
assert not torch.equal(train_out, x)
assert eval_out is x

drop.train()
torch.manual_seed(0)
# 따라가기: nn.Module._wrapped_call_impl
out_wrapped = nn.Module._wrapped_call_impl(drop, x)
torch.manual_seed(0)
# 따라가기: nn.Module._call_impl
out_call_impl = nn.Module._call_impl(drop, x)
torch.manual_seed(0)
# 따라가기: nn.Dropout.forward
out_forward = nn.Dropout.forward(drop, x)
torch.manual_seed(0)
# 따라가기: F.dropout
out_functional = F.dropout(x, drop.p, drop.training, drop.inplace)
vf_module_type = type(torch._VF)
# 따라가기: torch._VF.VFModule.vf
assert vf_module_type.__name__ == "VFModule" and torch._VF.vf is torch._C._VariableFunctions
# 따라가기: torch._VF.VFModule.__getattr__
vf_dropout = vf_module_type.__getattr__(torch._VF, "dropout")
assert vf_dropout is torch._VF.dropout is torch._C._VariableFunctions.dropout
torch.manual_seed(0)
# 네이티브: torch/csrc/autograd/python_torch_functions_manual.cpp :: "_VariableFunctions"
# 네이티브: aten/src/ATen/native/native_functions.yaml :: func: dropout(Tensor input, float p, bool train) -> Tensor
# 네이티브: aten/src/ATen/native/Dropout.cpp :: Tensor dropout(const Tensor& input, double p, bool train)
out_native = vf_dropout(x, drop.p, drop.training)
for out in (out_wrapped, out_call_impl, out_forward, out_functional, out_native):
    assert torch.equal(out, train_out)
kept_scaled = train_out[train_out != 0]
assert torch.allclose(kept_scaled, x[train_out != 0] / (1 - drop.p))

inplace_drop = nn.Dropout(p=0.5, inplace=True)
x_inplace = x.clone()
torch.manual_seed(0)
inplace_out = inplace_drop(x_inplace)
x_inplace_direct = x.clone()
torch.manual_seed(0)
# 네이티브: aten/src/ATen/native/native_functions.yaml :: func: dropout_(Tensor(a!) self, float p, bool train) -> Tensor(a!)
# 네이티브: aten/src/ATen/native/Dropout.cpp :: Tensor& dropout_(Tensor& input, double p, bool train)
inplace_direct = torch._VF.dropout_(x_inplace_direct, 0.5, True)
assert inplace_out is x_inplace and inplace_direct is x_inplace_direct
assert torch.equal(x_inplace, train_out) and torch.equal(x_inplace_direct, train_out)

# 따라가기: nn.Module.eval
nn.Module.eval(drop)
assert drop.training is False
drop.training = True
# 따라가기: nn.Module.train
nn.Module.train(drop, False)
assert drop.training is False
# 네이티브: aten/src/ATen/native/Dropout.cpp :: if (p == 0 || !train || input.sym_numel() == 0) {
eval_native = torch._VF.dropout(x, drop.p, drop.training)
assert eval_native is x and nn.Dropout.forward(drop, x) is x


class ForgetsTrainingFlag(nn.Module):
    def forward(self, inp):
        return F.dropout(inp, 0.5)


class PassesTrainingFlag(nn.Module):
    def forward(self, inp):
        return F.dropout(inp, 0.5, self.training)


forgets_flag = ForgetsTrainingFlag().eval()
passes_flag = PassesTrainingFlag().eval()
assert forgets_flag.training is False and passes_flag.training is False
torch.manual_seed(0)
forgets_eval_out = forgets_flag(x)
passes_eval_out = passes_flag(x)
assert not torch.equal(forgets_eval_out, x)
assert torch.equal(forgets_eval_out, train_out)
assert passes_eval_out is x

try:
    F.dropout(x, p=1.5)
    raised = False
except ValueError as err:
    raised = "between 0 and 1" in str(err)
assert raised
