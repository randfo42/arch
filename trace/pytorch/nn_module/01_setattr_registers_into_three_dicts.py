import torch
from torch import nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)
        self.scale = nn.Parameter(torch.ones(2))
        self.register_buffer("mean", torch.zeros(2))
        self.plain = torch.zeros(2)
        self.layers = [nn.Linear(2, 2)]
        self.blocks = nn.ModuleList([nn.Linear(2, 2)])


net = Net()
fc = net.fc

m = nn.Module.__new__(nn.Module)
assert "_parameters" not in m.__dict__
# 따라가기: nn.Module.__init__
nn.Module.__init__(m)
assert m.__dict__["_parameters"] == {} and m.__dict__["_buffers"] == {} and m.__dict__["_modules"] == {}

# 따라가기: nn.Module.__setattr__
nn.Module.__setattr__(m, "fc", nn.Linear(4, 2))
assert "fc" in m._modules and "fc" not in m.__dict__

# 따라가기: nn.Parameter.__new__
scale_param = nn.Parameter.__new__(nn.Parameter, torch.ones(2))
assert type(scale_param) is nn.Parameter and scale_param.requires_grad
# 네이티브: torch/csrc/autograd/python_variable.cpp :: THPVariable_make_subclass
scale = torch.Tensor._make_subclass(nn.Parameter, torch.ones(2), True)
assert type(scale) is nn.Parameter and scale.requires_grad
# 따라가기: nn.Module.register_parameter
m.register_parameter("scale", scale)
# 따라가기: nn.Module._parameters
assert m._parameters["scale"] is scale

# 따라가기: nn.Module.register_buffer
m.register_buffer("mean", torch.zeros(2))
# 따라가기: nn.Module._buffers
assert "mean" in m._buffers and "mean" not in m._non_persistent_buffers_set

plain = torch.zeros(2)
object.__setattr__(m, "plain", plain)
assert m.__dict__["plain"] is plain
object.__setattr__(m, "layers", [nn.Linear(2, 2)])

blocks = nn.ModuleList()
# 따라가기: nn.Module.add_module
blocks.add_module("0", nn.Linear(2, 2))
nn.Module.__setattr__(m, "blocks", blocks)
# 따라가기: nn.Module._modules
assert list(m._modules) == ["fc", "blocks"] and list(blocks._modules) == ["0"]

assert list(net._parameters) == list(m._parameters) == ["scale"]
assert list(net._buffers) == list(m._buffers) == ["mean"]
assert list(net._modules) == list(m._modules) == ["fc", "blocks"]
assert "plain" in net.__dict__ and "layers" in net.__dict__ and "plain" not in net._buffers

tensor_into_buffer_name = torch.ones(2)
nn.Module.__setattr__(m, "mean", tensor_into_buffer_name)
assert m._buffers["mean"] is tensor_into_buffer_name and "mean" not in m.__dict__
nn.Module.__setattr__(m, "running", nn.Buffer(torch.ones(2)))
assert "running" in m._buffers and "running" not in m.__dict__

assert "fc" not in net.__dict__
# 따라가기: nn.Module.__getattr__
assert nn.Module.__getattr__(net, "fc") is net._modules["fc"] is fc
assert nn.Module.__getattr__(net, "scale") is net._parameters["scale"]
assert nn.Module.__getattr__(net, "mean") is net._buffers["mean"]
assert net.plain is net.__dict__["plain"]

param_names = [name for name, _ in net.named_parameters()]
assert param_names == ["scale", "fc.weight", "fc.bias", "blocks.0.weight", "blocks.0.bias"]
assert all(p is not net.layers[0].weight for p in net.parameters())
state_keys = list(net.state_dict())
assert "plain" not in state_keys and "mean" in state_keys and "blocks.0.weight" in state_keys
assert not any(key.startswith("layers") for key in state_keys)


class ParamBeforeInit(nn.Module):
    def __init__(self):
        self.w = nn.Parameter(torch.ones(1))
        super().__init__()


try:
    ParamBeforeInit()
    raise AssertionError("expected AttributeError")
except AttributeError as e:
    assert "cannot assign parameters before Module.__init__() call" in str(e)

try:
    net.scale = torch.ones(2)
    raise AssertionError("expected TypeError")
except TypeError as e:
    assert "(torch.nn.Parameter or None expected)" in str(e)
assert net._parameters["scale"] is nn.Module.__getattr__(net, "scale")
