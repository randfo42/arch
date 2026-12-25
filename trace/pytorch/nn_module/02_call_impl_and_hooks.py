import torch
from torch import nn
from torch.nn.modules import module as module_py
from torch.utils.hooks import BackwardHook, RemovableHandle

torch.manual_seed(0)
x = torch.randn(3, 4)
calls = []


def double_input(module, args):
    calls.append("pre")
    return (args[0] * 2,)


def shift_output(module, args, output):
    calls.append("post")
    return output + 1


layer = nn.Linear(4, 2)
pre_handle = layer.register_forward_pre_hook(double_input)
post_handle = layer.register_forward_hook(shift_output)
out = layer(x)
plain = nn.Linear(4, 2)
plain_out = plain(x)
assert calls == ["pre", "post"]

# 따라가기: nn.Module._wrapped_call_impl
assert nn.Module.__call__ is nn.Module._wrapped_call_impl
assert layer._compiled_call_impl is None
calls.clear()
out_wrapped = nn.Module._wrapped_call_impl(layer, x)
# 따라가기: nn.Module._call_impl
out_call_impl = nn.Module._call_impl(layer, x)
assert torch.equal(out_wrapped, out) and torch.equal(out_call_impl, out)
assert calls == ["pre", "post", "pre", "post"]

# 네이티브: torch/csrc/jit/python/init.cpp :: _is_tracing
assert torch._C._is_tracing() is False
# 따라가기: module_py._global_forward_hooks
global_hook_dicts = [module_py._global_forward_hooks, module_py._global_forward_pre_hooks, module_py._global_backward_hooks, module_py._global_backward_pre_hooks]
plain_hook_dicts = [plain._forward_hooks, plain._forward_pre_hooks, plain._backward_hooks, plain._backward_pre_hooks]
assert not any(global_hook_dicts) and not any(plain_hook_dicts)
# 따라가기: nn.Linear.forward
assert torch.equal(nn.Linear.forward(plain, x), plain_out)

calls.clear()
args = (x,)
# 따라가기: layer._forward_pre_hooks
for hook_id, hook in layer._forward_pre_hooks.items():
    assert hook_id == pre_handle.id and hook_id not in layer._forward_pre_hooks_with_kwargs
    new_args = hook(layer, args)
    if new_args is not None:
        args = new_args
assert torch.equal(args[0], x * 2)
result = nn.Linear.forward(layer, *args)
# 따라가기: layer._forward_hooks
for hook_id, hook in layer._forward_hooks.items():
    assert hook_id == post_handle.id and hook_id not in layer._forward_hooks_with_kwargs
    new_result = hook(layer, args, result)
    if new_result is not None:
        result = new_result
assert calls == ["pre", "post"]
assert torch.equal(result, out)

calls.clear()
forward_only = layer.forward(x)
assert calls == []
assert not torch.equal(forward_only, out)

assert isinstance(post_handle, RemovableHandle)
assert post_handle.hooks_dict_ref() is layer._forward_hooks
# 따라가기: RemovableHandle.remove
post_handle.remove()
pre_handle.remove()
assert len(layer._forward_hooks) == 0 and len(layer._forward_pre_hooks) == 0
assert torch.equal(layer(x), forward_only)
assert calls == []

grad_outputs = []
watched = nn.Linear(4, 2)
watched.register_full_backward_hook(lambda module, grad_input, grad_output: grad_outputs.append(grad_output[0]))
x_req = x.clone().requires_grad_()
watched_out = watched(x_req)
# 따라가기: watched._backward_hooks
assert len(watched._backward_hooks) == 1 and watched._is_full_backward_hook is True
# 따라가기: nn.Module._get_backward_hooks
full_backward_hooks, non_full_backward_hooks = watched._get_backward_hooks()
assert len(full_backward_hooks) == 1 and non_full_backward_hooks == []
assert len(watched._backward_pre_hooks) == 0
backward_pre_hooks = []
# 따라가기: BackwardHook
bw_hook = BackwardHook(watched, full_backward_hooks, backward_pre_hooks)
# 따라가기: BackwardHook.setup_input_hook
hooked_args = bw_hook.setup_input_hook((x_req,))
# 따라가기: BackwardHook.setup_output_hook
hooked_out = bw_hook.setup_output_hook(nn.Linear.forward(watched, *hooked_args))
assert torch.equal(hooked_out, watched_out)
assert type(hooked_out.grad_fn).__name__ == type(watched_out.grad_fn).__name__ == "BackwardHookFunctionBackward"
output_wrapper = watched_out.grad_fn
assert type(output_wrapper).__name__ == "BackwardHookFunctionBackward"
addmm_node = output_wrapper.next_functions[0][0]
assert type(addmm_node).__name__ == "AddmmBackward0"
input_wrapper = addmm_node.next_functions[1][0]
assert type(input_wrapper).__name__ == "BackwardHookFunctionBackward"
assert torch.equal(watched_out, nn.Linear.forward(watched, x))
watched_out.sum().backward()
assert len(grad_outputs) == 1 and torch.equal(grad_outputs[0], torch.ones(3, 2))
