import torch
from torch._C import DispatchKey

w = torch.randn(3, requires_grad=True)
normal = torch.zeros(3)

with torch.no_grad():
    y = w * 2
with torch.inference_mode():
    t = w * 2

assert y.requires_grad is False and y.grad_fn is None and not y.is_inference()
assert t.requires_grad is False and t.grad_fn is None and t.is_inference()

# 따라가기: torch.autograd.grad_mode.no_grad
no_grad_ctx = torch.no_grad()
# 따라가기: torch.autograd.grad_mode.no_grad.__enter__
# 네이티브: torch/csrc/autograd/init.cpp :: is_grad_enabled
# 네이티브: c10/core/GradMode.cpp :: GradMode::is_enabled
no_grad_ctx.__enter__()
# 따라가기: no_grad_ctx.prev
assert no_grad_ctx.prev is True and torch.is_grad_enabled() is False
# 네이티브: torch/csrc/utils/python_dispatch.cpp :: _dispatch_tls_is_dispatch_key_excluded
autograd_excluded_in_no_grad = torch._C._dispatch_tls_is_dispatch_key_excluded(DispatchKey.AutogradFunctionality)
inplace_view_included_in_no_grad = torch._C._dispatch_tls_is_dispatch_key_included(DispatchKey.ADInplaceOrView)
assert autograd_excluded_in_no_grad is False and inplace_view_included_in_no_grad is True
assert torch.is_inference_mode_enabled() is False
# 네이티브: torch/csrc/autograd/functions/utils.h :: inline bool compute_requires_grad(
y_manual = w * 2
assert y_manual.requires_grad is False and y_manual.grad_fn is None
assert y_manual.is_inference() is False and y_manual._version == 0
# 따라가기: torch.autograd.grad_mode.set_grad_enabled
# 네이티브: torch/csrc/autograd/init.cpp :: set_grad_enabled
# 네이티브: c10/core/GradMode.cpp :: GradMode::set_enabled
# 네이티브: c10/core/AutogradState.h :: set_grad_mode
grad_restore = torch.set_grad_enabled(no_grad_ctx.prev)
assert grad_restore.prev is False and grad_restore.mode is True
assert torch.is_grad_enabled() is True
assert torch.equal(y_manual, y)

# 따라가기: torch.autograd.grad_mode.inference_mode
inference_ctx = torch.inference_mode()
# 따라가기: torch.autograd.grad_mode.inference_mode._inference_mode_context
# 따라가기: torch._C._InferenceMode
# 네이티브: torch/csrc/autograd/init.cpp :: py_context_manager_DEPRECATED<c10::InferenceMode, bool>
# 네이티브: torch/csrc/utils/python_raii.h :: DeprecatedRAIIContextManager
# 네이티브: c10/core/InferenceMode.h :: InferenceMode(bool enabled = true)
inference_ctx._inference_mode_context = torch._C._InferenceMode(inference_ctx.mode)
# 따라가기: torch.is_inference_mode_enabled
# 네이티브: torch/csrc/autograd/init.cpp :: is_inference_mode_enabled
# 네이티브: c10/core/InferenceMode.cpp :: AutogradState::get_tls_state().get_inference_mode()
guard_active_before_enter = torch.is_inference_mode_enabled()
assert guard_active_before_enter is True
inference_ctx._inference_mode_context.__enter__()
assert torch.is_inference_mode_enabled() is True and torch.is_grad_enabled() is False
autograd_excluded_in_inference = torch._C._dispatch_tls_is_dispatch_key_excluded(DispatchKey.AutogradFunctionality)
inplace_view_included_in_inference = torch._C._dispatch_tls_is_dispatch_key_included(DispatchKey.ADInplaceOrView)
assert autograd_excluded_in_inference is True and inplace_view_included_in_inference is False
t_manual = w * 2
# 따라가기: torch.Tensor.is_inference
# 네이티브: aten/src/ATen/native/native_functions.yaml :: func: is_inference(Tensor self) -> bool
assert t_manual.is_inference() and t_manual.requires_grad is False and t_manual.grad_fn is None
version_before = normal._version
normal.add_(1)
assert normal._version == version_before + 1 and normal.is_inference() is False
try:
    # 따라가기: torch.Tensor._version
    # 네이티브: torch/csrc/autograd/python_variable.cpp :: THPVariable_get_version
    # 네이티브: c10/core/TensorImpl.h :: Inference tensors do not track version counter.
    t_manual._version
    version_error = None
except RuntimeError as e:
    version_error = e
assert version_error is not None
t_manual.add_(1)
# 따라가기: torch.autograd.grad_mode.inference_mode.__exit__
inference_ctx.__exit__(None, None, None)
assert torch.is_inference_mode_enabled() is False and torch.is_grad_enabled() is True
assert torch._C._dispatch_tls_is_dispatch_key_excluded(DispatchKey.AutogradFunctionality) is False

try:
    # 네이티브: c10/core/TensorImpl.h :: Inplace update to inference tensor outside InferenceMode is not allowed.
    t.add_(1)
    inplace_error = None
except RuntimeError as e:
    inplace_error = e
assert "Inplace update to inference tensor outside InferenceMode" in str(inplace_error)

try:
    # 네이티브: tools/autograd/derivatives.yaml :: self: mul_tensor_backward(grad, other, self.scalar_type())
    # 네이티브: torch/csrc/autograd/saved_variable.cpp :: Inference tensors cannot be saved for backward.
    w.mul(t)
    save_error = None
except RuntimeError as e:
    save_error = e
assert "Inference tensors cannot be saved for backward" in str(save_error)

try:
    # 네이티브: c10/core/TensorImpl.cpp :: Setting requires_grad=True on inference tensor outside InferenceMode is not allowed.
    t.requires_grad_()
    requires_grad_error = None
except RuntimeError as e:
    requires_grad_error = e
assert requires_grad_error is not None

normal_copy = t.clone()
assert normal_copy.is_inference() is False
copy_version_before = normal_copy._version
normal_copy.add_(1)
assert normal_copy._version == copy_version_before + 1
