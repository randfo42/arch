import ast
import importlib.util
import inspect
import sys

import torch
from transformers import GPT2Config, GPT2LMHeadModel
from transformers.cache_utils import DynamicCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import CausalLMOutputWithCrossAttentions
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep
from transformers.models.gpt2 import modeling_gpt2
from transformers.models.gpt2.modeling_gpt2 import GPT2Attention, GPT2Block, GPT2MLP, GPT2Model
from transformers.pytorch_utils import Conv1D
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import ModelOutput, can_return_tuple, merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs


def wrapper_chain(fn):
    chain = []
    while fn is not None:
        chain.append(fn.__code__.co_qualname)
        fn = getattr(fn, "__wrapped__", None)
    return chain


torch.manual_seed(0)
cfg = GPT2Config(vocab_size=7, n_positions=32, n_embd=16, n_layer=2, n_head=2, bos_token_id=1, eos_token_id=1)
model = GPT2LMHeadModel(cfg).eval()
ids = torch.tensor([[1, 2, 3, 4, 5, 6]])

touched = set()
sys.setprofile(lambda frame, event, arg: event == "call" and touched.add(frame.f_code.co_filename))
out = model(input_ids=ids, labels=ids)
sys.setprofile(None)

# 따라가기: can_return_tuple
# 따라가기: deprecate_kwarg
assert wrapper_chain(GPT2LMHeadModel.forward) == [f"{can_return_tuple.__name__}.<locals>.wrapper",
    f"{deprecate_kwarg.__name__}.<locals>.wrapper.<locals>.wrapped_func", "GPT2LMHeadModel.forward"]
# 따라가기: merge_with_config_defaults
# 따라가기: capture_outputs
assert wrapper_chain(GPT2Model.forward)[:2] == [f"{merge_with_config_defaults.__name__}.<locals>.wrapper",
    f"{capture_outputs.__name__}.<locals>.wrapped_fn.<locals>.wrapper"]
# 따라가기: GradientCheckpointingLayer.__init_subclass__
assert wrapper_chain(GPT2Block.forward)[0] == GradientCheckpointingLayer.__init_subclass__.__qualname__ + ".<locals>.forward_with_checkpointing"

tr = model.transformer
# 따라가기: DynamicCache
cache = DynamicCache(config=cfg)
# 따라가기: GPT2Model.wte
inputs_embeds = tr.wte(ids)
# 따라가기: Cache.get_seq_length
position_ids = (torch.arange(ids.shape[1]) + cache.get_seq_length()).unsqueeze(0)
# 따라가기: GPT2Model.wpe
hidden = inputs_embeds + tr.wpe(position_ids)
# 따라가기: create_causal_mask
causal_mask = create_causal_mask(cfg, inputs_embeds, None, cache=cache, position_ids=position_ids)
# 따라가기: PreTrainedConfig._attn_implementation
assert cfg._attn_implementation == "sdpa" and causal_mask is None

for block in tr.h:
    attn = block.attn
    residual = hidden
    # 따라가기: GPT2Block.ln_1
    x = block.ln_1(hidden)
    # 따라가기: GPT2Attention.c_attn
    # 따라가기: Conv1D.forward
    q, k, v = Conv1D.forward(attn.c_attn, x).split(attn.split_size, dim=2)
    q, k, v = (t.view(*t.shape[:-1], -1, attn.head_dim).transpose(1, 2) for t in (q, k, v))
    # 따라가기: Cache.update
    k, v = cache.update(k, v, attn.layer_idx)
    # 따라가기: AttentionInterface.get_interface
    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(cfg._attn_implementation, modeling_gpt2.eager_attention_forward)
    # 따라가기: sdpa_attention_forward
    assert attention_interface is sdpa_attention_forward
    a, _ = attention_interface(attn, q, k, v, causal_mask, dropout=0.0, scaling=attn.scaling)
    # 따라가기: GPT2Attention.c_proj
    hidden = attn.c_proj(a.reshape(*a.shape[:-2], -1).contiguous()) + residual
    # 따라가기: GPT2MLP.forward
    hidden = hidden + GPT2MLP.forward(block.mlp, block.ln_2(hidden))

# 따라가기: GPT2Model.ln_f
hidden = tr.ln_f(hidden)
# 따라가기: slice_logits_to_keep
# 따라가기: GPT2LMHeadModel.lm_head
logits = model.lm_head(slice_logits_to_keep(hidden, 0))
# 따라가기: PreTrainedModel.loss_function
assert model.loss_function is ForCausalLMLoss
# 따라가기: ForCausalLMLoss
loss = ForCausalLMLoss(logits, ids, vocab_size=cfg.vocab_size)
assert torch.allclose(logits, out.logits, atol=1e-6) and torch.allclose(loss, out.loss, atol=1e-6)
assert len(cache.layers) == cfg.n_layer and torch.equal(out.cache.layers[1].keys, cache.layers[1].keys)

# 따라가기: CausalLMOutputWithCrossAttentions
assert type(out) is CausalLMOutputWithCrossAttentions and isinstance(out, dict)
assert out["logits"] is out.logits is out[1] and out[0] is out.loss
# 따라가기: ModelOutput.to_tuple
assert isinstance(out, ModelOutput) and len(out.to_tuple()) == 3 and list(out.keys()) == ["loss", "logits", "cache"]
as_tuple = model(input_ids=ids, labels=ids, return_dict=False)
assert type(as_tuple) is tuple and torch.allclose(as_tuple[1], out.logits)

gpt2_file = inspect.getsourcefile(modeling_gpt2)
for cls in (GPT2LMHeadModel, GPT2Model, GPT2Block, GPT2Attention, GPT2MLP):
    assert inspect.getsourcefile(cls) == gpt2_file

lib_files = {f.split("site-packages/transformers/")[1] for f in touched if "site-packages/transformers/" in f}
assert {f for f in lib_files if f.startswith("models/")} == {"models/gpt2/modeling_gpt2.py"}
assert {"pytorch_utils.py", "masking_utils.py", "cache_utils.py", "integrations/sdpa_attention.py", "loss/loss_utils.py"} <= lib_files

tree = ast.parse(inspect.getsource(modeling_gpt2))
imported = {importlib.util.resolve_name("." * n.level + (n.module or ""), modeling_gpt2.__package__)
            for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
assert {m for m in imported if m.startswith("transformers.models.")} == {"transformers.models.gpt2.configuration_gpt2"}
assert "# Copied from transformers.models.xlm.modeling_xlm.XLMSequenceSummary" in inspect.getsource(modeling_gpt2)
