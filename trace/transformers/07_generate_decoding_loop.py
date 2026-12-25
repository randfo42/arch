import inspect

import torch
from transformers import DynamicCache, GPT2Config, GPT2LMHeadModel
from transformers.generation import GenerationMixin, LogitsProcessorList, StoppingCriteriaList
from transformers.generation.configuration_utils import GenerationMode
from transformers.generation.stopping_criteria import EosTokenCriteria, MaxLengthCriteria
from transformers.generation.utils import GENERATION_MODES_MAPPING, DeferredStopCheck, StopCheck

torch.manual_seed(0)
cfg = GPT2Config(vocab_size=7, n_positions=32, n_embd=16, n_layer=2, n_head=2, bos_token_id=1, eos_token_id=1, pad_token_id=0)
model = GPT2LMHeadModel(cfg).eval()
ids = torch.tensor([[2, 3]])
out = model.generate(ids, max_new_tokens=3, do_sample=False)

# 따라가기: GenerationMixin.generate
assert GenerationMixin in GPT2LMHeadModel.__mro__ and GPT2LMHeadModel.generate is GenerationMixin.generate

# 따라가기: GenerationMixin._prepare_generation_config
generation_config, model_kwargs = model._prepare_generation_config(None, max_new_tokens=3, do_sample=False)
assert model.generation_config.max_new_tokens is None and generation_config.max_new_tokens == 3
assert generation_config is not model.generation_config and model_kwargs == {}
# 따라가기: GenerationConfig.get_generation_mode
generation_mode = generation_config.get_generation_mode(None)
# 따라가기: GENERATION_MODES_MAPPING
# 따라가기: GenerationMixin._sample
assert generation_mode == GenerationMode.GREEDY_SEARCH and GENERATION_MODES_MAPPING[generation_mode] == "_sample"
# 따라가기: GenerationMixin._validate_model_kwargs
model._validate_model_kwargs(model_kwargs.copy())

# 따라가기: GenerationMixin._prepare_model_inputs
inputs_tensor, model_input_name, model_kwargs = model._prepare_model_inputs(ids, generation_config.bos_token_id, model_kwargs)
assert model_input_name == "input_ids" and inputs_tensor is ids
# 따라가기: GenerationMixin._prepare_special_tokens
model._prepare_special_tokens(generation_config, False, device=ids.device, batch_size=1)
assert generation_config._eos_token_tensor.tolist() == [1] and generation_config._pad_token_tensor.item() == 0
# 따라가기: GPT2LMHeadModel.forward
forward_params = set(inspect.signature(model.forward).parameters)
assert {"attention_mask", "position_ids", "cache", "logits_to_keep"} <= forward_params
# 따라가기: GenerationMixin._prepare_attention_mask_for_generation
attention_mask = model._prepare_attention_mask_for_generation(inputs_tensor, generation_config, model_kwargs)
assert attention_mask.tolist() == [[1, 1]]
model_kwargs["attention_mask"] = attention_mask
# 따라가기: GenerationMixin._prepare_position_ids_for_generation
model_kwargs["position_ids"] = model._prepare_position_ids_for_generation(inputs_tensor, model_kwargs)
assert model_kwargs["position_ids"].tolist() == [[0, 1]]
generation_config._mask_length = model_kwargs["attention_mask"].shape[1]
model_kwargs["attention_mask"] = None
input_ids = inputs_tensor
# 따라가기: GenerationMixin._prepare_generated_length
generation_config = model._prepare_generated_length(
    generation_config=generation_config, has_default_max_length=True, has_default_min_length=True,
    model_input_name="input_ids", inputs_tensor=inputs_tensor, input_ids_length=input_ids.shape[1],
)
assert generation_config.max_length == 5
# 따라가기: GenerationMixin._supports_logits_to_keep
assert model._supports_logits_to_keep()
model_kwargs["logits_to_keep"] = 1

# 따라가기: GenerationMixin._prepare_cache_for_generation
model._prepare_cache_for_generation(generation_config, model_kwargs, generation_mode, 1, generation_config.max_length - 1)
cache = model_kwargs["cache"]
# 따라가기: DynamicCache.layers
assert isinstance(cache, DynamicCache) and len(cache.layers) == cfg.n_layer and cache.get_seq_length() == 0

# 따라가기: GenerationMixin._get_logits_processor
logits_processor = model._get_logits_processor(
    generation_config=generation_config, input_ids_seq_length=2, encoder_input_ids=inputs_tensor,
    prefix_allowed_tokens_fn=None, logits_processor=LogitsProcessorList(), device=ids.device, model_kwargs=model_kwargs,
)
assert len(logits_processor) == 0
# 따라가기: GenerationMixin._get_stopping_criteria
stopping_criteria = model._get_stopping_criteria(generation_config, stopping_criteria=StoppingCriteriaList())
assert [type(c) for c in stopping_criteria] == [MaxLengthCriteria, EosTokenCriteria] and stopping_criteria.max_length == 5
model_kwargs["use_cache"] = generation_config.use_cache

unfinished_sequences, pad_token_id = torch.ones(1, dtype=torch.long), generation_config._pad_token_tensor
# 따라가기: GenerationMixin._valid_auto_compile_criteria
assert not model._valid_auto_compile_criteria(model_kwargs, generation_config)
# 따라가기: torch.nn.Module.__call__
model_forward = model.__call__
# 따라가기: GenerationMixin._prefill
outputs = model._prefill(input_ids, generation_config, model_kwargs, is_first_iteration=True)
assert outputs.logits.shape == (1, 1, cfg.vocab_size) and outputs["cache"] is cache and cache.get_seq_length() == 2
# 따라가기: DeferredStopCheck.is_supported
assert not DeferredStopCheck.is_supported(input_ids.device, cache, False, is_assistant=False, is_compiled=False)
stop_check = StopCheck(None)
fed_lengths, key_lengths = [], []
for step in range(3):
    if step > 0:
        # 따라가기: GenerationMixin.prepare_inputs_for_generation
        model_inputs = model.prepare_inputs_for_generation(input_ids, next_sequence_length=1, **model_kwargs)
        fed_lengths.append(model_inputs["input_ids"].shape[1])
        assert model_inputs["cache"] is cache and model_inputs["position_ids"].tolist() == [[input_ids.shape[1] - 1]]
        outputs = model_forward(**model_inputs, return_dict=True)
    # 따라가기: GenerationMixin._update_model_kwargs_for_generation
    model_kwargs = model._update_model_kwargs_for_generation(outputs, model_kwargs, is_encoder_decoder=False)
    # 따라가기: DynamicLayer.keys
    key_lengths.append(model_kwargs["cache"].layers[0].keys.shape[-2])
    next_token_logits = outputs.logits[:, -1].to(copy=True, dtype=torch.float32)
    # 따라가기: LogitsProcessorList.__call__
    next_token_scores = LogitsProcessorList.__call__(logits_processor, input_ids, next_token_logits)
    next_tokens = torch.argmax(next_token_scores, dim=-1)
    next_tokens = next_tokens * unfinished_sequences + pad_token_id * (1 - unfinished_sequences)
    input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
    # 따라가기: StoppingCriteriaList.__call__
    unfinished_sequences = unfinished_sequences & ~StoppingCriteriaList.__call__(stopping_criteria, input_ids, None)
    # 따라가기: StopCheck.__call__
    this_peer_finished = StopCheck.__call__(stop_check, unfinished_sequences, next_tokens, input_ids.shape[1])

assert torch.equal(input_ids, out) and this_peer_finished
assert fed_lengths == [1, 1] and key_lengths == [2, 3, 4]
assert model_kwargs["cache"] is cache and cache.get_seq_length() == 4

try:
    model.generate(ids, max_new_tokens=3, do_sample=False, foo=1)
except ValueError as e:
    assert "['foo']" in str(e)
else:
    raise AssertionError
