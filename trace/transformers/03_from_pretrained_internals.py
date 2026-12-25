import tempfile

import torch
from safetensors import safe_open
from transformers import GenerationConfig, GPT2Config, GPT2ForSequenceClassification, GPT2LMHeadModel
from transformers.conversion_mapping import get_model_conversion_mapping
from transformers.core_model_loading import convert_and_load_state_dict_in_model
from transformers.modeling_utils import (
    LoadStateDictConfig,
    PreTrainedModel,
    _get_dtype,
    _get_resolved_checkpoint_files,
)
from transformers.utils.generic import ContextManagers

cfg = GPT2Config(vocab_size=7, n_positions=32, n_embd=16, n_layer=2, n_head=2, bos_token_id=1, eos_token_id=1)

with tempfile.TemporaryDirectory() as d:
    GPT2LMHeadModel(cfg).save_pretrained(d)

    model = GPT2LMHeadModel.from_pretrained(d)

    assert "from_pretrained" not in GPT2LMHeadModel.__dict__
    # 따라가기: PreTrainedModel.from_pretrained
    assert GPT2LMHeadModel.from_pretrained.__func__ is PreTrainedModel.__dict__["from_pretrained"].__func__

    # 따라가기: GPT2LMHeadModel.config_class
    # 따라가기: PreTrainedConfig.from_pretrained
    config, model_kwargs = GPT2LMHeadModel.config_class.from_pretrained(d, return_unused_kwargs=True)
    assert type(config) is GPT2Config and model_kwargs == {}

    # 따라가기: _get_resolved_checkpoint_files
    checkpoint_files, sharded_metadata = _get_resolved_checkpoint_files(
        pretrained_model_name_or_path=d, variant=None, gguf_file=None, use_safetensors=None,
        user_agent=None, is_remote_code=GPT2LMHeadModel.is_remote_code(),
    )
    assert checkpoint_files[0].endswith("model.safetensors") and sharded_metadata is None

    # 따라가기: _get_dtype
    config, dtype = _get_dtype(None, checkpoint_files, config, sharded_metadata, None, True)
    config.name_or_path = d
    assert dtype == torch.float32

    # 따라가기: PreTrainedModel.get_init_context
    init_context = GPT2LMHeadModel.get_init_context(dtype, False, False, None, config)
    assert torch.device("meta") in init_context
    with ContextManagers(init_context):
        # 따라가기: GPT2LMHeadModel
        empty = GPT2LMHeadModel(config)
    assert empty.transformer.wte.weight.device.type == "meta"
    assert empty.lm_head.weight is not empty.transformer.wte.weight

    # 따라가기: PreTrainedModel._get_dtype_plan
    dtype_plan = empty._get_dtype_plan(dtype)
    # 따라가기: get_model_conversion_mapping
    weight_mapping = get_model_conversion_mapping(empty, None, None)
    # 따라가기: LoadStateDictConfig
    load_config = LoadStateDictConfig(
        pretrained_model_name_or_path=d, sharded_metadata=sharded_metadata, dtype=dtype,
        dtype_plan=dtype_plan, weight_mapping=weight_mapping,
    )

    file_pointer = safe_open(checkpoint_files[0], framework="pt", device="cpu", backend="mmap")
    merged_state_dict = {k: file_pointer.get_slice(k) for k in file_pointer.keys()}
    assert "lm_head.weight" not in merged_state_dict and len(merged_state_dict) == 28

    # 따라가기: convert_and_load_state_dict_in_model
    loading_info, disk_offload_index = convert_and_load_state_dict_in_model(
        model=empty, state_dict=merged_state_dict, load_config=load_config, disk_offload_index=None
    )
    file_pointer.__exit__(None, None, None)
    assert loading_info.missing_keys == {"lm_head.weight"}
    assert empty.transformer.wte.weight.device.type == "cpu"
    assert empty.transformer.wte.weight._is_hf_initialized
    assert empty.lm_head.weight.device.type == "meta"

    # 따라가기: PreTrainedModel._finalize_model_loading
    loading_info = GPT2LMHeadModel._finalize_model_loading(empty, load_config, loading_info)
    assert empty.lm_head.weight is empty.transformer.wte.weight
    assert loading_info.missing_keys == set()

    # 따라가기: PreTrainedModel.eval
    empty.eval()
    # 따라가기: GenerationConfig.from_pretrained
    empty.generation_config = GenerationConfig.from_pretrained(d)

    assert not model.training and not empty.training
    assert model.lm_head.weight is model.transformer.wte.weight
    expected, rebuilt = model.state_dict(), empty.state_dict()
    assert expected.keys() == rebuilt.keys()
    assert all(torch.equal(expected[k], rebuilt[k]) for k in expected)
    assert model.generation_config.to_dict() == empty.generation_config.to_dict()

    classifier, info = GPT2ForSequenceClassification.from_pretrained(d, output_loading_info=True)
    assert info["missing_keys"] == {"score.weight"} and info["unexpected_keys"] == set()
    assert torch.equal(classifier.transformer.wte.weight, model.transformer.wte.weight)

    try:
        GPT2LMHeadModel.from_pretrained(d, vocab_size=9)
        raise AssertionError
    except RuntimeError as e:
        assert "ignore_mismatched_sizes" in str(e)

    resized, info = GPT2LMHeadModel.from_pretrained(
        d, vocab_size=9, ignore_mismatched_sizes=True, output_loading_info=True
    )
    assert info["mismatched_keys"] == {("transformer.wte.weight", torch.Size([7, 16]), torch.Size([9, 16]))}
    assert resized.transformer.wte.weight.shape == (9, 16)
    assert resized.lm_head.weight is resized.transformer.wte.weight
