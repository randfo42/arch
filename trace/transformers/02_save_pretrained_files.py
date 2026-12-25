import json
import os
import tempfile

import torch
from huggingface_hub import split_torch_state_dict_into_shards
from safetensors import safe_open
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedConfig
from transformers import modeling_utils
from transformers.core_model_loading import revert_weight_conversion
from transformers.modeling_utils import remove_tied_weights_from_state_dict

torch.manual_seed(0)
cfg = GPT2Config(vocab_size=7, n_positions=32, n_embd=16, n_layer=2, n_head=2, bos_token_id=1, eos_token_id=1)
model = GPT2LMHeadModel(cfg)

with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as mine:
    # 따라가기: PreTrainedModel.save_pretrained
    model.save_pretrained(d)
    # 따라가기: PreTrainedConfig.from_pretrained
    loaded = GPT2Config.from_pretrained(d)

    # 따라가기: DistributedMixin.should_save_on_this_rank
    assert model.should_save_on_this_rank(True)
    # 따라가기: PreTrainedConfig.architectures
    assert model.config.architectures == ["GPT2LMHeadModel"] and model.config.dtype == "float32"

    # 따라가기: PreTrainedConfig.save_pretrained
    model.config.save_pretrained(mine)
    # 따라가기: PreTrainedConfig._get_generation_parameters
    assert model.config._get_generation_parameters() == {}
    # 따라가기: PreTrainedConfig.to_json_file
    model.config.to_json_file(os.path.join(mine, "diff.json"), use_diff=True)
    # 따라가기: PreTrainedConfig.to_json_string
    config_text = model.config.to_json_string(use_diff=True)
    # 따라가기: PreTrainedConfig.to_diff_dict
    diff = model.config.to_diff_dict()
    saved_config = json.load(open(os.path.join(d, "config.json")))
    assert saved_config == diff == json.loads(config_text) == json.load(open(os.path.join(mine, "diff.json")))
    assert open(os.path.join(d, "config.json")).read() == open(os.path.join(mine, "config.json")).read()
    assert saved_config["model_type"] == "gpt2" and saved_config["architectures"] == ["GPT2LMHeadModel"]
    assert "transformers_version" in saved_config and saved_config["vocab_size"] == 7
    # 따라가기: PreTrainedConfig.to_dict
    base_defaults = PreTrainedConfig().to_dict()
    dropped = {"return_dict", "output_hidden_states", "id2label", "label2id", "problem_type", "_name_or_path"}
    assert dropped <= set(base_defaults) and not dropped & set(saved_config)
    assert set(model.config.to_dict()) - set(saved_config) >= dropped

    # 따라가기: PreTrainedModel.can_generate
    assert model.can_generate()
    # 따라가기: GenerationConfig.save_pretrained
    model.generation_config.save_pretrained(mine)
    # 따라가기: GenerationConfig.to_diff_dict
    gen_diff = model.generation_config.to_diff_dict()
    saved_gen = json.load(open(os.path.join(d, "generation_config.json")))
    assert saved_gen == json.load(open(os.path.join(mine, "generation_config.json")))
    assert saved_gen["eos_token_id"] == 1 and saved_gen["_from_model_config"] is True
    assert {k: v for k, v in gen_diff.items() if k != "transformers_version"} == {
        k: v for k, v in saved_gen.items() if k != "transformers_version"
    }

    # 따라가기: nn.Module.state_dict
    state_dict = model.state_dict()
    assert state_dict["lm_head.weight"].data_ptr() == state_dict["transformer.wte.weight"].data_ptr()
    # 따라가기: GPT2LMHeadModel._tied_weights_keys
    assert model._tied_weights_keys == {"lm_head.weight": "transformer.wte.weight"}
    # 따라가기: remove_tied_weights_from_state_dict
    state_dict = remove_tied_weights_from_state_dict(state_dict, model)
    assert "lm_head.weight" not in state_dict and "transformer.wte.weight" in state_dict
    # 따라가기: revert_weight_conversion
    state_dict = revert_weight_conversion(model, state_dict)

    # 따라가기: modeling_utils._add_variant
    # 따라가기: modeling_utils.SAFE_WEIGHTS_NAME
    weights_name = modeling_utils._add_variant(modeling_utils.SAFE_WEIGHTS_NAME, None)
    # 따라가기: split_torch_state_dict_into_shards
    split = split_torch_state_dict_into_shards(
        state_dict, filename_pattern="model{suffix}.safetensors", max_shard_size="50GB"
    )
    # 따라가기: StateDictSplit.filename_to_tensors
    assert not split.is_sharded and list(split.filename_to_tensors) == [weights_name]
    shard = {name: state_dict[name].contiguous() for name in split.filename_to_tensors[weights_name]}
    # 따라가기: modeling_utils.safe_save_file
    modeling_utils.safe_save_file(shard, os.path.join(mine, weights_name), metadata={"format": "pt"})

    with safe_open(os.path.join(d, weights_name), framework="pt") as f, safe_open(
        os.path.join(mine, weights_name), framework="pt"
    ) as g:
        assert f.metadata() == g.metadata() == {"format": "pt"}
        assert set(f.keys()) == set(g.keys()) == set(model.state_dict()) - {"lm_head.weight"}
        assert all(torch.equal(f.get_tensor(k), model.state_dict()[k]) for k in f.keys())

    # 따라가기: PreTrainedConfig.get_config_dict
    config_dict, unused = GPT2Config.get_config_dict(d)
    # 따라가기: PreTrainedConfig._get_config_dict
    raw_dict, _ = GPT2Config._get_config_dict(d)
    # 따라가기: PreTrainedConfig._dict_from_json_file
    assert config_dict == raw_dict == GPT2Config._dict_from_json_file(os.path.join(d, "config.json")) == saved_config
    # 따라가기: PreTrainedConfig.from_dict
    rebuilt = GPT2Config.from_dict(config_dict, **unused)
    assert rebuilt.to_dict() == loaded.to_dict() == model.config.to_dict()
    assert loaded.tie_word_embeddings and loaded.n_embd == 16 and loaded.return_dict is True
