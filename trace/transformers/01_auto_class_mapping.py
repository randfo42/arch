import json
import os
import tempfile

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel, PreTrainedConfig, T5Config
from transformers.models.auto.auto_factory import _get_model_class, _LazyAutoMapping, getattribute_from_module
from transformers.models.auto.configuration_auto import (
    CONFIG_MAPPING,
    CONFIG_MAPPING_NAMES,
    _LazyConfigMapping,
    model_type_to_module_name,
)
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING, MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
from transformers.utils.import_utils import _LazyModule

tmp = tempfile.TemporaryDirectory()
d = tmp.name
cfg = GPT2Config(vocab_size=7, n_positions=32, n_embd=16, n_layer=2, n_head=2, bos_token_id=1, eos_token_id=1)
GPT2LMHeadModel(cfg).save_pretrained(d)

# 따라가기: AutoConfig.from_pretrained
config = AutoConfig.from_pretrained(d)
# 따라가기: _BaseAutoModelClass.from_pretrained
model = AutoModelForCausalLM.from_pretrained(d)

# 따라가기: transformers.utils.import_utils._LazyModule
assert type(transformers) is _LazyModule

# 따라가기: PreTrainedConfig.get_config_dict
config_dict, unused_kwargs = PreTrainedConfig.get_config_dict(d, _from_auto=True, name_or_path=d)
model_type = config_dict["model_type"]
assert model_type == "gpt2"
assert isinstance(CONFIG_MAPPING, _LazyConfigMapping)
# 따라가기: _LazyConfigMapping._mapping
assert CONFIG_MAPPING._mapping is CONFIG_MAPPING_NAMES and CONFIG_MAPPING_NAMES[model_type] == "GPT2Config"
# 따라가기: _LazyConfigMapping.__contains__
assert CONFIG_MAPPING.__contains__(model_type)
# 따라가기: _LazyConfigMapping.__getitem__
config_class = CONFIG_MAPPING.__getitem__(model_type)
# 따라가기: model_type_to_module_name
module_name = model_type_to_module_name(model_type)
# 따라가기: _LazyConfigMapping._modules
gpt2_package = CONFIG_MAPPING._modules[module_name]
assert config_class is GPT2Config and type(gpt2_package) is _LazyModule
# 따라가기: PreTrainedConfig.from_dict
config_direct = config_class.from_dict(config_dict, **unused_kwargs)
assert type(config_direct) is type(config) and config_direct.to_dict() == config.to_dict()

# 따라가기: AutoModelForCausalLM._model_mapping
mapping = AutoModelForCausalLM._model_mapping
assert mapping is MODEL_FOR_CAUSAL_LM_MAPPING and isinstance(mapping, _LazyAutoMapping)
# 따라가기: _LazyAutoMapping._model_mapping
assert mapping._model_mapping is MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
# 따라가기: _LazyAutoMapping._reverse_config_mapping
assert mapping._reverse_config_mapping["GPT2Config"] == "gpt2"
assert MODEL_FOR_CAUSAL_LM_MAPPING_NAMES["gpt2"] == "GPT2LMHeadModel"
# 따라가기: _LazyAutoMapping.__contains__
assert mapping.__contains__(type(config))
# 따라가기: _get_model_class
model_class = _get_model_class(config, mapping)
# 따라가기: _LazyAutoMapping.__getitem__
assert mapping.__getitem__(type(config)) is model_class
# 따라가기: _LazyAutoMapping._load_attr_from_module
assert mapping._load_attr_from_module("gpt2", "GPT2LMHeadModel") is model_class
# 따라가기: _LazyAutoMapping._modules
assert mapping._modules[module_name] is gpt2_package
# 따라가기: getattribute_from_module
assert getattribute_from_module(gpt2_package, "GPT2LMHeadModel") is model_class
# 따라가기: _LazyModule.__getattr__
assert _LazyModule.__getattr__(gpt2_package, "GPT2LMHeadModel") is model_class
assert "GPT2LMHeadModel" in vars(gpt2_package)
assert model_class is GPT2LMHeadModel
# 따라가기: PreTrainedModel.from_pretrained
model_direct = model_class.from_pretrained(d, config=config)

assert type(model_direct) is type(model)
sd, sd_direct = model.state_dict(), model_direct.state_dict()
assert sd.keys() == sd_direct.keys()
assert all(torch.equal(sd[k], sd_direct[k]) for k in sd)

raised = None
try:
    AutoModelForCausalLM()
except OSError as e:
    raised = e
assert isinstance(raised, OSError) and "from_pretrained" in str(raised)

d_t5 = os.path.join(d, "t5")
T5Config(vocab_size=7, d_model=8, d_kv=4, d_ff=8, num_layers=1, num_heads=2).save_pretrained(d_t5)
t5_config = AutoConfig.from_pretrained(d_t5)
assert type(t5_config) not in mapping
raised = None
try:
    AutoModelForCausalLM.from_pretrained(d_t5)
except ValueError as e:
    raised = e
assert isinstance(raised, ValueError) and "Unrecognized configuration class" in str(raised)

d_bad = os.path.join(d, "bad")
os.makedirs(d_bad)
with open(os.path.join(d_bad, "config.json"), "w") as f:
    json.dump({"model_type": "not_a_real_model"}, f)
raised = None
try:
    AutoConfig.from_pretrained(d_bad)
except ValueError as e:
    raised = e
assert isinstance(raised, ValueError) and "does not recognize this architecture" in str(raised)

tmp.cleanup()
