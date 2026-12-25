import inspect
import json
import os
import tempfile

import tokenizers
import torch
from tokenizers import models, pre_tokenizers

from transformers import AutoConfig, PreTrainedTokenizerBase, AutoTokenizer, PreTrainedConfig, PreTrainedTokenizerFast
from transformers.models.auto.tokenization_auto import TOKENIZER_MAPPING, get_tokenizer_config, tokenizer_class_from_name
from transformers.tokenization_utils_base import BatchEncoding, PaddingStrategy, TruncationStrategy
from transformers.tokenization_utils_tokenizers import TokenizersBackend

vocab = {"<unk>": 0, "<eos>": 1, "hello": 2, "world": 3, "the": 4, "cat": 5, "sat": 6}
rust_tk = tokenizers.Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
rust_tk.pre_tokenizer = pre_tokenizers.Whitespace()
d = tempfile.mkdtemp()
PreTrainedTokenizerFast(tokenizer_object=rust_tk, unk_token="<unk>", eos_token="<eos>", pad_token="<eos>").save_pretrained(d)
texts = ["hello world", "the cat sat"]

# 따라가기: AutoTokenizer.from_pretrained
tok = AutoTokenizer.from_pretrained(d)
enc = tok(texts, padding=True, return_tensors="pt")
text = tok.decode(enc["input_ids"][0])

assert sorted(os.listdir(d)) == ["tokenizer.json", "tokenizer_config.json"]
try:
    AutoConfig.from_pretrained(d)
except ValueError as e:
    assert "model_type" in str(e)
else:
    raise AssertionError
# 따라가기: PreTrainedConfig.from_pretrained
config = PreTrainedConfig.from_pretrained(d)
assert config.model_type == ""
# 따라가기: get_tokenizer_config
tokenizer_config = get_tokenizer_config(d)
assert tokenizer_config["tokenizer_class"] == "TokenizersBackend"
# 따라가기: TOKENIZER_MAPPING
assert type(config) not in TOKENIZER_MAPPING
# 따라가기: tokenizer_class_from_name
tokenizer_class = tokenizer_class_from_name(tokenizer_config["tokenizer_class"])
assert tokenizer_class is TokenizersBackend and type(tok) is TokenizersBackend
# 따라가기: TokenizersBackend.convert_to_native_format
init_kwargs = TokenizersBackend.convert_to_native_format(tokenizer_file=os.path.join(d, "tokenizer.json"))
assert init_kwargs == {"tokenizer_file": os.path.join(d, "tokenizer.json")}
# 따라가기: tokenizers.Tokenizer.from_file
backend = tokenizers.Tokenizer.from_file(init_kwargs["tokenizer_file"])
# 따라가기: TokenizersBackend._tokenizer
assert type(tok._tokenizer) is tokenizers.Tokenizer and tok.backend_tokenizer is tok._tokenizer
assert json.loads(backend.to_str())["model"]["vocab"] == vocab
try:
    inspect.getsourcefile(tokenizers.Tokenizer.encode_batch)
except TypeError as e:
    assert "method_descriptor" in str(e)
else:
    raise AssertionError

# 따라가기: PreTrainedTokenizerBase.__call__
enc_call = PreTrainedTokenizerBase.__call__(tok, texts, padding=True, return_tensors="pt")
assert torch.equal(enc_call["input_ids"], enc["input_ids"])
# 따라가기: PreTrainedTokenizerBase._get_padding_truncation_strategies
padding_strategy, truncation_strategy, max_length, _ = tok._get_padding_truncation_strategies(padding=True)
assert padding_strategy is PaddingStrategy.LONGEST and truncation_strategy is TruncationStrategy.DO_NOT_TRUNCATE
# 따라가기: TokenizersBackend._encode_plus
assert type(tok)._encode_plus is TokenizersBackend._encode_plus and not hasattr(tok, "_batch_encode_plus")
# 따라가기: TokenizersBackend.set_truncation_and_padding
tok.set_truncation_and_padding(padding_strategy, truncation_strategy, max_length, 0, None, None)
assert tok._tokenizer.padding["pad_id"] == tok.pad_token_id == 1 and tok._tokenizer.truncation is None
# 따라가기: tokenizers.Tokenizer.encode_batch
encodings = tok._tokenizer.encode_batch(texts, add_special_tokens=True, is_pretokenized=False)
assert all(type(e) is tokenizers.Encoding for e in encodings)
# 따라가기: TokenizersBackend._convert_encoding
converted = [tok._convert_encoding(e) for e in encodings]
data = {k: [row for item, _ in converted for row in item[k]] for k in converted[0][0]}
assert data == {"input_ids": [[2, 3, 1], [4, 5, 6]], "attention_mask": [[1, 1, 0], [1, 1, 1]]}
manual = BatchEncoding.__new__(BatchEncoding)
# 따라가기: BatchEncoding.__init__
BatchEncoding.__init__(manual, data, [e for _, item in converted for e in item])
assert isinstance(manual["input_ids"], list)
# 따라가기: BatchEncoding.convert_to_tensors
manual.convert_to_tensors(tensor_type="pt")
assert torch.equal(manual["input_ids"], enc["input_ids"])
assert torch.equal(manual["attention_mask"], enc["attention_mask"])
assert enc["input_ids"][0, 2].item() == tok.pad_token_id and enc["attention_mask"][0, 2].item() == 0

# 따라가기: BatchEncoding.encodings
assert [e.ids for e in enc.encodings] == [e.ids for e in encodings]
# 따라가기: BatchEncoding.word_ids
assert enc.word_ids(0) == [0, 1, None] and enc.tokens(1) == ["the", "cat", "sat"]

# 따라가기: PreTrainedTokenizerBase.decode
assert tok.decode(enc["input_ids"][0], skip_special_tokens=True) == "hello world"
# 따라가기: TokenizersBackend._decode
decoded = tok._decode(enc["input_ids"][0].tolist())
# 따라가기: tokenizers.Tokenizer.decode
raw = tok._tokenizer.decode([2, 3, 1], skip_special_tokens=False)
assert text == decoded == raw == "hello world <eos>"

nopad_dir = tempfile.mkdtemp()
PreTrainedTokenizerFast(tokenizer_object=rust_tk, unk_token="<unk>").save_pretrained(nopad_dir)
nopad = AutoTokenizer.from_pretrained(nopad_dir)
assert nopad.pad_token is None
try:
    nopad(texts, padding=True)
    raise AssertionError
except ValueError as e:
    assert "padding token" in str(e)
