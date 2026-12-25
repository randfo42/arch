import tempfile
from collections import UserDict

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    GPT2Config,
    GPT2ForSequenceClassification,
    PreTrainedTokenizerFast,
    pipeline,
)
from transformers.pipelines import PIPELINE_REGISTRY, SUPPORTED_TASKS, _resolve_impl, check_task
from transformers.models.auto.modeling_auto import MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES
from transformers.pipelines.base import Pipeline, load_model
from transformers.pipelines.pt_utils import PipelineDataset, PipelineIterator
from transformers.pipelines.text_classification import TextClassificationPipeline

vocab = {"<unk>": 0, "<eos>": 1, "hello": 2, "world": 3, "the": 4, "cat": 5, "sat": 6}
tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
tk.pre_tokenizer = pre_tokenizers.Whitespace()
tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", eos_token="<eos>", pad_token="<eos>")
cfg = GPT2Config(vocab_size=7, n_positions=32, n_embd=16, n_layer=2, n_head=2, bos_token_id=1, eos_token_id=1, pad_token_id=1)

with tempfile.TemporaryDirectory() as d:
    GPT2ForSequenceClassification(cfg).save_pretrained(d)
    tok.save_pretrained(d)

    pipe = pipeline("text-classification", model=d)
    out = pipe("hello world")

    # 따라가기: AutoConfig.from_pretrained
    config = AutoConfig.from_pretrained(d)
    # 따라가기: transformers.pipelines.check_task
    # 따라가기: PipelineRegistry.check_task
    task, targeted_task, task_options = check_task("text-classification")
    # 따라가기: SUPPORTED_TASKS
    assert targeted_task is SUPPORTED_TASKS["text-classification"] and task_options is None
    # 따라가기: _resolve_impl
    pipeline_class = _resolve_impl(targeted_task["impl"])
    assert pipeline_class is TextClassificationPipeline is type(pipe)
    assert targeted_task["pt"] == (AutoModelForSequenceClassification,)
    assert config.architectures == ["GPT2ForSequenceClassification"]
    # 따라가기: load_model
    model = load_model(d, config=config, model_classes=targeted_task["pt"], task=task, dtype="auto")
    assert type(model) is type(pipe.model) is GPT2ForSequenceClassification
    # 따라가기: AutoTokenizer.from_pretrained
    tokenizer = AutoTokenizer.from_pretrained(d)
    assert type(tokenizer) is type(pipe.tokenizer)
    # 따라가기: Pipeline.device
    assert pipe.model.device.type == pipe.device.type
    # 따라가기: Pipeline.check_model_type
    pipe.check_model_type(MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES)

    # 따라가기: TextClassificationPipeline.__call__
    # 따라가기: Pipeline.__call__
    assert [Pipeline.__call__(pipe, "hello world")] == out
    # 따라가기: TextClassificationPipeline._sanitize_parameters
    preprocess_params, forward_params, postprocess_params = pipe._sanitize_parameters()
    assert (preprocess_params, forward_params, postprocess_params) == ({}, {}, {})
    out_top2 = pipe("hello world", top_k=2, truncation=True)
    assert len(out_top2) == 2
    split = pipe._sanitize_parameters(top_k=2, truncation=True)
    assert split == ({"truncation": True}, {}, {"top_k": 2, "_legacy": False})

    # 따라가기: Pipeline.run_single
    assert [pipe.run_single("hello world", preprocess_params, forward_params, postprocess_params)] == out
    # 따라가기: TextClassificationPipeline.preprocess
    model_inputs = pipe.preprocess("hello world", **preprocess_params)
    assert model_inputs["input_ids"].tolist() == [[2, 3]]
    # 따라가기: Pipeline.forward
    model_outputs = pipe.forward(model_inputs, **forward_params)
    assert model_outputs["logits"].device.type == "cpu"

    # 따라가기: Pipeline.device_placement
    with pipe.device_placement():
        # 따라가기: Pipeline.get_inference_context
        inference_context = pipe.get_inference_context()
        assert inference_context is torch.no_grad
        with inference_context():
            # 따라가기: Pipeline._ensure_tensor_on_device
            on_device = pipe._ensure_tensor_on_device(model_inputs, device=pipe.device)
            assert isinstance(on_device, UserDict) and on_device["input_ids"].device.type == pipe.device.type
            # 따라가기: TextClassificationPipeline._forward
            raw = pipe._forward(on_device)
            assert on_device["use_cache"] is False and not torch.is_grad_enabled()
            back = pipe._ensure_tensor_on_device(raw, device=torch.device("cpu"))
    assert torch.equal(back["logits"], model_outputs["logits"])

    # 따라가기: TextClassificationPipeline.postprocess
    result = pipe.postprocess(model_outputs, **postprocess_params)
    assert [result] == out

    outs = pipe(["hello world", "the cat"])
    # 따라가기: Pipeline.get_iterator
    final_iterator = pipe.get_iterator(["hello world", "the cat"], 0, 1, preprocess_params, forward_params, postprocess_params)
    # 따라가기: PipelineIterator.infer
    assert isinstance(final_iterator, PipelineIterator) and final_iterator.infer == pipe.postprocess
    model_iterator = final_iterator.loader
    assert isinstance(model_iterator, PipelineIterator) and model_iterator.infer == pipe.forward
    assert isinstance(model_iterator.loader, DataLoader) and isinstance(model_iterator.loader.dataset, PipelineDataset)
    # 따라가기: PipelineDataset.process
    assert model_iterator.loader.dataset.process == pipe.preprocess
    iterator = iter(final_iterator)
    # 따라가기: PipelineIterator.__next__
    assert [iterator.__next__(), iterator.__next__()] == outs and outs[0] == result

    try:
        pipeline("no-such-task", model=d)
    except KeyError as e:
        err = e
    assert "Unknown task no-such-task" in str(err)
    assert PIPELINE_REGISTRY.check_task("sentiment-analysis")[0] == "text-classification"
