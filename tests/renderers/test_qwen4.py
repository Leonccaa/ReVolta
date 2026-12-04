# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pybase64
import pytest
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer, PreTrainedTokenizerBase

from tests.entrypoints.openai.chat_completion.test_output_correctness import (
    _generate,
    _output,
)
from tests.entrypoints.openai.chat_completion.test_serving_chat import (
    MockModelConfig as ServingMockModelConfig,
)
from vllm.config import ModelConfig
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
)
from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
from vllm.entrypoints.openai.models.serving import BaseModelPath, OpenAIServingModels
from vllm.entrypoints.serve.render.serving import OpenAIServingRender
from vllm.exceptions import VLLMValidationError
from vllm.reasoning import ReasoningParserManager
from vllm.renderers import ChatParams
from vllm.renderers.hf import HfRenderer
from vllm.renderers.qwen4 import Qwen4Renderer, _reorder_tool_results
from vllm.renderers.registry import renderer_from_config
from vllm.tokenizers import get_tokenizer
from vllm.tokenizers.hf import ThreadSafeHFTokenizerMixin
from vllm.tool_parsers import ToolParserManager
from vllm.v1.engine.async_llm import AsyncLLM


class StubTokenizer:
    is_fast = False

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.conversations: list[list[dict[str, Any]]] = []

    def apply_chat_template(
        self,
        conversation,
        tools=None,
        add_generation_prompt=True,
        tokenize=False,
        return_dict=False,
        enable_thinking=None,
        reasoning_effort=None,
        preserve_thinking=True,
        **kwargs,
    ) -> list[int]:
        self.conversations.append(conversation)
        call = dict(
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
            return_dict=return_dict,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking,
        )
        self.calls.append(
            {key: value for key, value in call.items() if value is not None} | kwargs
        )
        return [7, 8, 9]


class PooledStubTokenizer(StubTokenizer, ThreadSafeHFTokenizerMixin):
    def apply_chat_template(self, *args, **kwargs) -> list[int]:
        return super().apply_chat_template(*args, **kwargs)


@dataclass(slots=True)
class MockHFConfig:
    model_type: str = "qwen4_exp"


@dataclass(slots=True)
class MockModelConfig:
    runner_type: str = "generate"
    is_multimodal_model: bool = False
    supports_multimodal_inputs: bool = False
    multimodal_config: Any = None
    hf_config: MockHFConfig = field(default_factory=MockHFConfig)
    allowed_local_media_path: str = ""
    allowed_media_domains: Any = None
    enable_prompt_embeds: bool = False
    trust_remote_code: bool = False
    renderer_num_workers: int = 1


@dataclass(slots=True)
class MockParallelConfig:
    _api_process_rank: int = 0


@dataclass(slots=True)
class MockVllmConfig:
    model_config: MockModelConfig
    parallel_config: MockParallelConfig
    is_cpu_encoder_only: bool = False
    observability_config: None = None
    cache_config: SimpleNamespace = field(
        default_factory=lambda: SimpleNamespace(enable_prefix_caching=True)
    )


def _make_renderer(tokenizer: StubTokenizer) -> Qwen4Renderer:
    config = MockVllmConfig(MockModelConfig(), MockParallelConfig())
    return Qwen4Renderer(config, tokenizer)


def test_apply_chat_template_uses_native_token_ids():
    tokenizer = StubTokenizer()
    renderer = _make_renderer(tokenizer)
    tools = [{"type": "function", "function": {"name": "search"}}]
    params = ChatParams(
        chat_template_kwargs={
            "tools": tools,
            "tokenize": False,
            "continue_final_message": False,
        }
    )

    token_ids = renderer._apply_chat_template(
        [{"role": "user", "content": "hi"}], params
    )

    assert token_ids == [7, 8, 9]
    kwargs = tokenizer.calls[-1]
    assert kwargs["tokenize"] is True
    assert kwargs["return_dict"] is False
    assert kwargs["tools"] == tools
    assert "chat_template" not in kwargs
    assert "continue_final_message" not in kwargs


def test_apply_chat_template_maps_standard_reasoning_none():
    tokenizer = StubTokenizer()
    renderer = _make_renderer(tokenizer)
    params = ChatParams(
        chat_template_kwargs={
            "reasoning_effort": "none",
            "enable_thinking": False,
            "documents": [],
        }
    )

    renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    kwargs = tokenizer.calls[-1]
    assert kwargs["reasoning_effort"] == "off"
    assert kwargs["enable_thinking"] is False
    assert "documents" not in kwargs


@pytest.mark.parametrize(
    ("requested", "encoded"),
    [
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "high"),
        ("high", "high"),
        ("xhigh", "xhigh"),
        ("max", "xhigh"),
    ],
)
def test_apply_chat_template_maps_openai_reasoning_efforts(requested, encoded):
    """Every effort name the request schema accepts reaches the encoder as one
    of the names it supports."""
    tokenizer = StubTokenizer()
    renderer = _make_renderer(tokenizer)
    params = ChatParams(
        chat_template_kwargs={"reasoning_effort": requested, "enable_thinking": True}
    )

    renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    assert tokenizer.calls[-1]["reasoning_effort"] == encoded


def test_apply_chat_template_accepts_thinking_alias_and_filters_unknown_kwargs():
    tokenizer = StubTokenizer()
    renderer = _make_renderer(tokenizer)
    params = ChatParams(
        chat_template_kwargs={"thinking": False, "unsupported": "ignored"}
    )

    renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    kwargs = tokenizer.calls[-1]
    assert kwargs["enable_thinking"] is False
    assert "thinking" not in kwargs
    assert "unsupported" not in kwargs


def test_apply_chat_template_uses_native_signature_through_pool_wrapper():
    tokenizer = PooledStubTokenizer()
    renderer = _make_renderer(tokenizer)
    params = ChatParams(
        chat_template_kwargs={
            "reasoning_effort": "low",
            "enable_thinking": True,
            "add_generation_prompt": False,
        }
    )

    renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    kwargs = tokenizer.calls[-1]
    assert kwargs["reasoning_effort"] == "low"
    assert kwargs["enable_thinking"] is True
    assert kwargs["add_generation_prompt"] is False


@pytest.mark.parametrize("key", ["chat_template", "continue_final_message"])
def test_apply_chat_template_rejects_unsupported_options(key):
    renderer = _make_renderer(StubTokenizer())
    values = {
        "chat_template": "{{ messages }}",
        "continue_final_message": True,
    }
    params = ChatParams(chat_template_kwargs={key: values[key]})
    with pytest.raises(VLLMValidationError, match="Qwen4"):
        renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)


def test_tool_result_reordering_happens_before_media_collection():
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "a", "function": {"name": "first", "arguments": "{}"}},
                {"id": "b", "function": {"name": "second", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "b", "content": "image-b"},
        {"role": "tool", "tool_call_id": "a", "content": "image-a"},
    ]

    normalized = _reorder_tool_results(messages)

    assert [message["content"] for message in normalized[1:]] == [
        "image-a",
        "image-b",
    ]


def test_sync_and_async_render_return_native_token_ids():
    messages = [{"role": "user", "content": "hi"}]
    for render in ("sync", "async"):
        tokenizer = StubTokenizer()
        renderer = _make_renderer(tokenizer)
        if render == "sync":
            _, prompt = renderer.render_messages(messages, ChatParams())
        else:
            _, prompt = asyncio.run(
                renderer.render_messages_async(messages, ChatParams())
            )
        assert prompt == {"prompt_token_ids": [7, 8, 9]}
        assert tokenizer.conversations == [
            [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
        ]


def test_render_keeps_native_tool_parts():
    # The native encoder tokenizes each tool-result part separately, so
    # Jinja-oriented joining must not run.
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-a",
                    "type": "function",
                    "function": {"name": "f", "arguments": '{"x": 1}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call-a",
            "content": [
                {"type": "text", "text": "foo"},
                {"type": "text", "text": "bar"},
            ],
        },
    ]
    for render in ("sync", "async"):
        tokenizer = StubTokenizer()
        renderer = _make_renderer(tokenizer)
        if render == "sync":
            renderer.render_messages(messages, ChatParams())
        else:
            asyncio.run(renderer.render_messages_async(messages, ChatParams()))
        _, _, tool = tokenizer.conversations[-1]
        assert tool["content"] == [
            {"type": "text", "text": "foo"},
            {"type": "text", "text": "bar"},
        ]


def test_generic_tokenizer_requires_native_encoding():
    class GenericTokenizer(PreTrainedTokenizerBase):
        is_fast = False

    renderer = _make_renderer(GenericTokenizer())
    with pytest.raises(VLLMValidationError, match="requires native chat encoding"):
        renderer.render_messages([{"role": "user", "content": "hi"}], ChatParams())


@pytest.fixture(scope="module")
def checkpoint_dir():
    if path := os.environ.get("QWEN4_CHECKPOINT_DIR"):
        return Path(path)
    pytest.skip("Set QWEN4_CHECKPOINT_DIR to a local Qwen4 checkpoint")


@pytest.fixture(scope="module")
def native_tokenizer(checkpoint_dir):
    return AutoTokenizer.from_pretrained(checkpoint_dir, trust_remote_code=True)


@pytest.fixture(scope="module")
def native_renderer(checkpoint_dir):
    tokenizer = get_tokenizer(
        checkpoint_dir, tokenizer_mode="qwen4", trust_remote_code=True
    )
    assert not tokenizer.is_fast
    renderer = _make_renderer(tokenizer)
    assert not isinstance(renderer.get_tokenizer(), ThreadSafeHFTokenizerMixin)
    yield renderer
    renderer.shutdown()


def test_native_readme_token_ids(native_renderer):
    messages = [
        {
            "role": "user",
            "content": (
                "Write a Python function to merge two sorted linked lists. <think>"
            ),
        }
    ]
    _, prompt = native_renderer.render_messages(
        messages,
        ChatParams(chat_template_kwargs={"reasoning_effort": "high", "tools": []}),
    )
    # Original token sequence in the checkpoint's README-tokenizer.md.
    assert prompt["prompt_token_ids"] == [
        248045,
        8678,
        198,
        24342,
        286,
        4879,
        369,
        716,
        310,
        1496,
        13,
        248046,
        198,
        248045,
        846,
        198,
        7734,
        264,
        12654,
        709,
        310,
        10562,
        1330,
        10300,
        10278,
        11140,
        13,
        361,
        26003,
        29,
        248046,
        198,
        248045,
        74455,
        198,
        248068,
    ]


def test_native_tool_history_and_thinking_off(native_renderer, native_tokenizer):
    tools = [
        {
            "type": "function",
            "function": {"name": name, "parameters": {"type": "object"}},
        }
        for name in ("first", "second")
    ]
    messages = [
        {"role": "user", "content": "Run both tools."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": name,
                    "type": "function",
                    "function": {"name": name, "arguments": "{}"},
                }
                for name in ("first", "second")
            ],
        },
        {"role": "tool", "tool_call_id": "second", "content": "done"},
        {
            "role": "tool",
            "tool_call_id": "first",
            "content": [
                {"type": "text", "text": "foo"},
                {"type": "text", "text": "bar"},
            ],
        },
        {"role": "user", "content": "Summarize the results."},
    ]
    expected = native_tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=True, reasoning_effort="off"
    )
    conversation, prompt = asyncio.run(
        native_renderer.render_messages_async(
            messages,
            ChatParams(
                chat_template_kwargs={
                    "tools": tools,
                    "thinking": False,
                    "enable_thinking": True,
                    "reasoning_effort": "none",
                }
            ),
        )
    )
    assert [m["tool_call_id"] for m in conversation if m["role"] == "tool"] == [
        "first",
        "second",
    ]
    assert prompt["prompt_token_ids"] == expected
    vocab = native_tokenizer.get_vocab()
    assert expected[-2:] == [vocab["<think>"], vocab["</think>"]]


def test_native_image_prompt_matches_checkpoint_processor(checkpoint_dir, tmp_path):
    # The model alias is provided separately. Use the same Qwen4Exp processor
    # with the checkpoint's vision and tokenizer configuration.
    model_config = ModelConfig(
        model=str(checkpoint_dir),
        tokenizer_mode="qwen4",
        trust_remote_code=True,
        hf_overrides={
            "model_type": "qwen4_exp",
            "architectures": ["Qwen4ExpForConditionalGeneration"],
        },
        max_model_len=2048,
        mm_processor_cache_gb=0,
    )
    image_path = tmp_path / "sample.png"
    Image.new("RGB", (256, 256), color=(30, 140, 220)).save(image_path)
    data_url = (
        "data:image/png;base64," + pybase64.b64encode(image_path.read_bytes()).decode()
    )
    text = {"type": "text", "text": "Describe this image."}
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                text,
            ],
        }
    ]
    renderer = renderer_from_config(MockVllmConfig(model_config, MockParallelConfig()))
    try:
        _, (engine_input,) = renderer.render_chat([messages], ChatParams())
        assert engine_input["type"] == "multimodal"
        token_ids = engine_input["prompt_token_ids"]
        image = engine_input["mm_placeholders"]["image"][0]
    finally:
        renderer.shutdown()

    processor = AutoProcessor.from_pretrained(checkpoint_dir, trust_remote_code=True)
    expected = processor.apply_chat_template(
        [
            {
                "role": "user",
                "content": [{"type": "image", "image": str(image_path)}, text],
            }
        ],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
    )
    assert token_ids == expected["input_ids"][0]
    assert image.length == 64
    assert (
        token_ids[image.offset : image.offset + image.length]
        == [model_config.hf_config.image_token_id] * image.length
    )
    assert token_ids[image.offset - 1] == model_config.hf_config.vision_start_token_id
    assert (
        token_ids[image.offset + image.length]
        == model_config.hf_config.vision_end_token_id
    )


def test_compat_jinja_renders_and_qwen3_parses_tools(checkpoint_dir):
    tokenizer = get_tokenizer(checkpoint_dir / "tokenizer-compat", tokenizer_mode="hf")
    renderer = HfRenderer(
        MockVllmConfig(MockModelConfig(), MockParallelConfig()), tokenizer
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {
                    "type": "object",
                    "properties": {"id": {"type": "integer"}},
                },
            },
        }
    ]
    messages = [{"role": "user", "content": "Look up record 7."}]
    try:
        _, prompt = renderer.render_messages(
            messages, ChatParams(chat_template_kwargs={"tools": tools})
        )
    finally:
        renderer.shutdown()
    expected = tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=True, return_dict=False
    )
    assert prompt["prompt_token_ids"] == expected
    assert "lookup" in tokenizer.decode(expected, skip_special_tokens=False)

    request = ChatCompletionRequest(messages=messages, tools=tools)
    reasoning_cls = ReasoningParserManager.get_reasoning_parser("qwen3")
    tool_cls = ToolParserManager.get_tool_parser("qwen3_coder")
    call = (
        "<tool_call>\n<function=lookup>\n<parameter=id>\n7\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    reasoning_parser = reasoning_cls(tokenizer)
    tool_parser = tool_cls(tokenizer, request.tools)
    request = tool_parser.adjust_request(reasoning_parser.adjust_request(request))
    token_ids = tokenizer.encode("Find the record.</think>" + call)
    output = tokenizer.decode(
        token_ids, skip_special_tokens=request.skip_special_tokens
    )
    reasoning, content = reasoning_parser.extract_reasoning_with_token_ids(
        output, token_ids, request
    )
    assert reasoning == "Find the record."
    assert content == call
    parsed = tool_parser.extract_tool_calls(content, request)
    assert parsed.tools_called
    assert parsed.tool_calls[0].function.name == "lookup"
    assert json.loads(parsed.tool_calls[0].function.arguments) == {"id": 7}


@pytest.mark.asyncio
async def test_native_renderer_in_chat_completions(checkpoint_dir, native_tokenizer):
    model_config = ServingMockModelConfig()
    model_config.tokenizer = str(checkpoint_dir)
    model_config.tokenizer_mode = "qwen4"
    model_config.trust_remote_code = True
    renderer = renderer_from_config(
        MockVllmConfig(model_config, MockParallelConfig())  # type: ignore[arg-type]
    )
    assert isinstance(renderer, Qwen4Renderer)

    engine = MagicMock(spec=AsyncLLM)
    engine.errored = False
    engine.model_config = model_config
    engine.input_processor = MagicMock()
    engine.renderer = renderer
    engine.vllm_config = SimpleNamespace(use_v2_model_runner=True)
    models = OpenAIServingModels(
        engine_client=engine,
        base_model_paths=[BaseModelPath(name="qwen4", model_path=model_config.model)],
    )
    render = OpenAIServingRender(
        model_config=model_config,
        renderer=renderer,
        model_registry=models.registry,
        request_logger=None,
        chat_template=None,
        chat_template_content_format="auto",
        reasoning_parser="qwen4",
        tool_parser="qwen4",
        enable_auto_tools=True,
    )
    serving = OpenAIServingChat(
        engine,
        models,
        response_role="assistant",
        openai_serving_render=render,
        request_logger=None,
        chat_template=None,
        chat_template_content_format="auto",
        reasoning_parser="qwen4",
        tool_parser="qwen4",
        enable_auto_tools=True,
    )
    messages = [{"role": "user", "content": "Say hello."}]
    expected = native_tokenizer.apply_chat_template(messages, tokenize=True)
    text = "Plan.</think>Hello!"
    output = _output(text, native_tokenizer.encode(text), finish="stop")
    output.prompt_token_ids = expected
    engine.generate.return_value = _generate([output])

    try:
        response = await serving.create_chat_completion(
            ChatCompletionRequest(model="qwen4", messages=messages)
        )
    finally:
        renderer.shutdown()
    assert isinstance(response, ChatCompletionResponse)
    assert response.choices[0].message.content == "Hello!"
    assert response.choices[0].message.reasoning == "Plan."
    engine_prompt, sampling_params, *_ = engine.generate.call_args.args
    assert engine_prompt["prompt_token_ids"] == expected
    assert not sampling_params.skip_special_tokens
    assert not sampling_params.spaces_between_special_tokens
