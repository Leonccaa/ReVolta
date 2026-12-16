# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for reasoning_effort -> enable_thinking mapping.

Models like Gemma4 require enable_thinking=True in chat_template_kwargs to
activate thinking mode. This mapping ensures that when a user requests
reasoning (via reasoning_effort or reasoning.effort), the template kwarg
is injected automatically.
"""

import asyncio
import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from openai.types.shared import Reasoning

from tests.entrypoints.openai.chat_completion.test_output_correctness import (
    _byte_tokenizer,
    _generate,
    _output,
)
from vllm import envs
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
from vllm.entrypoints.openai.responses import serving as responses_serving
from vllm.entrypoints.openai.responses.context import ParsableContext
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.entrypoints.openai.responses.serving import OpenAIServingResponses
from vllm.entrypoints.serve.render.serving import OpenAIServingRender
from vllm.inputs import tokens_input
from vllm.renderers import ChatParams


def _build_chat_request(**kwargs) -> ChatCompletionRequest:
    defaults = dict(
        model="test-model",
        messages=[{"role": "user", "content": "Hello"}],
    )
    defaults.update(kwargs)
    return ChatCompletionRequest(**defaults)


def _build_responses_request(**kwargs) -> ResponsesRequest:
    defaults = dict(
        model="test-model",
        input=[{"role": "user", "content": "Hello"}],
    )
    defaults.update(kwargs)
    return ResponsesRequest(**defaults)


@pytest.mark.parametrize("unset", [None, "auto"])
def test_unset_server_template_default_is_omitted(unset):
    params = ChatParams().with_defaults({"enable_thinking": unset, "keep": False})
    assert params.chat_template_kwargs == {"keep": False}


class TestChatCompletionReasoningEffort:
    """Chat Completions: reasoning_effort -> enable_thinking."""

    @pytest.mark.parametrize("effort", ["low", "medium", "high"])
    def test_non_none_effort_injects_enable_thinking_true(self, effort):
        request = _build_chat_request(reasoning_effort=effort)
        params = request.build_chat_params(None, "auto")
        assert params.chat_template_kwargs["enable_thinking"] is True

    def test_none_effort_injects_enable_thinking_false(self):
        request = _build_chat_request(reasoning_effort="none")
        params = request.build_chat_params(None, "auto")
        assert params.chat_template_kwargs["enable_thinking"] is False

    def test_no_effort_does_not_inject(self):
        request = _build_chat_request()
        params = request.build_chat_params(None, "auto")
        assert "enable_thinking" not in params.chat_template_kwargs

    def test_explicit_user_kwarg_not_overridden(self):
        request = _build_chat_request(
            reasoning_effort="high",
            chat_template_kwargs={"enable_thinking": False},
        )
        params = request.build_chat_params(None, "auto")
        assert params.chat_template_kwargs["enable_thinking"] is False

    def test_reasoning_effort_still_in_kwargs(self):
        request = _build_chat_request(reasoning_effort="high")
        params = request.build_chat_params(None, "auto")
        assert params.chat_template_kwargs["reasoning_effort"] == "high"


class TestResponsesReasoningEffort:
    """Responses API: reasoning.effort -> enable_thinking."""

    @pytest.mark.parametrize("effort", ["low", "medium", "high"])
    def test_non_none_effort_injects_enable_thinking_true(self, effort):
        request = _build_responses_request(
            reasoning=Reasoning(effort=effort),
        )
        params = request.build_chat_params(None, "auto")
        assert params.chat_template_kwargs["enable_thinking"] is True

    def test_none_effort_injects_enable_thinking_false(self):
        request = _build_responses_request(
            reasoning=Reasoning(effort="none"),
        )
        params = request.build_chat_params(None, "auto")
        assert params.chat_template_kwargs["enable_thinking"] is False

    def test_no_reasoning_does_not_inject(self):
        request = _build_responses_request()
        params = request.build_chat_params(None, "auto")
        assert "enable_thinking" not in params.chat_template_kwargs

    def test_explicit_user_kwarg_not_overridden(self):
        request = _build_responses_request(
            reasoning=Reasoning(effort="high"),
            chat_template_kwargs={"enable_thinking": False},
        )
        params = request.build_chat_params(None, "auto")
        assert params.chat_template_kwargs["enable_thinking"] is False

    def test_reasoning_effort_still_in_kwargs(self):
        request = _build_responses_request(
            reasoning=Reasoning(effort="high"),
        )
        params = request.build_chat_params(None, "auto")
        assert params.chat_template_kwargs["reasoning_effort"] == "high"


@pytest.mark.parametrize(
    ("route", "effort", "stream"),
    [
        (route, effort, stream)
        for route in ("chat", "responses")
        for effort in ("none", "high")
        for stream in (False, True)
    ]
    + [("responses-context", None, False)],
)
@pytest.mark.parametrize(
    "defaults", [{}, {"enable_thinking": True}, {"enable_thinking": False}]
)
@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"enable_thinking": None},
        {"enable_thinking": "auto"},
        {"enable_thinking": True},
        {"enable_thinking": False},
    ],
    ids=["missing", "null", "auto", "true", "false"],
)
def test_serving_normalizes_reasoning_kwargs(
    route, effort, stream, defaults, kwargs, monkeypatch
):
    asyncio.run(
        _check_serving_reasoning_kwargs(
            route, effort, stream, defaults, kwargs, monkeypatch
        )
    )


async def _check_serving_reasoning_kwargs(
    route, effort, stream, defaults, kwargs, monkeypatch
):
    tokenizer = _byte_tokenizer()
    hf_config = SimpleNamespace(model_type="qwen3")
    model_config = SimpleNamespace(
        model="test",
        max_model_len=100,
        hf_config=hf_config,
        hf_text_config=hf_config,
        multimodal_config=None,
        enable_prompt_embeds=False,
        is_encoder_decoder=False,
        generation_config="auto",
        override_generation_config={},
        get_diff_sampling_param=dict,
    )
    seen = {}

    async def render_chat(messages, chat_params, *_args, **_kwargs):
        template_kwargs = chat_params.get_apply_chat_template_kwargs()
        seen["render"] = template_kwargs.get("enable_thinking", True)
        prompt = "q<think>" if seen["render"] else "q<think></think>"
        return messages, [tokens_input(tokenizer.encode(prompt))]

    def generate(prompt, *_args, reasoning_parser_kwargs, **_kwargs):
        seen["parser"] = reasoning_parser_kwargs["chat_template_kwargs"].get(
            "enable_thinking", True
        )
        text = "answer"
        output = _output(text, tokenizer.encode(text), "stop")
        output.prompt_token_ids = prompt["prompt_token_ids"]
        return _generate([output])

    renderer = SimpleNamespace(
        tokenizer=tokenizer,
        get_tokenizer=lambda: tokenizer,
        render_chat_async=render_chat,
        track_mm_cache_items=lambda: nullcontext([]),
    )
    engine = SimpleNamespace(
        model_config=model_config,
        renderer=renderer,
        input_processor=None,
        errored=False,
        generate=generate,
        vllm_config=SimpleNamespace(use_v2_model_runner=True),
    )
    models = MagicMock()
    models.is_base_model.return_value = True
    models.model_name.return_value = "test"
    options = dict(
        request_logger=None,
        chat_template=None,
        chat_template_content_format="auto",
        reasoning_parser="qwen3",
        default_chat_template_kwargs=defaults,
    )
    render = OpenAIServingRender(model_config, renderer, models, **options)
    if route == "chat":
        serving = OpenAIServingChat(
            engine,
            models,
            response_role="assistant",
            openai_serving_render=render,
            **options,
        )
        response = await serving.create_chat_completion(
            _build_chat_request(
                stream=stream,
                max_completion_tokens=4,
                reasoning_effort=effort,
                chat_template_kwargs=kwargs,
            )
        )
        if stream:
            chunks = [
                json.loads(line.removeprefix("data: "))
                async for line in response
                if line != "data: [DONE]\n\n"
            ]
            assert any(chunk["choices"] for chunk in chunks)
        else:
            assert response.choices
    else:
        experimental = route == "responses-context"
        monkeypatch.setattr(envs, "VLLM_USE_EXPERIMENTAL_PARSER_CONTEXT", experimental)
        if experimental:

            class RecordingContext(ParsableContext):
                def __init__(self, **kwargs):
                    super().__init__(**kwargs)
                    seen["context"] = (
                        self.parser.reasoning_parser_instance.thinking_enabled
                    )

            monkeypatch.setattr(responses_serving, "ParsableContext", RecordingContext)

        serving = OpenAIServingResponses(engine, models, render, **options)
        response = await serving.create_responses(
            _build_responses_request(
                stream=stream,
                reasoning=Reasoning(effort=effort) if effort else None,
                chat_template_kwargs=kwargs,
            )
        )
        if stream:
            events = [event.type async for event in response]
            assert "response.completed" in events
        else:
            assert response.status == "completed"

    explicit = kwargs.get("enable_thinking")
    expected = (
        defaults.get("enable_thinking", True) if effort is None else effort != "none"
    )
    if isinstance(explicit, bool):
        expected = explicit
    assert seen["render"] is expected
    assert seen["parser"] is expected
    if route == "responses-context":
        assert seen["context"] is expected
