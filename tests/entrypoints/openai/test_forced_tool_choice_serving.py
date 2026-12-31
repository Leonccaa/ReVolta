# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A forced tool call from the request to the engine and back."""

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.tool_parsers.test_forced_tool_choice import FORMATS, ROME, CharTokenizer
from tests.tool_parsers.test_forced_tool_choice import make_request as _make_request
from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
from vllm.entrypoints.openai.responses.serving import OpenAIServingResponses
from vllm.entrypoints.serve.render.serving import OpenAIServingRender
from vllm.outputs import CompletionOutput, RequestOutput

pytestmark = pytest.mark.cpu_test


def _serve(api, name, **kwargs):
    """Return the arguments the engine got and the response."""
    model_format = FORMATS[name]
    tokenizer = CharTokenizer(model_format.markers)
    prompt = tokenizer.encode(model_format.prompt)
    text = model_format.reasoning + model_format.render(ROME)
    seen: dict[str, Any] = {}

    async def generate(engine_input, sampling_params, *args, **kwargs):
        seen.update(kwargs, params=sampling_params)
        completion = CompletionOutput(
            index=0,
            text=text,
            token_ids=tokenizer.encode(text),
            cumulative_logprob=None,
            logprobs=None,
            finish_reason="stop",
        )
        yield RequestOutput("r", None, prompt, None, [completion], finished=True)

    engine = MagicMock(errored=False)
    engine.generate = generate
    engine.model_config.max_model_len = 4096
    engine.model_config.is_encoder_decoder = False
    engine.model_config.hf_config.model_type = "test"
    engine.model_config.get_diff_sampling_param.return_value = {}
    engine.renderer.tokenizer = tokenizer
    engine.renderer.get_tokenizer.return_value = tokenizer
    engine.renderer.render_chat_async = AsyncMock(
        return_value=([[]], [{"type": "token", "prompt_token_ids": prompt}])
    )
    parsers = {
        "enable_auto_tools": True,
        "tool_parser": model_format.tool_parser,
        "reasoning_parser": model_format.reasoning_parser,
    }
    templates = {"chat_template": None, "chat_template_content_format": "auto"}
    render = OpenAIServingRender(
        model_config=engine.model_config,
        renderer=engine.renderer,
        model_registry=MagicMock(),
        request_logger=None,
        **parsers,
        **templates,
    )
    models = MagicMock()
    models.model_name.return_value = "m"
    models.is_base_model.return_value = True
    serving_cls = OpenAIServingChat if api == "chat" else OpenAIServingResponses
    serving = serving_cls(
        engine,
        models,
        openai_serving_render=render,
        request_logger=None,
        **({"response_role": "assistant"} if api == "chat" else {}),
        **parsers,
        **templates,
    )
    serving._check_model = AsyncMock(return_value=None)
    serving._maybe_get_adapters = MagicMock(return_value=None)
    request = _make_request(api, "required", **kwargs)
    if api == "chat":
        return seen, asyncio.run(serving.create_chat_completion(request))
    return seen, asyncio.run(serving.create_responses(request))


@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize("name", FORMATS)
def test_grammar_reaches_the_engine(name, api):
    seen, response = _serve(api, name)
    assert seen["params"].structured_outputs.structural_tag
    # The other grammars wait until the engine sees the end of the reasoning.
    assert bool(seen["reasoning_ended"]) is FORMATS[name].constrains_reasoning
    after_reasoning = seen["params"].structured_outputs._after_reasoning
    assert after_reasoning is not FORMATS[name].constrains_reasoning
    if api == "chat":
        (call,) = response.choices[0].message.tool_calls
        call = call.function
        assert response.choices[0].finish_reason == "tool_calls"
    else:
        (call,) = [item for item in response.output if item.type == "function_call"]
    assert (call.name, json.loads(call.arguments)) == ROME


def test_hidden_reasoning_does_not_start_the_grammar():
    """include_reasoning only filters the response; the model still reasons."""
    seen, response = _serve("chat", "qwen3_coder", include_reasoning=False)
    assert seen["reasoning_ended"] is False
    assert len(response.choices[0].message.tool_calls) == 1
