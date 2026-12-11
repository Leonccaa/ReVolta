# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""count_tokens must not touch the generation path's multimodal sender cache.

Counting renders the prompt but never sends it to the engine. If it used the
sender cache, the cache would treat the items as already sent, and a later
generation request with the same image would reach the engine without it.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from vllm.entrypoints.anthropic.protocol import AnthropicCountTokensRequest
from vllm.entrypoints.anthropic.serving import AnthropicServingMessages
from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat


def test_count_tokens_skips_mm_cache():
    serving = object.__new__(AnthropicServingMessages)
    chat_request = object()
    serving._convert_anthropic_to_openai_request = lambda request: chat_request
    serving.render_chat_request = AsyncMock(
        return_value=([], [{"prompt_token_ids": [1, 2, 3]}])
    )
    request = AnthropicCountTokensRequest(
        model="m", messages=[{"role": "user", "content": "hi"}]
    )

    response = asyncio.run(serving.count_tokens(request))

    serving.render_chat_request.assert_awaited_once_with(
        chat_request, skip_mm_cache=True
    )
    assert response.input_tokens == 3


@pytest.mark.parametrize("skip_mm_cache", [None, False, True])
def test_render_chat_request_forwards_skip_mm_cache(skip_mm_cache):
    serving = object.__new__(OpenAIServingChat)
    serving._check_model = AsyncMock(return_value=None)
    serving.engine_client = SimpleNamespace(errored=False)
    render_chat = AsyncMock(return_value=([], []))
    serving.openai_serving_render = SimpleNamespace(render_chat=render_chat)
    request = object()

    if skip_mm_cache is None:
        asyncio.run(serving.render_chat_request(request))
    else:
        asyncio.run(serving.render_chat_request(request, skip_mm_cache=skip_mm_cache))

    render_chat.assert_awaited_once_with(request, skip_mm_cache=bool(skip_mm_cache))
