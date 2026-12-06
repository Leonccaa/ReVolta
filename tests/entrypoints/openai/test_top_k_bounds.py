# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""top_k above the int64 range is a request validation error (HTTP 400).

Without an upper bound, the value reached the sampler and the request failed
with an empty 500 response.
"""

import io

import pydantic
import pytest
from fastapi import UploadFile

from vllm.entrypoints.anthropic.protocol import AnthropicMessagesRequest
from vllm.entrypoints.openai.chat_completion.protocol import (
    BatchChatCompletionRequest,
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.entrypoints.speech_to_text.transcription.protocol import (
    TranscriptionRequest,
)

_INT64_MAX = 2**63 - 1
_MESSAGES = [{"role": "user", "content": "hi"}]

_REQUESTS = [
    (ChatCompletionRequest, {"model": "m", "messages": _MESSAGES}),
    (BatchChatCompletionRequest, {"model": "m", "messages": [_MESSAGES]}),
    (CompletionRequest, {"model": "m", "prompt": "hi"}),
    (ResponsesRequest, {"model": "m", "input": "hi"}),
    (AnthropicMessagesRequest, {"model": "m", "max_tokens": 8, "messages": _MESSAGES}),
    (
        TranscriptionRequest,
        {"model": "m", "file": UploadFile(io.BytesIO(b""), filename="a.wav")},
    ),
]


@pytest.mark.parametrize(("request_cls", "fields"), _REQUESTS)
def test_top_k_at_int64_max_is_accepted(request_cls, fields):
    request = request_cls.model_validate({**fields, "top_k": _INT64_MAX})
    assert request.top_k == _INT64_MAX


@pytest.mark.parametrize(("request_cls", "fields"), _REQUESTS)
def test_top_k_above_int64_is_rejected(request_cls, fields):
    with pytest.raises(pydantic.ValidationError):
        request_cls.model_validate({**fields, "top_k": _INT64_MAX + 1})
