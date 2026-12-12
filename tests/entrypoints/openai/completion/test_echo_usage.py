# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json

import pytest

from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
from vllm.entrypoints.openai.engine.protocol import (
    RequestResponseMetadata,
    StreamOptions,
)
from vllm.logprobs import Logprob
from vllm.outputs import CompletionOutput, RequestOutput


@pytest.mark.skip_global_cleanup
@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("return_ids", [False, True])
@pytest.mark.parametrize("max_tokens", [0, 1])
async def test_echo_usage_and_logprobs(stream, return_ids, max_tokens):
    serving = OpenAIServingCompletion.__new__(OpenAIServingCompletion)
    serving.enable_force_include_usage = False
    serving.enable_prompt_tokens_details = False
    serving.system_fingerprint = None
    serving.return_tokens_as_token_ids = False
    request = CompletionRequest(
        prompt="Hi",
        max_tokens=max_tokens,
        echo=True,
        return_token_ids=return_ids,
        logprobs=1,
        stream=stream,
        stream_options=StreamOptions(include_usage=True, continuous_usage_stats=True)
        if stream
        else None,
    )
    # Even a prompt-only request has a sampled token inside the engine.
    output = CompletionOutput(
        index=0,
        text="!",
        token_ids=[7],
        cumulative_logprob=None,
        logprobs=[{7: Logprob(-0.5, decoded_token="!")}],
        finish_reason="length",
    )
    result = RequestOutput(
        request_id="r",
        prompt="Hi",
        prompt_token_ids=[5],
        prompt_logprobs=[{5: Logprob(-1.0, decoded_token="Hi")}],
        outputs=[output],
        finished=True,
    )
    metadata = RequestResponseMetadata(request_id="r")
    if stream:

        async def results():
            yield 0, result

        chunks = serving.completion_stream_generator(
            request, [], results(), "r", 0, "m", 1, None, metadata
        )
        data, final, done = [line async for line in chunks]
        assert done == "data: [DONE]\n\n"
        response = json.loads(data.removeprefix("data: "))
        assert response["usage"] == json.loads(final.removeprefix("data: "))["usage"]
    else:
        response = serving.request_output_to_completion_response(
            [result], request, "r", 0, "m", None, metadata
        ).model_dump()
        assert response["choices"][0]["prompt_logprobs"] is not None

    choice = response["choices"][0]
    if return_ids:
        assert choice["prompt_token_ids"] == [5]
        assert choice["token_ids"] == [7] * max_tokens
    assert response["usage"]["completion_tokens"] == max_tokens
    assert response["usage"]["total_tokens"] == 1 + max_tokens
    assert metadata.final_usage_info.completion_tokens == max_tokens
    tokens = ([] if return_ids else ["Hi"]) + ["!"] * max_tokens
    assert choice["text"] == "".join(tokens)
    assert choice["logprobs"]["tokens"] == tokens
    scores = ([] if return_ids else [-1.0]) + [-0.5] * max_tokens
    assert choice["logprobs"]["token_logprobs"] == scores
    assert choice["logprobs"]["text_offset"] == [0, 2][: len(tokens)]
