# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from tests.entrypoints.openai.chat_completion.test_output_correctness import (
    _byte_tokenizer,
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.reasoning import ReasoningParserManager


@pytest.mark.parametrize(
    ("controls", "thinking"),
    [
        ({}, True),
        ({"enable_thinking": False}, False),
        ({"thinking": False, "enable_thinking": True}, False),
        ({"thinking": True, "enable_thinking": False}, True),
        ({"reasoning_effort": "off"}, False),
        ({"reasoning_effort": "none"}, False),
    ],
)
def test_qwen4_thinking_controls(controls, thinking):
    tokenizer = _byte_tokenizer()
    parser_cls = ReasoningParserManager.get_reasoning_parser("qwen4")
    parser = parser_cls(tokenizer, chat_template_kwargs=controls)
    request = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}])
    ids = tokenizer.encode("ab")
    prompt = tokenizer.encode("<think>" if thinking else "<think></think>")

    assert parser.is_reasoning_end(prompt) is not thinking
    assert parser.extract_reasoning_with_token_ids("ab", ids, request) == (
        ("ab", None) if thinking else (None, "ab")
    )
    delta = parser.extract_reasoning_streaming("", "ab", "ab", [], ids, ids)
    assert (delta.reasoning, delta.content) == (
        ("ab", None) if thinking else (None, "ab")
    )


@pytest.mark.parametrize(
    ("request_kwargs", "spaces"),
    [({}, False), ({"spaces_between_special_tokens": True}, True)],
)
def test_qwen4_detokenization_defaults(request_kwargs, spaces):
    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "hi"}], **request_kwargs
    )
    parser_cls = ReasoningParserManager.get_reasoning_parser("qwen4")
    request = parser_cls(_byte_tokenizer()).adjust_request(request)
    sampling = request.to_sampling_params(32, {})
    assert not sampling.skip_special_tokens
    assert sampling.spaces_between_special_tokens is spaces


def test_qwen4_stream_keeps_the_explicit_special_token_spacing():
    tokenizer = _byte_tokenizer()
    parser_cls = ReasoningParserManager.get_reasoning_parser("qwen4")
    parser = parser_cls(tokenizer)
    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "hi"}],
        spaces_between_special_tokens=True,
    )
    parser.prepare_streaming(request)
    ids = tokenizer.encode("Plan</think>391")
    text = " Plan </think> 391"
    delta = parser.extract_reasoning_streaming("", text, text, [], ids, ids)
    assert (delta.reasoning, delta.content) == (" Plan ", " 391")
