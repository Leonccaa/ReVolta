# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from tests.entrypoints.openai.chat_completion.test_output_correctness import (
    _byte_tokenizer,
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.reasoning import ReasoningParserManager
from vllm.sampling_params import SamplingParams
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.detokenizer import IncrementalDetokenizer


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


@pytest.mark.parametrize(
    ("controls", "prompt", "kept"),
    [
        ({"reasoning_effort": "high"}, "q<think>", "think STOP more</think>answer "),
        ({"reasoning_effort": "none"}, "q<think></think>", "think "),
    ],
)
def test_qwen4_stop_string_skips_reasoning(controls, prompt, kept):
    """A stop string ends the request only outside the reasoning span, which
    follows the Qwen4 thinking controls."""
    tokenizer = _byte_tokenizer()
    request = EngineCoreRequest(
        request_id="test",
        external_req_id="test",
        prompt_token_ids=tokenizer.encode(prompt),
        mm_features=None,
        sampling_params=SamplingParams(stop=["STOP"]),
        pooling_params=None,
        arrival_time=0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        reasoning_ended=prompt.endswith("</think>"),
        reasoning_parser_kwargs={"chat_template_kwargs": controls},
    )
    detokenizer = IncrementalDetokenizer.from_new_request(
        tokenizer, request, reasoning_parser_name="qwen4"
    )

    hit = detokenizer.update(
        tokenizer.encode("think STOP more</think>answer STOP tail"), False
    )

    assert hit == "STOP"
    assert detokenizer.output_text == kept
