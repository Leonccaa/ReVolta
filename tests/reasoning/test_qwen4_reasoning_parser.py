# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from tests.entrypoints.openai.chat_completion.test_output_correctness import (
    _byte_tokenizer,
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.abstract_parser import _WrappedParser
from vllm.reasoning import ReasoningParserManager
from vllm.sampling_params import SamplingParams
from vllm.tokenizers.detokenizer_utils import decode_spaced_prefix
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


@pytest.mark.parametrize("leading_separator", [False, True])
def test_qwen4_full_response_keeps_the_explicit_special_token_spacing(
    leading_separator,
):
    """With spaces around special tokens, the full response splits at the real
    end token even after reasoning quotes the tag as text."""
    tokenizer = _byte_tokenizer()
    parser = ReasoningParserManager.get_reasoning_parser("qwen4")(tokenizer)
    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "hi"}],
        spaces_between_special_tokens=True,
    )
    quoted = [i for char in "quote </think> more" for i in tokenizer.encode(char)]
    ids = quoted + tokenizer.encode("</think>391")
    text = decode_spaced_prefix(tokenizer, ids, "")
    assert text.startswith(" ")
    if not leading_separator:
        text = text[1:]

    reasoning, content = parser.extract_reasoning_with_token_ids(text, ids, request)

    assert reasoning is not None and reasoning.strip() == "quote </think> more"
    assert content is not None and content.strip() == "391"


def test_qwen_content_ids_start_at_the_first_tool_call():
    """Two tool calls arriving together both belong to the content that the
    first opener starts."""
    tokenizer = _byte_tokenizer()
    parser = ReasoningParserManager.get_reasoning_parser("qwen4")(tokenizer)
    call = "<tool_call>\n<function=f>\n</function>\n</tool_call>"
    ids = tokenizer.encode("plan" + call + call)
    opener = tokenizer.vocab["<tool_call>"]

    content_ids = parser.extract_content_ids(ids)

    assert content_ids == ids[ids.index(opener) :]
    assert content_ids.count(opener) == 2


@pytest.mark.parametrize("structural", [True, False])
@pytest.mark.parametrize("split", [0, 3, 8])
@pytest.mark.parametrize("spaced", [False, True])
def test_qwen4_preclosed_answer_only_drops_initial_special_end(
    monkeypatch, structural, split, spaced
):
    tokenizer = _byte_tokenizer()
    tokenizer.add_special_tokens({"additional_special_tokens": ["</think>"]})
    parser_cls = ReasoningParserManager.get_reasoning_parser("qwen4")
    monkeypatch.setattr(_WrappedParser, "reasoning_parser_cls", parser_cls)
    kwargs = {"enable_thinking": False}
    parser = parser_cls(tokenizer, chat_template_kwargs=kwargs)
    stream = _WrappedParser(tokenizer, chat_template_kwargs=kwargs)
    request = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}])
    prompt = tokenizer.encode("<think></think>")
    marker = "</think>"
    ids = (
        tokenizer.encode(marker)
        if structural
        else [i for char in marker for i in tokenizer.encode(char)]
    )
    request.spaces_between_special_tokens = spaced
    if spaced and structural:
        marker = decode_spaced_prefix(tokenizer, ids, "")
    suffix = "answer</think>"
    expected = suffix if structural else marker + suffix
    assert parser.extract_reasoning_with_token_ids(
        marker + suffix, ids + tokenizer.encode(suffix), request, prompt
    ) == (None, expected)
    chunks = [
        stream.parse_delta(marker[:split], ids, request, prompt),
        stream.parse_delta(marker[split:] + suffix, tokenizer.encode(suffix), request),
    ]
    assert "".join(chunk.content or "" for chunk in chunks if chunk) == expected
