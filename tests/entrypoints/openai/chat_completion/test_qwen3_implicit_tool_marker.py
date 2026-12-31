# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU replay: an implicit <tool_call> reasoning end under a grammar.

With thinking enabled, a Qwen3 model may open <tool_call> before closing
</think>. The structured-output manager then ends reasoning at that token and
applies the tool_choice="required" (or named) grammar to the tokens after it,
so the output is ``reasoning<tool_call>[...]`` for a JSON grammar and
``reasoning<tool_call><tool_call>...`` for the native one of qwen3_coder. The
first marker must not be part of the content handed to the tool-call parsing.
"""

import asyncio
import json

import pytest

from tests.entrypoints.openai.chat_completion.test_output_correctness import (
    _byte_tokenizer,
    _choices,
    _generate,
    _output,
    _request,
    _serving,
    _stream,
    _text,
    _tool_calls,
)
from tests.tool_parsers.test_qwen_xml_tool_grammar import JSON_OBJECT, JSON_SCHEMA
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.engine.protocol import RequestResponseMetadata
from vllm.parser.abstract_parser import _WrappedParser
from vllm.reasoning.qwen3_reasoning_parser import Qwen3ReasoningParser
from vllm.tool_parsers.qwen3coder_tool_parser import Qwen3CoderToolParser
from vllm.tool_parsers.qwen3xml_tool_parser import Qwen3XMLToolParser

REASONING = "Call f.\n"
XML_CALL = (
    "<tool_call>\n<function=f>\n<parameter=x>\nv\n</parameter>\n</function>\n"
    "</tool_call>"
)
FORCED = pytest.mark.parametrize(
    "parser_cls, choice, output",
    [
        (Qwen3XMLToolParser, "required", '[{"name": "f", "parameters": {"x": "v"}}]'),
        (Qwen3XMLToolParser, "named", '{"x": "v"}'),
        (Qwen3CoderToolParser, "required", XML_CALL),
        (Qwen3CoderToolParser, "named", XML_CALL),
    ],
)


@pytest.fixture
def tok():
    return _byte_tokenizer()


@pytest.fixture(autouse=True)
def wrapped_parser(monkeypatch):
    monkeypatch.setattr(_WrappedParser, "tool_parser_cls", Qwen3CoderToolParser)
    monkeypatch.setattr(_WrappedParser, "reasoning_parser_cls", Qwen3ReasoningParser)


def _tool_request(tok, choice, stream, parser_cls=Qwen3CoderToolParser):
    tool_choice = (
        {"type": "function", "function": {"name": "f"}} if choice == "named" else choice
    )
    request = _request(stream=stream, tool_choice=tool_choice)
    # Install the same grammar the server does before generation.
    request = parser_cls(tok, request.tools).adjust_request(request)
    params = request.structured_outputs
    if choice == "auto":
        assert params is None
    elif parser_cls is Qwen3XMLToolParser:
        assert params.json is not None
    else:
        assert params.structural_tag is not None
    return request


def _chat_serving():
    serving = _serving(_WrappedParser)
    serving.tool_parser = _WrappedParser.tool_parser_cls
    return serving


def _full(tok, request, text):
    ids = tok.encode(text, add_special_tokens=False)
    response = asyncio.run(
        _chat_serving().chat_completion_full_generator(
            request,
            _generate([_output(text, ids, "stop")]),
            "test",
            "test",
            [],
            tok,
            RequestResponseMetadata(request_id="test"),
            reasoning_parser=Qwen3ReasoningParser(tok),
        )
    )
    choice = response.choices[0]
    calls = [
        (call.function.name, json.loads(call.function.arguments))
        for call in choice.message.tool_calls
    ]
    return choice, calls


def _streamed(tok, request, text, chunk):
    ids = tok.encode(text, add_special_tokens=False)
    outputs = []
    for start in range(0, len(ids), chunk):
        piece = ids[start : start + chunk]
        last = start + chunk >= len(ids)
        outputs.append(
            _output(tok.decode(piece), piece, "stop" if last else None),
        )
    chunks = _stream(_chat_serving(), request, outputs, tok)
    return _choices(chunks)[0]


@FORCED
def test_full_tool_call_after_implicit_end(
    tok, monkeypatch, parser_cls, choice, output
):
    monkeypatch.setattr(_WrappedParser, "tool_parser_cls", parser_cls)
    text = REASONING + "<tool_call>" + output
    request = _tool_request(tok, choice, False, parser_cls)
    message_choice, calls = _full(tok, request, text)
    assert calls == [("f", {"x": "v"})]
    assert message_choice.message.reasoning == REASONING
    expected = "tool_calls" if choice == "required" else "stop"
    assert message_choice.finish_reason == expected


@FORCED
@pytest.mark.parametrize("chunk", [1, 3, 5])
def test_stream_tool_call_after_implicit_end(
    tok, monkeypatch, parser_cls, choice, output, chunk
):
    monkeypatch.setattr(_WrappedParser, "tool_parser_cls", parser_cls)
    text = REASONING + "<tool_call>" + output
    request = _tool_request(tok, choice, True, parser_cls)
    choices = _streamed(tok, request, text, chunk)
    names, arguments = _tool_calls(choices)
    assert names == ["f"]
    assert arguments == {"x": "v"}
    assert _text(choices, "reasoning") == REASONING
    assert _text(choices, "content") == ""


@FORCED
def test_explicit_end_is_unchanged(tok, monkeypatch, parser_cls, choice, output):
    monkeypatch.setattr(_WrappedParser, "tool_parser_cls", parser_cls)
    text = REASONING + "</think>" + output
    _, calls = _full(tok, _tool_request(tok, choice, False, parser_cls), text)
    assert calls == [("f", {"x": "v"})]
    request = _tool_request(tok, choice, True, parser_cls)
    choices = _streamed(tok, request, text, 1)
    assert _tool_calls(choices) == (["f"], {"x": "v"})


@pytest.mark.parametrize("stream", [False, True])
def test_auto_keeps_marker_for_xml_tool_parser(tok, stream):
    # Without a grammar, the implicit end still hands <tool_call> to the parser.
    request = _tool_request(tok, "auto", stream)
    text = REASONING + XML_CALL
    if stream:
        choices = _streamed(tok, request, text, 1)
        assert _tool_calls(choices) == (["f"], {"x": "v"})
        assert _text(choices, "reasoning") == REASONING
    else:
        _, calls = _full(tok, request, text)
        assert calls == [("f", {"x": "v"})]


@FORCED
def test_parser_split_depends_only_on_the_constraint(tok, parser_cls, choice, output):
    parser = Qwen3ReasoningParser(tok)
    text = REASONING + "<tool_call>" + output
    ids = tok.encode(text, add_special_tokens=False)
    constrained = _tool_request(tok, choice, False, parser_cls)
    free = _tool_request(tok, "auto", False)
    for split in (
        lambda request: parser.extract_reasoning(text, request),
        lambda request: parser.extract_reasoning_with_token_ids(text, ids, request),
    ):
        assert split(constrained) == (REASONING, output)
        assert split(free) == (REASONING, "<tool_call>" + output)


@pytest.mark.parametrize("parser_cls", [Qwen3CoderToolParser, Qwen3XMLToolParser])
@pytest.mark.parametrize("response_format", [JSON_OBJECT, JSON_SCHEMA])
@pytest.mark.parametrize("chunk", [None, 1, 5])
@pytest.mark.parametrize("reasoning_end", ["</think>", ""])
def test_auto_tools_with_response_format(
    tok, monkeypatch, parser_cls, response_format, chunk, reasoning_end
):
    monkeypatch.setattr(_WrappedParser, "tool_parser_cls", parser_cls)
    request = _request(stream=chunk is not None, response_format=response_format)
    assert request.tool_choice == "auto"
    request = parser_cls(tok, request.tools).adjust_request(request)
    params = request.to_sampling_params(128, {})
    assert params.structured_outputs.structural_tag is not None
    assert request.response_format is None

    # Replay the parser boundary, not the sampler. The implicit case checks
    # that the opener, which doubles as a reasoning marker, reaches the parser.
    text = REASONING + reasoning_end + XML_CALL
    if chunk is None:
        choice, calls = _full(tok, request, text)
        assert calls == [("f", {"x": "v"})]
        assert choice.message.reasoning == REASONING
        assert not choice.message.content
        assert choice.finish_reason == "tool_calls"
    else:
        choices = _streamed(tok, request, text, chunk)
        assert _tool_calls(choices) == (["f"], {"x": "v"})
        assert _text(choices, "reasoning") == REASONING
        assert _text(choices, "content") == ""
        assert choices[-1]["finish_reason"] == "tool_calls"


@pytest.mark.parametrize("response_format", [JSON_OBJECT, JSON_SCHEMA])
@pytest.mark.parametrize("chunk", [None, 1, 5])
def test_json_response_format_content_after_implicit_end(tok, response_format, chunk):
    request = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "answer in JSON"}],
        stream=chunk is not None,
        response_format=response_format,
    )
    params = request.to_sampling_params(64, {})
    assert params.structured_outputs.json_object or params.structured_outputs.json
    answer = '{"answer": "ok"}'
    text = REASONING + "<tool_call>" + answer
    assert Qwen3ReasoningParser(tok).extract_reasoning(text, request) == (
        REASONING,
        answer,
    )
    if chunk is None:
        choice, calls = _full(tok, request, text)
        assert calls == []
        assert choice.message.reasoning == REASONING
        assert choice.message.content == answer
        assert choice.finish_reason == "stop"
    else:
        choices = _streamed(tok, request, text, chunk)
        assert not any(c["delta"].get("tool_calls") for c in choices)
        assert _text(choices, "reasoning") == REASONING
        assert _text(choices, "content") == answer
        assert choices[-1]["finish_reason"] == "stop"
