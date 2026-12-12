# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tool call tags written inside an argument value, and sibling functions.

The literal-tag and sibling-function cases follow 1CatAI/1Cat-vLLM#1684
(tests/sm70/test_v156_regression_fixes.py). A </function> closes its function
only when </tool_call>, a sibling <function=, or the end of the text follows.
"""

import json

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.tool_parsers.qwen3coder_tool_parser import Qwen3CoderToolParser


class _DummyTokenizer:
    def get_vocab(self):
        return {"<tool_call>": 151657, "</tool_call>": 151658}

    def encode(self, text, add_special_tokens=False):
        return list(text.encode("utf-8"))


WRITE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "Write",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["file_path", "content"],
            },
        },
    }
]


def _write_request():
    return ChatCompletionRequest(
        model="qwen3-coder",
        messages=[{"role": "user", "content": "write file"}],
        tools=WRITE_TOOLS,
    )


def _stream(parser, text, chunk_size, request):
    """Feed text in chunks; return {index: {"name", "arguments"}} and content."""
    calls: dict[int, dict[str, str]] = {}
    content = ""
    previous = ""
    for i in range(0, len(text), chunk_size):
        delta = text[i : i + chunk_size]
        current = previous + delta
        result = parser.extract_tool_calls_streaming(
            previous_text=previous,
            current_text=current,
            delta_text=delta,
            previous_token_ids=[],
            current_token_ids=[],
            delta_token_ids=[],
            request=request,
        )
        previous = current
        if result is None:
            continue
        content += result.content or ""
        for call in result.tool_calls:
            entry = calls.setdefault(call.index, {"name": "", "arguments": ""})
            if call.function and call.function.name:
                entry["name"] = call.function.name
            if call.function and call.function.arguments:
                entry["arguments"] += call.function.arguments
    final = parser.finish_streaming()
    if final is not None:
        content += final.content or ""
        for call in final.tool_calls:
            entry = calls.setdefault(call.index, {"name": "", "arguments": ""})
            if call.function and call.function.arguments:
                entry["arguments"] += call.function.arguments
    return calls, content


LITERALS = [
    "before</tool_call>after",
    "before</function>after",
    "</parameter><parameter=x>",
    "before</parameter>\n</function>\nafter",
    "before<tool_call>after",
    "before</parameter>after",
    "a</parameter><parameter=content>b",
]


@pytest.mark.parametrize("literal_content", LITERALS)
@pytest.mark.parametrize("chunk_size", [1, 3, 7, 19, 1000])
def test_literal_tags_in_string_argument(literal_content, chunk_size):
    request = _write_request()
    xml_out = (
        "<tool_call>\n"
        "<function=Write>\n"
        "<parameter=file_path>\n/tmp/a.py\n</parameter>\n"
        f"<parameter=content>\n{literal_content}\n</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )

    parser = Qwen3CoderToolParser(_DummyTokenizer(), request.tools)
    extracted = parser.extract_tool_calls(xml_out, request)
    assert extracted.tools_called
    assert len(extracted.tool_calls) == 1
    args = json.loads(extracted.tool_calls[0].function.arguments)
    assert args == {"file_path": "/tmp/a.py", "content": literal_content}

    stream_parser = Qwen3CoderToolParser(_DummyTokenizer(), request.tools)
    calls, content = _stream(stream_parser, xml_out, chunk_size, request)
    assert content == ""
    assert list(calls) == [0]
    assert json.loads(calls[0]["arguments"]) == args


SIBLINGS = (
    "<tool_call>\n"
    "<function=fn1>\n<parameter=a>\n1\n</parameter>\n</function>\n"
    "<function=fn2>\n<parameter=b>\n2\n</parameter>\n</function>\n"
    "</tool_call>"
)


@pytest.mark.parametrize("chunk_size", [1, 3, 7, 19, 1000])
def test_sibling_functions_in_one_block_stream_as_two_calls(chunk_size):
    request = ChatCompletionRequest(model="qwen3-coder", messages=[])
    parser = Qwen3CoderToolParser(_DummyTokenizer())
    calls, content = _stream(parser, SIBLINGS, chunk_size, request)

    assert content == ""
    assert [calls[i]["name"] for i in sorted(calls)] == ["fn1", "fn2"]
    assert json.loads(calls[0]["arguments"]) == {"a": "1"}
    assert json.loads(calls[1]["arguments"]) == {"b": "2"}

    extracted = Qwen3CoderToolParser(_DummyTokenizer()).extract_tool_calls(
        SIBLINGS, request
    )
    assert [
        (call.function.name, json.loads(call.function.arguments))
        for call in extracted.tool_calls
    ] == [("fn1", {"a": "1"}), ("fn2", {"b": "2"})]


@pytest.mark.parametrize("chunk_size", [1, 7, 1000])
def test_close_that_ends_the_stream_is_completed_at_finish(chunk_size):
    # The close waits for the text after it; the stream ends first.
    request = _write_request()
    text = (
        "<tool_call>\n<function=Write>\n"
        "<parameter=file_path>\n/tmp/a.py\n</parameter>\n"
        "<parameter=content>\nbody\n</parameter>\n</function>"
    )
    parser = Qwen3CoderToolParser(_DummyTokenizer(), request.tools)
    calls, _ = _stream(parser, text, chunk_size, request)
    assert json.loads(calls[0]["arguments"]) == {
        "file_path": "/tmp/a.py",
        "content": "body",
    }


def _calls(parser, text, chunk_size, request):
    """Return the streamed and the non-streamed calls as (name, arguments)."""
    extracted = Qwen3CoderToolParser(_DummyTokenizer(), request.tools)
    extracted = extracted.extract_tool_calls(text, request)
    final = [
        (call.function.name, json.loads(call.function.arguments))
        for call in extracted.tool_calls
    ]
    calls, content = _stream(parser, text, chunk_size, request)
    streamed = [
        (calls[i]["name"], json.loads(calls[i]["arguments"])) for i in sorted(calls)
    ]
    return final, streamed, content


@pytest.mark.parametrize("chunk_size", [1, 7, 1000])
@pytest.mark.xfail(
    strict=True,
    reason="a complete example call in an argument ends it early, as on main",
)
def test_example_call_in_string_argument(chunk_size):
    # Known limitation: a whole example call, here in a fence, should be
    # argument text.
    request = _write_request()
    example = (
        "Example:\n```\n<tool_call>\n<function=Write>\n"
        "<parameter=file_path>\nx\n</parameter>\n</function>\n</tool_call>\n```\n"
        "done"
    )
    text = (
        "<tool_call>\n<function=Write>\n"
        "<parameter=file_path>\n/tmp/a.md\n</parameter>\n"
        f"<parameter=content>\n{example}\n</parameter>\n</function>\n</tool_call>"
    )
    parser = Qwen3CoderToolParser(_DummyTokenizer(), request.tools)
    final, streamed, content = _calls(parser, text, chunk_size, request)
    expected = [("Write", {"file_path": "/tmp/a.md", "content": example})]
    assert final == streamed == expected
    assert content == ""


@pytest.mark.parametrize("chunk_size", [1, 7, 1000])
@pytest.mark.xfail(
    strict=True,
    reason="a complete example call in an argument ends it early, and the fence "
    "after the example then hides the next call; main keeps that call only when "
    "not streaming",
)
def test_call_after_a_complete_example_call(chunk_size):
    # Known limitation: the second call should be sent.
    request = _write_request()
    example = (
        "```\n<tool_call>\n<function=Write>\n<parameter=file_path>\nx\n"
        "</parameter>\n</function>\n</tool_call>\n```\ndone"
    )
    text = (
        "<tool_call>\n<function=Write>\n<parameter=file_path>\na\n</parameter>\n"
        f"<parameter=content>\n{example}\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=Write>\n<parameter=file_path>\nb\n</parameter>\n"
        "<parameter=content>\nB\n</parameter>\n</function>\n</tool_call>"
    )
    parser = Qwen3CoderToolParser(_DummyTokenizer(), request.tools)
    final, streamed, _ = _calls(parser, text, chunk_size, request)
    assert final[1:] == streamed[1:] == [("Write", {"file_path": "b", "content": "B"})]


@pytest.mark.parametrize("chunk_size", [1, 7, 1000])
def test_json_call_with_tags_in_a_string(chunk_size):
    request = _write_request()
    arguments = {
        "file_path": "/tmp/a",
        "content": "<function=example><parameter=content>raw text",
    }
    text = (
        "<tool_call>\n"
        + json.dumps({"name": "Write", "arguments": arguments})
        + "\n</tool_call>"
    )
    parser = Qwen3CoderToolParser(_DummyTokenizer(), request.tools)
    final, streamed, content = _calls(parser, text, chunk_size, request)
    assert final == streamed == [("Write", arguments)]
    assert content == ""


def _tool(name, properties, **schema):
    parameters = {
        "type": "object",
        "properties": {key: {"type": "string"} for key in properties},
        **schema,
    }
    return {"type": "function", "function": {"name": name, "parameters": parameters}}


@pytest.mark.parametrize("chunk_size", [1, 7, 1000])
def test_undeclared_sibling_does_not_drop_the_next_one(chunk_size):
    request = ChatCompletionRequest(
        model="qwen3-coder",
        messages=[],
        tools=[_tool("Edit", ["a"]), _tool("Write", ["b"])],
    )
    unknown = "<function=X>\n<parameter=c>\n3\n</parameter>\n</function>\n"
    text = (
        "<tool_call>\n<function=Edit>\n<parameter=a>\n1\n</parameter>\n</function>\n"
        + unknown
        + "<function=Write>\n<parameter=b>\n2\n</parameter>\n</function>\n"
        "</tool_call>"
    )
    parser = Qwen3CoderToolParser(_DummyTokenizer(), request.tools)
    final, streamed, content = _calls(parser, text, chunk_size, request)
    assert final == streamed == [("Edit", {"a": "1"}), ("Write", {"b": "2"})]
    assert content == unknown


@pytest.mark.parametrize("chunk_size", [1, 7, 1000])
def test_additional_property_after_a_close(chunk_size):
    request = ChatCompletionRequest(
        model="qwen3-coder",
        messages=[],
        tools=[_tool("T", ["name"], additionalProperties={"type": "string"})],
    )
    text = (
        "<tool_call>\n<function=T>\n<parameter=name>\nreport\n</parameter>\n"
        "<parameter=color>\nblue\n</parameter>\n</function>\n</tool_call>"
    )
    parser = Qwen3CoderToolParser(_DummyTokenizer(), request.tools)
    final, streamed, content = _calls(parser, text, chunk_size, request)
    assert final == streamed == [("T", {"name": "report", "color": "blue"})]
    assert content == ""
