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
