# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Checklist cases for the qwen3_coder tool parser.

The cases come from the four generic problems listed by the 1Cat parser
replacement PR: bare JSON arguments, text held by an unmatched tag, tag
shaped text that is not a real call, and string arguments streamed only up
to a safe boundary. Each item is checked in the streaming and in the
non-streaming path.
"""

import json

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
)
from vllm.tokenizers import get_tokenizer
from vllm.tokenizers.detokenizer_utils import detokenize_incrementally
from vllm.tool_parsers.qwen3coder_tool_parser import Qwen3CoderToolParser

MODEL = "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8"

READ_TOOL = ChatCompletionToolsParam(
    type="function",
    function={
        "name": "Read",
        "description": "Read a file",
        "parameters": {
            "type": "object",
            "properties": {"file_path": {"type": "string"}},
            "required": ["file_path"],
        },
    },
)

WRITE_TOOL = ChatCompletionToolsParam(
    type="function",
    function={
        "name": "write",
        "description": "Write a file",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        },
    },
)

TOOLS = [READ_TOOL, WRITE_TOOL]


@pytest.fixture(scope="module")
def tokenizer():
    return get_tokenizer(tokenizer_name=MODEL)


@pytest.fixture
def req():
    return ChatCompletionRequest(model=MODEL, messages=[], tools=TOOLS)


def _parser(tokenizer, req):
    return Qwen3CoderToolParser(tokenizer, tools=req.tools)


def _non_streaming(parser, req, text):
    parsed = parser.extract_tool_calls(text, req)
    return parsed.content or "", [
        (call.function.name, call.function.arguments or "")
        for call in parsed.tool_calls
    ]


def _streaming(parser, tokenizer, req, text, burst=1):
    """Feed the text like the serving loop does and collect the output."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    previous_text = ""
    previous_tokens = None
    prefix_offset = 0
    read_offset = 0
    content = ""
    calls: list[tuple[int, str, str]] = []
    arg_fragments: list[str] = []
    index = 0
    while index < len(ids):
        step = ids[index : index + burst]
        delta_text = ""
        for offset in range(len(step)):
            current_ids = ids[: index + offset + 1]
            new_tokens, piece, prefix_offset, read_offset = detokenize_incrementally(
                tokenizer=tokenizer,
                all_input_ids=current_ids,
                prev_tokens=previous_tokens,
                prefix_offset=prefix_offset,
                read_offset=read_offset,
                skip_special_tokens=False,
                spaces_between_special_tokens=True,
            )
            previous_tokens = (
                previous_tokens + new_tokens if previous_tokens else new_tokens
            )
            delta_text += piece
        current_text = previous_text + delta_text
        delta = parser.extract_tool_calls_streaming(
            previous_text,
            current_text,
            delta_text,
            ids[:index],
            ids[: index + len(step)],
            step,
            request=req,
        )
        if delta is not None:
            content += delta.content or ""
            for call in delta.tool_calls or []:
                function = call.function
                arguments = function.arguments if function is not None else ""
                arg_fragments.append(arguments or "")
                calls.append(
                    (
                        call.index if call.index is not None else index,
                        function.name if function is not None else "",
                        arguments or "",
                    )
                )
        previous_text = current_text
        index += len(step)
    final = parser.finish_streaming()
    if final is not None:
        content += final.content or ""
        for call in final.tool_calls or []:
            function = call.function
            arguments = function.arguments if function is not None else ""
            arg_fragments.append(arguments or "")
            calls.append(
                (
                    call.index if call.index is not None else index,
                    function.name if function is not None else "",
                    arguments or "",
                )
            )
    return content, calls, arg_fragments


def _merge(calls: list[tuple[int, str, str]]) -> list[tuple[str, str]]:
    """Join the streamed argument fragments per call index."""
    merged: dict[int, list[str]] = {}
    names: dict[int, str] = {}
    for index, name, arguments in calls:
        merged.setdefault(index, []).append(arguments)
        if name:
            names.setdefault(index, name)
    return [(names.get(index, ""), "".join(parts)) for index, parts in merged.items()]


# 1. Bare JSON arguments: the body of <function=...> is one JSON object.


BARE_JSON_CALLS = [
    pytest.param(
        '<tool_call>\n<function=Read>{"file_path": "/tmp/a.py"}</function>\n'
        "</tool_call>",
        {"file_path": "/tmp/a.py"},
        id="wrapped",
    ),
    pytest.param(
        '<function=Read>{"file_path": "/tmp/a.py"}</function>',
        {"file_path": "/tmp/a.py"},
        id="bare_function",
    ),
    pytest.param(
        '<tool_call>\n<function=Read>\n{"file_path": "/tmp/a.py"}\n</function>\n'
        "</tool_call>",
        {"file_path": "/tmp/a.py"},
        id="wrapped_with_newlines",
    ),
]


@pytest.mark.parametrize("text,expected", BARE_JSON_CALLS)
def test_bare_json_arguments_non_streaming(tokenizer, req, text, expected):
    parser = _parser(tokenizer, req)
    content, calls = _non_streaming(parser, req, text)
    assert len(calls) == 1
    name, arguments = calls[0]
    assert name == "Read"
    assert json.loads(arguments) == expected


@pytest.mark.parametrize("burst", [1, 5])
@pytest.mark.parametrize("text,expected", BARE_JSON_CALLS)
def test_bare_json_arguments_streaming(tokenizer, req, text, expected, burst):
    parser = _parser(tokenizer, req)
    content, calls, _ = _streaming(parser, tokenizer, req, text, burst)
    merged = _merge(calls)
    assert len(merged) == 1
    name, arguments = merged[0]
    assert name == "Read"
    assert json.loads(arguments) == expected
    # The streamed arguments must match the non-streaming ones byte for byte.
    _, non_streaming_calls = _non_streaming(_parser(tokenizer, req), req, text)
    assert arguments == non_streaming_calls[0][1]


def test_bare_json_arguments_keep_the_xml_form(tokenizer, req):
    text = (
        "<tool_call>\n<function=Read>\n<parameter=file_path>\n/tmp/a.py\n"
        "</parameter>\n</function>\n</tool_call>"
    )
    parser = _parser(tokenizer, req)
    _, calls = _non_streaming(parser, req, text)
    assert len(calls) == 1
    assert json.loads(calls[0][1]) == {"file_path": "/tmp/a.py"}

    parser = _parser(tokenizer, req)
    _, calls, _ = _streaming(parser, tokenizer, req, text)
    merged = _merge(calls)
    assert len(merged) == 1
    assert json.loads(merged[0][1]) == {"file_path": "/tmp/a.py"}


def test_bare_json_arguments_without_a_closing_tag(tokenizer, req):
    # The function is not closed: the arguments are still the JSON object.
    text = '<tool_call>\n<function=Read>{"file_path": "/tmp/a.py"}'
    parser = _parser(tokenizer, req)
    _, calls = _non_streaming(parser, req, text)
    assert len(calls) == 1
    assert json.loads(calls[0][1]) == {"file_path": "/tmp/a.py"}

    parser = _parser(tokenizer, req)
    _, calls, _ = _streaming(parser, tokenizer, req, text)
    merged = _merge(calls)
    assert len(merged) == 1
    assert json.loads(merged[0][1]) == {"file_path": "/tmp/a.py"}


def test_malformed_bare_json_arguments_fall_back_to_empty(tokenizer, req):
    text = '<tool_call>\n<function=Read>{"file_path": </function>\n</tool_call>'
    parser = _parser(tokenizer, req)
    _, calls = _non_streaming(parser, req, text)
    assert len(calls) == 1
    assert json.loads(calls[0][1]) == {}

    parser = _parser(tokenizer, req)
    _, calls, _ = _streaming(parser, tokenizer, req, text)
    merged = _merge(calls)
    assert len(merged) == 1
    assert json.loads(merged[0][1]) == {}


# 2. Text held because a tag was never closed must reach the client.


def test_unmatched_tool_call_keeps_the_text_non_streaming(tokenizer, req):
    text = "Let me look at the file.\n<tool_call>\nstill writing\n"
    parser = _parser(tokenizer, req)
    content, calls = _non_streaming(parser, req, text)
    assert calls == []
    assert content == text


def test_unmatched_tool_call_keeps_the_text_streaming(tokenizer, req):
    text = "Let me look at the file.\n<tool_call>\nstill writing\n"
    parser = _parser(tokenizer, req)
    content, calls, _ = _streaming(parser, tokenizer, req, text)
    assert calls == []
    assert content == text


def test_unmatched_tag_after_a_call_keeps_the_content_consistent(tokenizer, req):
    call = (
        "<tool_call>\n<function=Read>\n<parameter=file_path>\n/tmp/a.py\n"
        "</parameter>\n</function>\n</tool_call>"
    )
    text = call + "\n<tool_call>\nand then some text\n"
    parser = _parser(tokenizer, req)
    content, calls, _ = _streaming(parser, tokenizer, req, text)
    assert len(_merge(calls)) == 1
    # The content of a response with a tool call is the text before the
    # call, in the streaming and in the non-streaming path alike.
    _, non_streaming_calls = _non_streaming(_parser(tokenizer, req), req, text)
    assert len(non_streaming_calls) == 1
    assert content == ""


def test_text_after_a_call_is_not_content(tokenizer, req):
    call = (
        "<tool_call>\n<function=Read>\n<parameter=file_path>\n/tmp/a.py\n"
        "</parameter>\n</function>\n</tool_call>"
    )
    text = call + "\nHere is the answer.\n"
    parser = _parser(tokenizer, req)
    content, calls, _ = _streaming(parser, tokenizer, req, text)
    assert len(_merge(calls)) == 1
    non_streaming_content, non_streaming_calls = _non_streaming(
        _parser(tokenizer, req), req, text
    )
    assert len(non_streaming_calls) == 1
    # The text after the call is not part of the content in either path.
    assert content == (non_streaming_content or "")


# 3. Tag shaped text that is not a real call stays in the content.


FENCED_CALL = (
    "<tool_call>\n<function=Read>\n<parameter=file_path>\n/tmp/a.py\n"
    "</parameter>\n</function>\n</tool_call>"
)


def test_tool_call_in_a_code_fence_is_content_non_streaming(tokenizer, req):
    text = f"Example:\n```\n{FENCED_CALL}\n```\nDone.\n"
    parser = _parser(tokenizer, req)
    content, calls = _non_streaming(parser, req, text)
    assert calls == []
    assert content == text


def test_tool_call_in_a_code_fence_is_content_streaming(tokenizer, req):
    text = f"Example:\n```\n{FENCED_CALL}\n```\nDone.\n"
    parser = _parser(tokenizer, req)
    content, calls, _ = _streaming(parser, tokenizer, req, text)
    assert calls == []
    assert content == text


def test_tool_call_after_a_code_fence_is_a_call(tokenizer, req):
    text = f"Example:\n```\n{FENCED_CALL}\n```\nDone.\n{FENCED_CALL}"
    parser = _parser(tokenizer, req)
    content, calls = _non_streaming(parser, req, text)
    assert len(calls) == 1
    assert json.loads(calls[0][1]) == {"file_path": "/tmp/a.py"}

    parser = _parser(tokenizer, req)
    content, calls, _ = _streaming(parser, tokenizer, req, text)
    merged = _merge(calls)
    assert len(merged) == 1
    assert json.loads(merged[0][1]) == {"file_path": "/tmp/a.py"}
    assert content == f"Example:\n```\n{FENCED_CALL}\n```\nDone.\n"


def test_bare_function_in_a_code_fence_is_content(tokenizer, req):
    text = (
        "The call format is:\n```\n"
        '<function=Read>{"file_path": "/tmp/a.py"}</function>\n'
        "```\n"
    )
    parser = _parser(tokenizer, req)
    content, calls = _non_streaming(parser, req, text)
    assert calls == []
    assert content == text


def test_inline_code_span_does_not_open_a_fence(tokenizer, req):
    # A line that starts with a backtick run but holds another backtick is an
    # inline code span, not a fence: the call after it stays a call.
    text = "```tool_call```\n" + FENCED_CALL
    parser = _parser(tokenizer, req)
    _, calls = _non_streaming(parser, req, text)
    assert len(calls) == 1
    assert json.loads(calls[0][1]) == {"file_path": "/tmp/a.py"}

    parser = _parser(tokenizer, req)
    _, calls, _ = _streaming(parser, tokenizer, req, text)
    merged = _merge(calls)
    assert len(merged) == 1
    assert json.loads(merged[0][1]) == {"file_path": "/tmp/a.py"}


def test_code_fence_inside_an_argument_value_is_kept(tokenizer, req):
    # The argument of a call may carry a code block of its own. It is no
    # documentation, so it must reach the client unchanged.
    content = "```python\nprint(1)\n```\n"
    text = _write_call(content)
    parser = _parser(tokenizer, req)
    _, calls = _non_streaming(parser, req, text)
    assert len(calls) == 1
    assert json.loads(calls[0][1])["content"] == content

    parser = _parser(tokenizer, req)
    _, calls, _ = _streaming(parser, tokenizer, req, text)
    merged = _merge(calls)
    assert len(merged) == 1
    assert json.loads(merged[0][1])["content"] == content


def test_inline_function_mention_is_content(tokenizer, req):
    text = "An inline `<function=Read></function>` is documentation."
    parser = _parser(tokenizer, req)
    content, calls = _non_streaming(parser, req, text)
    assert calls == []
    assert content == text


# 4. String arguments are only streamed up to a safe boundary.


ESCAPED_VALUE = 'say "hi" \\n not-newline \\\\ 中文 ✅ end'


def _write_call(content: str) -> str:
    return (
        "<tool_call>\n<function=write>\n"
        "<parameter=path>\n/tmp/out.txt\n</parameter>\n"
        f"<parameter=content>\n{content}\n</parameter>\n"
        "</function>\n</tool_call>"
    )


@pytest.mark.parametrize("burst", [1, 5])
def test_string_argument_is_streamed_on_safe_boundaries(tokenizer, req, burst):
    text = _write_call(ESCAPED_VALUE)
    parser = _parser(tokenizer, req)
    content, calls, fragments = _streaming(parser, tokenizer, req, text, burst)
    merged = _merge(calls)
    assert len(merged) == 1
    name, arguments = merged[0]
    assert name == "write"
    assert json.loads(arguments)["content"] == ESCAPED_VALUE

    # The non-streaming arguments are the reference for the streamed ones.
    _, non_streaming_calls = _non_streaming(_parser(tokenizer, req), req, text)
    assert arguments == non_streaming_calls[0][1]

    # No fragment may end in the middle of a JSON escape sequence, and no
    # fragment may carry half of a multi-byte character.
    accumulated = ""
    for fragment in fragments:
        accumulated += fragment
        trailing = len(accumulated) - len(accumulated.rstrip("\\"))
        assert trailing % 2 == 0, accumulated
        assert "�" not in fragment, fragment


# Cases found by review: each runs on the real tokenizer, in both paths.

XML_CALL = (
    "<tool_call>\n<function=Read>\n<parameter=file_path>\n/tmp/b.py\n"
    "</parameter>\n</function>\n</tool_call>"
)
JSON_WRAPPED = '<tool_call>{"name": "Read", "arguments": {"file_path": "/tmp/a.py"}}'


def _both_paths(tokenizer, req, text, burst):
    content, calls = _non_streaming(_parser(tokenizer, req), req, text)
    streamed_content, streamed, _ = _streaming(
        _parser(tokenizer, req), tokenizer, req, text, burst
    )
    return (content, calls), (streamed_content, _merge(streamed))


@pytest.mark.parametrize("burst", [1, 5])
def test_xml_call_after_a_bare_json_call(tokenizer, req, burst):
    text = (
        '<tool_call>\n<function=Read>{"file_path": "/tmp/a.py"}</function>\n'
        "</tool_call>\n" + XML_CALL
    )
    _, (_, calls) = _both_paths(tokenizer, req, text, burst)
    assert [json.loads(args) for _, args in calls] == [
        {"file_path": "/tmp/a.py"},
        {"file_path": "/tmp/b.py"},
    ]


@pytest.mark.parametrize("burst", [1, 5])
def test_blank_text_before_the_bare_json_object(tokenizer, req, burst):
    text = (
        '<tool_call>\n<function=Read>\n\n  {"file_path": "/tmp/a.py"}\n'
        "</function>\n</tool_call>"
    )
    (_, calls), (_, streamed) = _both_paths(tokenizer, req, text, burst)
    assert json.loads(calls[0][1]) == {"file_path": "/tmp/a.py"}
    assert streamed == calls


@pytest.mark.parametrize("burst", [1, 5])
@pytest.mark.parametrize(
    "text",
    [
        pytest.param(
            f"Format:\n```\n{JSON_WRAPPED}</tool_call>\n```\nDone.\n", id="json"
        ),
        pytest.param(
            f"Outer:\n````markdown\n```python\nx = 1\n```\n{XML_CALL}\n````\nDone.\n",
            id="long_fence",
        ),
        pytest.param("Use the tag:\n```\n<tool_call>\n```\nDone.\n", id="open_tag"),
        pytest.param(
            "Use the tags:\n```\n<tool_call>\n</tool_call>\n```\nDone.\n",
            id="empty_pair",
        ),
    ],
)
def test_fenced_tool_markup_is_text(tokenizer, req, text, burst):
    (content, calls), (streamed_content, streamed) = _both_paths(
        tokenizer, req, text, burst
    )
    assert calls == [] and streamed == []
    assert content == text and streamed_content == text


@pytest.mark.parametrize("burst", [1, 5])
@pytest.mark.parametrize(
    "fence",
    [
        "```\n<tool_call>\n```",
        "```\n<tool_call>\n</tool_call>\n```",
        "````\n```python\n" + XML_CALL + "\n````",
    ],
)
def test_call_after_fenced_tool_markup_is_a_call(tokenizer, req, fence, burst):
    text = f"Note:\n{fence}\nNow:\n{XML_CALL}"
    prefix = f"Note:\n{fence}\nNow:\n"
    (content, calls), (streamed_content, streamed) = _both_paths(
        tokenizer, req, text, burst
    )
    assert [json.loads(args) for _, args in calls] == [{"file_path": "/tmp/b.py"}]
    assert streamed == calls
    assert content == prefix and streamed_content == prefix


@pytest.mark.parametrize("burst", [1, 5])
@pytest.mark.parametrize(
    "content",
    ["```python\nprint(1)\n```\n", "```python\nprint(1)\n"],
    ids=["paired_fence", "lone_fence"],
)
def test_code_fence_in_a_bare_function_argument(tokenizer, req, content, burst):
    text = (
        "<function=write>\n<parameter=path>\n/tmp/o.py\n</parameter>\n"
        f"<parameter=content>\n{content}\n</parameter>\n</function>"
    )
    (_, calls), (_, streamed) = _both_paths(tokenizer, req, text, burst)
    assert json.loads(calls[0][1]) == {"path": "/tmp/o.py", "content": content}
    assert json.loads(streamed[0][1]) == {"path": "/tmp/o.py", "content": content}


BARE_JSON_CALL = '<tool_call>\n<function=Read>{"file_path": "/tmp/a.py"}'


@pytest.mark.parametrize("burst", [1, 5])
@pytest.mark.parametrize(
    "second",
    [XML_CALL, BARE_JSON_CALL + "\n</tool_call>"],
    ids=["xml", "bare_json"],
)
def test_call_after_a_bare_json_call_closed_by_the_wrapper_only(
    tokenizer, req, second, burst
):
    text = BARE_JSON_CALL + "\n</tool_call>\n" + second
    (_, calls), (_, streamed) = _both_paths(tokenizer, req, text, burst)
    assert len(calls) == 2
    assert streamed == calls
    assert json.loads(calls[0][1]) == {"file_path": "/tmp/a.py"}


@pytest.mark.parametrize("burst", [1, 5])
@pytest.mark.parametrize(
    "literal",
    [
        "a <parameter=x> tag",
        "close it with </function> here",
        "close it with </tool_call> here",
    ],
)
@pytest.mark.parametrize("wrapped", [True, False], ids=["wrapped", "bare_function"])
def test_bare_json_string_may_hold_tag_text(tokenizer, req, literal, wrapped, burst):
    call = f"<function=write>{json.dumps({'path': '/tmp/o.txt', 'content': literal})}"
    expected = [{"path": "/tmp/o.txt", "content": literal}]
    if wrapped:
        # A call after it must still be found.
        text = f"<tool_call>\n{call}</function>\n</tool_call>\n{XML_CALL}"
        expected.append({"file_path": "/tmp/b.py"})
    else:
        text = call + "</function>"
    (_, calls), (_, streamed) = _both_paths(tokenizer, req, text, burst)
    assert streamed == calls
    assert [json.loads(args) for _, args in calls] == expected


@pytest.mark.parametrize("burst", [1, 5])
@pytest.mark.parametrize(
    "later",
    [r'"\u4e2d.md"', '"x"', "1e5", "-1"],
    ids=["escape", "plain", "exponent", "negative"],
)
def test_bare_json_prefix_that_may_still_grow(tokenizer, req, later, burst):
    content = "close it with </function> here"
    text = f'<function=write>{{"content": "{content}", "path": {later}}}</function>'
    (_, calls), (_, streamed) = _both_paths(tokenizer, req, text, burst)
    assert streamed == calls
    assert len(calls) == 1
    assert json.loads(calls[0][1])["content"] == content


@pytest.mark.parametrize("burst", [1, 5])
@pytest.mark.parametrize("wrapped", [True, False], ids=["wrapped", "bare_function"])
def test_end_tags_on_the_closing_fence_line(tokenizer, req, wrapped, burst):
    body = (
        "<function=write>\n<parameter=path>\n/tmp/o.md\n</parameter>\n"
        "<parameter=content>\n```python\nprint(1)\n```</parameter></function>"
    )
    example = "\n```\n<function=Read>\n<parameter=file_path>\nREADME.md\n"
    example += "</parameter>\n</function>\n```"
    text = f"<tool_call>\n{body}</tool_call>{example}" if wrapped else body + example
    (_, calls), (_, streamed) = _both_paths(tokenizer, req, text, burst)
    assert [name for name, _ in calls] == ["write"]
    assert streamed == calls


@pytest.mark.parametrize("burst", [1, 5])
@pytest.mark.parametrize(
    "bad",
    ['{"file_path": "/tmp/a.py",}', "{'file_path': 'a'}", '{"file_path": '],
    ids=["trailing_comma", "single_quote", "missing_value"],
)
def test_call_after_a_malformed_bare_json_call(tokenizer, req, bad, burst):
    text = f"<tool_call>\n<function=Read>{bad}</function>\n</tool_call>\n{XML_CALL}"
    (_, calls), (_, streamed) = _both_paths(tokenizer, req, text, burst)
    assert streamed == calls
    assert [json.loads(args) for _, args in calls] == [
        {},
        {"file_path": "/tmp/b.py"},
    ]


@pytest.mark.parametrize("burst", [1, 5])
def test_function_header_text_inside_an_xml_parameter(tokenizer, req, burst):
    text = (
        "<tool_call>\n<function=write>\n<parameter=content>\n"
        'Format: <function=Read>{"file_path":\n</parameter>\n</function>\n'
        "</tool_call>\n" + XML_CALL
    )
    (_, calls), (_, streamed) = _both_paths(tokenizer, req, text, burst)
    assert streamed == calls
    assert [name for name, _ in calls] == ["write", "Read"]
    assert json.loads(calls[1][1]) == {"file_path": "/tmp/b.py"}
