# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay qwen3_coder tool calls through Chat Completions and Responses.

Each case runs non-streaming and streaming in both APIs. The streamed token
deltas are cut every 1, 7 or 1000 tokens, as with stream_interval=8 (one
token, then eight at a time), and at the extra cuts a case needs.
"""

import asyncio
import json

import pytest

from tests.entrypoints.openai.chat_completion.test_output_correctness import (
    _byte_tokenizer,
    _choices,
    _generate,
    _output,
    _serving,
    _stream,
)
from tests.entrypoints.openai.responses.test_serving_responses import (
    _make_serving_instance_with_reasoning,
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.engine.protocol import RequestResponseMetadata
from vllm.entrypoints.openai.responses.context import SimpleContext
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.parser.abstract_parser import _WrappedParser
from vllm.sampling_params import SamplingParams
from vllm.tool_parsers.qwen3coder_tool_parser import Qwen3CoderToolParser

FENCE = "`" * 3


class _Parser(_WrappedParser):
    tool_parser_cls = Qwen3CoderToolParser


@pytest.fixture(scope="module")
def tok():
    return _byte_tokenizer()


def _block(tool_name, **fields):
    args = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in fields.items())
    return f"<function={tool_name}>\n{args}</function>"


def _wrap(body):
    return f"<tool_call>\n{body}\n</tool_call>"


def _json_call(name, arguments):
    return _wrap(json.dumps({"name": name, "arguments": arguments}))


def _tool(name, params, **schema):
    properties = {p: {"type": "string"} for p in params}
    return {
        "name": name,
        "parameters": {"type": "object", "properties": properties, **schema},
    }


def _chunks(tok, text, mode):
    ids = tok.encode(text, add_special_tokens=False)
    if isinstance(mode, int):
        edges = [*range(0, len(ids), mode), len(ids)]
    elif mode[0] == "interval":
        edges = [0, *range(1, len(ids), mode[1]), len(ids)]
    else:
        # Cut at text positions (the start of each given substring).
        offsets = {len(tok.decode(ids[:i])): i for i in range(len(ids) + 1)}
        cuts = [offsets[text.index(part) + shift] for part, shift in mode[1]]
        edges = [0, *cuts, len(ids)]
    pieces = [ids[a:b] for a, b in zip(edges, edges[1:]) if b > a]
    assert "".join(tok.decode(p) for p in pieces) == text
    return [
        _output(tok.decode(p), p, "stop" if i == len(pieces) - 1 else None)
        for i, p in enumerate(pieces)
    ], ids


def _chat(tok, text, tools, mode):
    outputs, ids = _chunks(tok, text, mode)
    serving = _serving(_Parser)
    options = dict(
        model="test",
        messages=[{"role": "user", "content": "call the tool"}],
        tools=[{"type": "function", "function": t} for t in tools],
        tool_choice="auto",
    )
    full = asyncio.run(
        serving.chat_completion_full_generator(
            ChatCompletionRequest(**options),
            _generate([_output(text, ids, "stop")]),
            "test",
            "test",
            [],
            tok,
            RequestResponseMetadata(request_id="test"),
        )
    ).choices[0]
    final = [
        (c.function.name, json.loads(c.function.arguments))
        for c in full.message.tool_calls
    ]
    chunks = _stream(
        serving, ChatCompletionRequest(**options, stream=True), outputs, tok
    )
    calls: dict[int, list[str]] = {}
    for choice in _choices(chunks)[0]:
        for call in choice["delta"].get("tool_calls", []):
            entry = calls.setdefault(call["index"], ["", ""])
            function = call.get("function", {})
            entry[0] = function.get("name") or entry[0]
            entry[1] += function.get("arguments") or ""
    streamed = [(name, json.loads(args)) for name, args in calls.values()]
    return final, streamed


def _responses(tok, text, tools, mode):
    outputs, ids = _chunks(tok, text, mode)
    serving = _make_serving_instance_with_reasoning()
    serving.parser = _Parser
    serving.enable_auto_tools = True
    options = dict(
        model="test",
        input="call the tool",
        tools=[{"type": "function", **t} for t in tools],
        tool_choice="auto",
    )
    items = serving._make_response_output_items(
        ResponsesRequest(**options), _output(text, ids, "stop").outputs[0], tok, None
    )
    final = [
        (i.name, json.loads(i.arguments)) for i in items if i.type == "function_call"
    ]

    async def contexts():
        for output in outputs:
            context = SimpleContext()
            context.append_output(output)
            yield context

    async def collect():
        return [
            event
            async for event in serving._process_simple_streaming_events(
                request=ResponsesRequest(**options, stream=True),
                sampling_params=SamplingParams(max_tokens=256),
                result_generator=contexts(),
                context=SimpleContext(),
                model_name="test",
                tokenizer=tok,
                request_metadata=RequestResponseMetadata(request_id="test"),
                created_time=0,
                _increment_sequence_number_and_return=lambda event: event,
            )
        ]

    streamed = [
        (e.item.name, json.loads(e.item.arguments))
        for e in asyncio.run(collect())
        if e.type == "response.output_item.done" and e.item.type == "function_call"
    ]
    return final, streamed


WRITE = [_tool("Write", ("file_path", "content"))]
EXAMPLE_OPENER = (
    f"Opening syntax:\n{FENCE}xml\n<tool_call>\n<function=Example>\n{FENCE}\n"
    "Continue the explanation."
)
LITERAL_CLOSE = "The literal closing tag is </tool_call>."
CLOSE_FIRST = "The literal </tool_call> precedes <function=example>."
JSON_TAGS = "<function=example><parameter=content>JSON"
SIBLINGS = "I will update the files.\n" + _wrap(
    "\n".join(
        (_block("Edit", a="1"), _block("X"), _block("Write", b="2")),
    )
)
DYNAMIC_KEY = "folder\\notes"
LONG_FENCE = "`" * 4
CRLF_OPENER = EXAMPLE_OPENER.replace("\n", "\r\n")
EDIT = [_tool("Edit", ("old_string", "new_string"))]
UNCLOSED_FENCE = f"{LONG_FENCE}md\nunclosed"
TAIL_OPENER = (
    f"{LONG_FENCE}md\n{FENCE}xml\n<tool_call>\n<function=Example>\n"
    f"{FENCE}\n{LONG_FENCE}"
)
INLINE_TAIL_OPENER = TAIL_OPENER.replace("md\n", "md\nSyntax: <parameter=x>\n", 1)
# Example calls left unfinished in a value that </parameter> ends.
OPEN_PARAMETER_EXAMPLE = (
    f"{LONG_FENCE}md\n{FENCE}xml\n<tool_call>\n<function=Example>\n"
    f"<parameter=body>\n{FENCE}\n{LONG_FENCE}"
)
INLINE_TAG_IN_EXAMPLE = (
    f"{FENCE}xml\n<tool_call>\n<function=Example>\nUse <parameter=x> here\n{FENCE}"
)
UNFENCED_EXAMPLE = "Example:\n<tool_call>\n<function=Example>\n<parameter=a>\nv"
LITERAL_THEN_TAG = "<tool_call><parameter=new_string>"

CASES: dict[str, tuple[str, list, list, list]] = {
    # P1-1: an example opener in a fence does not pair with the outer close.
    "example_opener": (
        _wrap(_block("Write", file_path="doc.md", content=EXAMPLE_OPENER)),
        WRITE,
        [("Write", {"file_path": "doc.md", "content": EXAMPLE_OPENER})],
        [],
    ),
    # P1-2: a literal </tool_call> in a JSON call string.
    "json_literal_close": (
        _json_call("Write", {"file_path": "a", "content": LITERAL_CLOSE}),
        WRITE,
        [("Write", {"file_path": "a", "content": LITERAL_CLOSE})],
        [],
    ),
    "json_literal_close_first": (
        _json_call("Write", {"file_path": "a", "content": CLOSE_FIRST})
        + "\n"
        + _json_call("Write", {"file_path": "b", "content": "plain"}),
        WRITE,
        [
            ("Write", {"file_path": "a", "content": CLOSE_FIRST}),
            ("Write", {"file_path": "b", "content": "plain"}),
        ],
        [],
    ),
    # P1-3: an XML call, then a JSON call in the same delta.
    "xml_then_json": (
        _wrap(_block("Write", file_path="a", content="XML"))
        + "\n"
        + _json_call("Write", {"file_path": "b", "content": JSON_TAGS}),
        WRITE,
        [
            ("Write", {"file_path": "a", "content": "XML"}),
            ("Write", {"file_path": "b", "content": JSON_TAGS}),
        ],
        [("interval", 80)],
    ),
    # P1-4: the next sibling header is split when the undeclared X is seen.
    "sibling_after_undeclared": (
        SIBLINGS,
        [_tool("Edit", ("a",)), _tool("Write", ("b",))],
        [("Edit", {"a": "1"}), ("Write", {"b": "2"})],
        [("at", [("<function=X>", 11), ("<function=Write>", 9)])],
    ),
    # An example opener in a fence, with CRLF line ends.
    "crlf_example_opener": (
        _wrap(_block("Write", file_path="doc.md", content=CRLF_OPENER)),
        WRITE,
        [("Write", {"file_path": "doc.md", "content": CRLF_OPENER})],
        [],
    ),
    # A rejected JSON call does not hold back the next valid one.
    "json_rejected_between": (
        _json_call("Write", {"file_path": "a", "content": "1"})
        + "\n"
        + _json_call("X", {"value": "2"})
        + "\n"
        + _json_call("Write", {"file_path": "b", "content": "3"}),
        WRITE,
        [
            ("Write", {"file_path": "a", "content": "1"}),
            ("Write", {"file_path": "b", "content": "3"}),
        ],
        [],
    ),
    # </tool_call> closes an XML call missing </function>; a JSON call follows.
    "xml_wrapper_close_then_json": (
        "<tool_call>\n<function=Write>\n<parameter=file_path>\na\n</parameter>\n"
        "<parameter=content>\nXML\n</parameter>\n</tool_call>\n"
        + _json_call("Write", {"file_path": "b", "content": "JSON"}),
        WRITE,
        [
            ("Write", {"file_path": "a", "content": "XML"}),
            ("Write", {"file_path": "b", "content": "JSON"}),
        ],
        [],
    ),
    # A fence left open in one argument does not hold an example in the next.
    "fence_in_previous_argument": (
        _wrap(_block("Edit", old_string=UNCLOSED_FENCE, new_string=EXAMPLE_OPENER)),
        EDIT,
        [("Edit", {"old_string": UNCLOSED_FENCE, "new_string": EXAMPLE_OPENER})],
        [],
    ),
    # An example opener whose fence closes right before </parameter>.
    "opener_before_parameter_close": (
        "<tool_call>\n<function=Write>\n<parameter=file_path>\na\n</parameter>\n"
        f"<parameter=content>\n{TAIL_OPENER}</parameter>\n</function>\n</tool_call>",
        WRITE,
        [("Write", {"file_path": "a", "content": TAIL_OPENER})],
        [],
    ),
    # The same with a parameter tag in a line of text before the example.
    "inline_tag_opener_before_parameter_close": (
        "<tool_call>\n<function=Write>\n<parameter=file_path>\na\n</parameter>\n"
        f"<parameter=content>\n{INLINE_TAIL_OPENER}</parameter>\n</function>\n"
        "</tool_call>",
        WRITE,
        [("Write", {"file_path": "a", "content": INLINE_TAIL_OPENER})],
        [],
    ),
    # An unfinished example with a parameter tag of its own, or one in a line
    # of text, or with no fence, ends with the value that holds it.
    "open_parameter_in_example": (
        "<tool_call>\n<function=Write>\n<parameter=file_path>\na\n</parameter>\n"
        f"<parameter=content>\n{OPEN_PARAMETER_EXAMPLE}</parameter>\n</function>\n"
        "</tool_call>",
        WRITE,
        [("Write", {"file_path": "a", "content": OPEN_PARAMETER_EXAMPLE})],
        [],
    ),
    "inline_tag_in_example": (
        "<tool_call>\n<function=Write>\n<parameter=file_path>\na\n</parameter>\n"
        f"<parameter=content>\n{INLINE_TAG_IN_EXAMPLE}</parameter>\n</function>\n"
        "</tool_call>",
        WRITE,
        [("Write", {"file_path": "a", "content": INLINE_TAG_IN_EXAMPLE})],
        [],
    ),
    "unfenced_example": (
        _wrap(_block("Write", file_path="a", content=UNFENCED_EXAMPLE)),
        WRITE,
        [("Write", {"file_path": "a", "content": UNFENCED_EXAMPLE})],
        [],
    ),
    # The same in Edit.old_string does not take the new_string after it.
    "example_in_old_string": (
        "<tool_call>\n<function=Edit>\n"
        f"<parameter=old_string>\n{OPEN_PARAMETER_EXAMPLE}</parameter>\n"
        "<parameter=new_string>\nnew\n</parameter>\n</function>\n</tool_call>",
        EDIT,
        [("Edit", {"old_string": OPEN_PARAMETER_EXAMPLE, "new_string": "new"})],
        [],
    ),
    # A parameter tag right after a literal <tool_call> in a line is text.
    "parameter_tag_after_literal_opener": (
        _wrap(_block("Edit", old_string=LITERAL_THEN_TAG, new_string="next")),
        EDIT,
        [("Edit", {"old_string": LITERAL_THEN_TAG, "new_string": "next"})],
        [],
    ),
    # </tool_call> ends the text of an XML call missing </function>.
    "xml_wrapper_close_at_end": (
        "<tool_call>\n<function=Write>\n<parameter=file_path>\na\n</parameter>\n"
        "<parameter=content>\nXML\n</parameter>\n</tool_call>",
        WRITE,
        [("Write", {"file_path": "a", "content": "XML"})],
        [],
    ),
    # P1-5: a dynamic key takes the additionalProperties type.
    "additional_integer": (
        _wrap(_block("SetFields", name="report", count="42")),
        [_tool("SetFields", ("name",), additionalProperties={"type": "integer"})],
        [("SetFields", {"name": "report", "count": 42})],
        [],
    ),
    # P1-5: a dynamic key name is JSON escaped in the stream.
    "dynamic_key_escape": (
        _wrap(_block("SetFields", name="report", **{DYNAMIC_KEY: "blue"}, tail="end")),
        [_tool("SetFields", ("name", "tail"), additionalProperties={"type": "string"})],
        [("SetFields", {"name": "report", DYNAMIC_KEY: "blue", "tail": "end"})],
        [("at", [("report", 0), ("end", 0)])],
    ),
}

MODES = [1, 7, 1000, ("interval", 8)]
# Responses streaming puts the undeclared X text, which arrives with the tail
# of the Edit arguments, before that tail and fails on a call item without a
# name. That ordering is in the Responses event code, not in this parser.
RESPONSES_TEXT_ORDER = {
    ("sibling_after_undeclared", "7"),
    ("sibling_after_undeclared", "interval-8"),
}


def _mode_id(mode):
    if isinstance(mode, int):
        return str(mode)
    return f"interval-{mode[1]}" if mode[0] == "interval" else "split"


@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize(
    "case, mode",
    [(name, mode) for name, case in CASES.items() for mode in MODES + case[3]],
    ids=lambda value: value if isinstance(value, str) else _mode_id(value),
)
def test_api_replay(tok, api, case, mode):
    if api == "responses" and (case, _mode_id(mode)) in RESPONSES_TEXT_ORDER:
        pytest.xfail("Responses text before the previous call's argument tail")
    text, tools, expected, _ = CASES[case]
    api = _chat if api == "chat" else _responses
    final, streamed = api(tok, text, tools, mode)
    assert final == expected
    assert streamed == expected
