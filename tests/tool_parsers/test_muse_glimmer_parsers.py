# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Glimmer reasoning and tool parsers, driven like the server does."""

import json

import pytest
import regex as re

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.parser.abstract_parser import _WrappedParser
from vllm.reasoning import ReasoningParserManager
from vllm.tool_parsers import ToolParser, ToolParserManager

pytestmark = pytest.mark.cpu_test

MARKERS = ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"]


class CharTokenizer:
    """One token per channel marker and one per remaining character."""

    def get_vocab(self):
        return {marker: index for index, marker in enumerate(MARKERS)}

    def encode(self, text):
        return [
            MARKERS.index(piece) if piece in MARKERS else ord(piece) + len(MARKERS)
            for piece in re.findall(r"<\|(?:start|message|eom|eot)\|>|.", text, re.S)
        ]

    def decode(self, ids):
        return "".join(
            MARKERS[i] if i < len(MARKERS) else chr(i - len(MARKERS)) for i in ids
        )


TOKENIZER = CharTokenizer()
PROMPT = (
    "<|start|>system<|message|>Use <atem:function_calls>\nto=example\n<|eot|>"
    "<|start|>user<|message|>Hi<|eot|><|start|>assistant"
)


def tool(name, **properties):
    return {
        "type": "function",
        "function": {
            "name": name,
            "parameters": {"type": "object", "properties": properties},
        },
    }


TOOLS = [
    tool(
        "get_weather",
        city={"type": "string"},
        days={"type": "integer"},
        options={"anyOf": [{"$ref": "#/$defs/Options"}, {"type": "null"}]},
    )
]


def request(tools=TOOLS, tool_choice="auto"):
    kwargs = {"tools": tools, "tool_choice": tool_choice} if tools else {}
    return ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "Hi"}], **kwargs
    )


def call(name="get_weather", **arguments):
    parameters = "".join(
        f'<atem:parameter name="{key}">{value}</atem:parameter>\n'
        for key, value in arguments.items()
    )
    return (
        f'<atem:function_calls>\n<atem:invoke name="{name}">\n{parameters}'
        "</atem:invoke>\n</atem:function_calls>"
    )


class Parser(_WrappedParser):
    reasoning_parser_cls = ReasoningParserManager.get_reasoning_parser("muse_glimmer")
    tool_parser_cls = ToolParserManager.get_tool_parser("muse_glimmer")


def parse(text, req):
    """Return reasoning, content and calls of the non-streaming path."""
    parser = Parser(TOKENIZER, req.tools)
    reasoning, content = parser.extract_reasoning(text, req)
    if not req.tools or req.tool_choice == "none":
        return reasoning, content, []
    info = parser._tool_parser.extract_tool_calls(content or "", req)
    if not info.tools_called:
        # The server then answers with the text it gave to the tool parser.
        return reasoning, content, []
    calls = [
        (c.function.name, json.loads(c.function.arguments)) for c in info.tool_calls
    ]
    return reasoning, info.content, calls


def stream(text, req, size):
    parser = Parser(TOKENIZER, req.tools)
    ids = TOKENIZER.encode(text)
    prompt = TOKENIZER.encode(PROMPT)
    reasoning = content = ""
    calls: list[tuple[str, dict]] = []
    for start in range(0, len(ids), size):
        delta_ids = ids[start : start + size]
        delta = parser.parse_delta(
            TOKENIZER.decode(delta_ids),
            delta_ids,
            req,
            prompt_token_ids=prompt,
            finished=start + size >= len(ids),
        )
        if delta is None:
            continue
        reasoning += delta.reasoning or ""
        content += delta.content or ""
        for item in delta.tool_calls:
            assert item.index == len(calls)
            calls.append((item.function.name, json.loads(item.function.arguments)))
    return reasoning or None, content or None, calls


SELF = " to=self<|message|>"
NEXT = "<|start|>assistant "
CASES = {
    "answer": (
        f"{SELF}Think.<|eom|>{NEXT}to=user<|message|>Hello<|eot|>",
        ("Think.", "Hello", []),
    ),
    "no_reasoning": (" to=user<|message|>Hello", (None, "Hello", [])),
    "reasoning_cut": (f"{SELF}I want to", ("I want to", None, [])),
    "answer_cut": (" to=user<|message|>I want to", (None, "I want to", [])),
    "angle_bracket": (" to=user<|message|>a <", (None, "a <", [])),
    "unframed": ("Hello to you", (None, "Hello to you", [])),
    "tool": (
        f"{SELF}Think.<|eom|>{NEXT}to=get_weather<|message|>"
        + call(city="02139", days="3", options='{"unit": "C"}')
        + "<|eot|>",
        (
            "Think.",
            None,
            [("get_weather", {"city": "02139", "days": 3, "options": {"unit": "C"}})],
        ),
    ),
    # Numeric text stays text for a string parameter.
    "numeric_string": (
        " to=get_weather<|message|>" + call(city="12345"),
        (None, None, [("get_weather", {"city": "12345"})]),
    ),
    "commentary_and_parallel_calls": (
        f"{SELF}A<|eom|>{NEXT}to=commentary<|message|>Checking.<|eom|>"
        f"{NEXT}to=get_weather<|message|>{call(city='Rome')}<|eom|>"
        f"{NEXT}to=self<|message|>B<|eom|>"
        f"{NEXT}to=get_weather<|message|>{call(city='Oslo')}<|eot|>",
        (
            "A\nB",
            "Checking.",
            [("get_weather", {"city": "Rome"}), ("get_weather", {"city": "Oslo"})],
        ),
    ),
    # The model can switch channels without <|eom|>.
    "missing_eom": (
        f"{SELF}Think. to=get_weather<|message|>{call()}<|eot|>",
        ("Think. ", None, [("get_weather", {})]),
    ),
    # A header can follow a word directly, whatever the split.
    "header_after_word": (
        f"{SELF}OKto=user<|message|>yes<|eot|>",
        ("OK", "yes", []),
    ),
    "reasoning_cut_after_call": (
        f"{SELF}A<|eom|>{NEXT}to=get_weather<|message|>{call()}<|eom|>"
        f"{NEXT}to=self<|message|>I want to",
        ("A\nI want to", None, [("get_weather", {})]),
    ),
    # Quoted markup is not a call.
    "quoted_markup": (
        f"{SELF}Use {call(city='Rome')}<|eom|>{NEXT}to=user<|message|>Done<|eot|>",
        (f"Use {call(city='Rome')}", "Done", []),
    ),
    "namespace_suffix": (
        " to=get_weather.get_weather<|message|>" + call("get_weather.get_weather"),
        (None, None, [("get_weather", {})]),
    ),
    "call_cut": (
        f"{SELF}A<|eom|>{NEXT}to=get_weather<|message|>" + call(city="Rome")[:70],
        ("A", None, []),
    ),
    "call_cut_after_commentary": (
        f" to=commentary<|message|>Checking.<|eom|>{NEXT}to=get_weather<|message|>"
        + call(city="Rome")[:70],
        (None, "Checking.", []),
    ),
}


@pytest.mark.parametrize("name", CASES)
def test_non_streaming(name):
    text, expected = CASES[name]
    assert parse(text, request()) == expected


@pytest.mark.parametrize("size", [1, 2, 3, 7, 16, 1000])
@pytest.mark.parametrize("name", CASES)
def test_streaming_matches(name, size):
    text, expected = CASES[name]
    assert stream(text, request(), size) == expected


@pytest.mark.parametrize(
    "req", [request(tools=None), request(tool_choice="none")], ids=["no_tools", "none"]
)
@pytest.mark.parametrize("size", [1, 5, 1000])
def test_disallowed_call_is_content(req, size):
    text = f"{SELF}A<|eom|>{NEXT}to=get_weather<|message|>{call(city='Rome')}<|eot|>"
    expected: tuple = ("A", call(city="Rome"), [])
    assert parse(text, req) == expected
    assert stream(text, req, size) == expected


NAMED = {"type": "function", "name": "get_weather"}


def parse_responses(content, tool_choice, constrain=False, **kwargs):
    recipient = "get_weather" if content.startswith("<") else "user"
    req = ResponsesRequest(
        model="m",
        input="Hi",
        tools=[{"type": "function", **TOOLS[0]["function"]}],
        tool_choice=tool_choice,
        **kwargs,
    )
    parser = Parser(TOKENIZER, req.tools)
    req = parser.adjust_request(req)
    if constrain:
        # Some parsers without JSON calls still get the base class constraint.
        req = ToolParser.adjust_request(parser._tool_parser, req)
    text = f" to={recipient}<|message|>{content}<|eot|>"
    _, content = parser.extract_reasoning(text, req)
    calls, rest = parser._parse_tool_calls(
        req, content, True, text, TOKENIZER.encode(text)
    )
    return [(c.name, json.loads(c.arguments)) for c in calls], rest


ANSWER_FORMAT = {"type": "json_schema", "name": "answer", "schema": {"type": "object"}}


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"text": {"format": {"type": "text"}}},
        {"text": {"format": ANSWER_FORMAT}},
        {"structured_outputs": {"regex": "YES|NO"}},
    ],
)
@pytest.mark.parametrize("tool_choice", ["required", NAMED])
def test_responses_forced_choice_reads_native_calls(tool_choice, kwargs):
    expected = ([("get_weather", {"city": "Rome"})], None)
    assert parse_responses(call(city="Rome"), tool_choice, **kwargs) == expected


@pytest.mark.parametrize(
    "tool_choice,content",
    [
        ("required", '[{"name": "get_weather", "parameters": {"city": "Rome"}}]'),
        (NAMED, '{"city": "Rome"}'),
    ],
)
def test_responses_forced_choice_reads_json_only_when_constrained(tool_choice, content):
    expected = ([("get_weather", {"city": "Rome"})], None)
    assert parse_responses(content, tool_choice, constrain=True) == expected
    assert parse_responses(content, tool_choice) == ([], content)


@pytest.mark.parametrize("size", [1, 4, 1000])
def test_referenced_types_decide_the_conversion(size):
    weather = tool(
        "get_weather",
        city={"$ref": "#/$defs/City"},
        zone={"anyOf": [{"$ref": "#/$defs/Zone"}, {"type": "null"}]},
        code={"$ref": "#/properties/city"},
        extra={"$ref": "https://example.com/schema"},
        anything=True,
        number={},
    )
    weather["function"]["parameters"]["$defs"] = {
        "City": {"type": "string"},
        "Zone": {"enum": ["1", "2"]},
    }
    text = " to=get_weather<|message|>" + call(
        city="02139", zone="2", code="7", extra="3", anything="4", number="NaN"
    )
    arguments = {"city": "02139", "zone": "2", "code": "7", "extra": 3, "anything": 4}
    arguments["number"] = "NaN"
    expected = (None, None, [("get_weather", arguments)])
    assert parse(text, request([weather])) == expected
    assert stream(text, request([weather]), size) == expected


CITY = {"city": {"$ref": "#/$defs/City"}}


@pytest.mark.parametrize(
    "args,own",
    [
        ({"properties": CITY}, {}),
        ({"properties": {"days": {"type": "integer"}}}, {"properties": CITY}),
        (True, {"properties": CITY}),
        ({"properties": CITY}, {"properties": {"city": {"description": "A code"}}}),
    ],
)
def test_parameters_defined_by_reference_keep_their_types(args, own):
    weather = tool("get_weather")
    weather["function"]["parameters"] = {
        "type": "object",
        "$ref": "#/$defs/Args",
        "$defs": {"Args": args, "City": {"type": "string"}},
        **own,
    }
    text = " to=get_weather<|message|>" + call(city="02139")
    expected = (None, None, [("get_weather", {"city": "02139"})])
    assert parse(text, request([weather])) == expected


def test_ambiguous_tool_suffix_is_kept():
    tools = [tool("weather"), tool("weather.now")]
    text = " to=weather.later<|message|>" + call("weather.later")
    assert parse(text, request(tools)) == (None, None, [("weather.later", {})])


@pytest.mark.parametrize(
    "tool_choice",
    ["auto", "required", {"type": "function", "function": {"name": "get_weather"}}],
)
def test_requests_keep_markers_without_json_grammar(tool_choice):
    req = request(tool_choice=tool_choice)
    parser = Parser(TOKENIZER, req.tools)
    req = parser._tool_parser.adjust_request(
        parser._reasoning_parser.adjust_request(req)
    )
    assert req.skip_special_tokens is False
    assert req.structured_outputs is None


def test_structured_output_starts_at_the_answer():
    parser = Parser.reasoning_parser_cls(TOKENIZER)
    prompt = TOKENIZER.encode(PROMPT)
    assert not parser.is_reasoning_end(prompt)
    ids = list(prompt)
    ends = []
    text = (
        f"{SELF}A<|eom|>{NEXT}to=commentary<|message|>B<|eom|>{NEXT}to=user<|message|>"
    )
    for token in TOKENIZER.encode(text + "{}"):
        ids.append(token)
        if parser.is_reasoning_end_streaming(ids, [token]):
            ends.append(len(ids) - len(prompt))
    assert ends == [len(TOKENIZER.encode(text))]
    assert parser.is_reasoning_end_streaming(ids, ids[-8:])
    assert parser.is_reasoning_end(ids)


def test_reasoning_token_count():
    parser = Parser.reasoning_parser_cls(TOKENIZER)
    text = f"{SELF}abc<|eom|>{NEXT}to=user<|message|>defg<|eot|>"
    assert parser.count_reasoning_tokens(TOKENIZER.encode(text)) == 3
