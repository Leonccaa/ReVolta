# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""tool_choice="required" and named tools in the models' own call formats."""

import json
from dataclasses import dataclass, replace

import pytest
import regex as re
import xgrammar as xgr
from openai.types.responses import ResponseOutputMessage, WebSearchPreviewTool

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.parser.abstract_parser import _WrappedParser
from vllm.reasoning import ReasoningParserManager
from vllm.tool_parsers import ToolParserManager

pytestmark = pytest.mark.cpu_test


@dataclass
class Format:
    tool_parser: str
    reasoning_parser: str
    markers: list[str]
    call: str
    argument: str
    separator: str = ""
    block: str = "{}"
    prompt: str = "<think>"
    reasoning: str = "Hm.</think>"
    constrains_reasoning: bool = False

    def render(self, *calls):
        return self.block.format(
            self.separator.join(
                self.call.format(
                    name=name,
                    arguments="".join(
                        self.argument.format(
                            key=key,
                            value=value
                            if isinstance(value, str)
                            else json.dumps(value),
                        )
                        for key, value in arguments.items()
                    ),
                )
                for name, arguments in calls
            )
        )


THINK = ["<think>", "</think>"]
QWEN = Format(
    "qwen3_coder",
    "qwen3",
    [*THINK, "<tool_call>", "</tool_call>"],
    "<tool_call>\n<function={name}>\n{arguments}\n</function>\n</tool_call>",
    "<parameter={key}>\n{value}\n</parameter>",
    separator="\n",
)
FORMATS = {
    "glm47": Format(
        "glm47",
        "glm45",
        [*THINK, "<tool_call>", "</tool_call>"],
        "<tool_call>{name}{arguments}</tool_call>",
        "<arg_key>{key}</arg_key><arg_value>{value}</arg_value>",
    ),
    "hy_v4": Format(
        "hy_v4",
        "hy_v4",
        [
            *THINK,
            *("<tool_calls>", "</tool_calls>", "<tool_call>", "</tool_call>"),
            *("<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"),
        ],
        "<tool_call>{name}{arguments}</tool_call>",
        "<arg_key>{key}</arg_key><arg_value>{value}</arg_value>",
        block="<tool_calls>{}</tool_calls>",
    ),
    "qwen3_coder": QWEN,
    "qwen4": replace(QWEN, tool_parser="qwen4", reasoning_parser="qwen4"),
    "muse_glimmer": Format(
        "muse_glimmer",
        "muse_glimmer",
        ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"],
        ' to={name}<|message|><atem:function_calls>\n<atem:invoke name="{name}">\n'
        "{arguments}</atem:invoke>\n</atem:function_calls>",
        '<atem:parameter name="{key}">{value}</atem:parameter>\n',
        separator="<|eom|><|start|>assistant",
        prompt="<|start|>assistant",
        reasoning=" to=self<|message|>Hm.<|eom|><|start|>assistant",
        constrains_reasoning=True,
    ),
}


class CharTokenizer:
    """One token per marker, one per ASCII character, and an EOS token."""

    all_special_ids: list[int] = []
    is_fast = False

    def __init__(self, markers):
        self.tokens = [*markers, *map(chr, range(128)), "<eos>"]
        self.eos_token_id = len(self.tokens) - 1
        self.pattern = re.compile("|".join(map(re.escape, markers)) + "|.", re.S)

    def get_vocab(self):
        return {token: index for index, token in enumerate(self.tokens)}

    def encode(self, text, **kwargs):
        vocab = self.get_vocab()
        return [vocab[piece] for piece in self.pattern.findall(text)]

    def decode(self, ids, **kwargs):
        return "".join(self.tokens[i] for i in ids)

    def get_added_vocab(self):
        return {}

    def convert_ids_to_tokens(self, ids, **kwargs):
        return [self.tokens[i] for i in ids]

    def convert_tokens_to_string(self, tokens):
        return "".join(tokens)


WEATHER = {
    "type": "object",
    "properties": {
        "city": {"type": "string"},
        "days": {"type": "integer"},
        "unit": {"type": "string", "enum": ["C", "F"]},
    },
    "required": ["city"],
}
TOOLS = {
    "get_weather": WEATHER,
    "get_weather_map": {"type": "object", "properties": {"zoom": {"type": "number"}}},
}
ROME = ("get_weather", {"city": "Rome"})
FULL = ("get_weather", {"city": "a < b\n</tool", "days": 3, "unit": "C"})
MAP = ("get_weather_map", {"zoom": 1.5})
NO_ARGUMENTS: tuple[str, dict] = ("get_weather_map", {})


def make_request(api, choice, tools=TOOLS, **kwargs):
    named = choice not in ("auto", "required")
    functions = [{"name": n, "parameters": p} for n, p in tools.items()]
    if api == "chat":
        return ChatCompletionRequest(
            model="m",
            messages=[{"role": "user", "content": "Hi"}],
            tools=[{"type": "function", "function": f} for f in functions],
            tool_choice={"type": "function", "function": {"name": choice}}
            if named
            else choice,
            **kwargs,
        )
    return ResponsesRequest(
        model="m",
        input="Hi",
        tools=[{"type": "function", **f} for f in functions],
        tool_choice={"type": "function", "name": choice} if named else choice,
        **kwargs,
    )


class Model:
    """The parsers and the grammar of one request, wired like the server does."""

    def __init__(self, format_name, request):
        self.format = FORMATS[format_name]
        self.tokenizer = CharTokenizer(self.format.markers)

        class Parser(_WrappedParser):
            reasoning_parser_cls = ReasoningParserManager.get_reasoning_parser(
                self.format.reasoning_parser
            )
            tool_parser_cls = ToolParserManager.get_tool_parser(self.format.tool_parser)

        self.parser_cls = Parser
        self.request = self.new_parser(request).adjust_request(request)
        params = self.request.to_sampling_params(100, {}).structured_outputs
        self.tag = params and params.structural_tag
        if self.tag:
            info = xgr.TokenizerInfo(
                self.tokenizer.tokens, stop_token_ids=[self.tokenizer.eos_token_id]
            )
            self.grammar = xgr.GrammarCompiler(info).compile_structural_tag(self.tag)

    def new_parser(self, request):
        return self.parser_cls(
            self.tokenizer,
            request.tools,
            chat_template_kwargs={"enable_thinking": True, "reasoning_effort": "high"},
        )

    def accepts(self, text_or_ids):
        ids = text_or_ids
        if isinstance(ids, str):
            ids = self.tokenizer.encode(ids)
        matcher = xgr.GrammarMatcher(self.grammar)
        return all(map(matcher.accept_token, [*ids, self.tokenizer.eos_token_id]))

    def stream(self, text, size):
        parser = self.new_parser(self.request)
        ids = self.tokenizer.encode(text)
        content = ""
        calls: list[list[str]] = []
        for start in range(0, len(ids), size):
            delta_ids = ids[start : start + size]
            delta = parser.parse_delta(
                self.tokenizer.decode(delta_ids),
                delta_ids,
                self.request,
                prompt_token_ids=self.tokenizer.encode(self.format.prompt),
                finished=start + size >= len(ids),
            )
            content += delta and delta.content or ""
            for item in delta.tool_calls if delta else []:
                if item.function.name:
                    calls.append([item.function.name, ""])
                calls[item.index][1] += item.function.arguments or ""
        return content, [(name, json.loads(arguments)) for name, arguments in calls]


@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize("name", FORMATS)
def test_required(name, api):
    model = Model(name, make_request(api, "required"))
    render = model.format.render
    for calls in ([ROME], [FULL], [MAP], [ROME, MAP], [NO_ARGUMENTS]):
        assert model.accepts(render(*calls)), calls
    for rejected in (
        "It is sunny.",
        "",
        "It is sunny." + render(ROME),
        render(("get_time", {})),
        render(("get_weather", {})),
        render(("get_weather", {"city": "Rome", "days": "three"})),
        render(("get_weather", {"city": "Rome", "unit": "K"})),
        render(("get_weather", {"city": "Rome", "zoom": 1})),
        render(ROME)[:-1],
    ):
        assert not model.accepts(rejected), rejected


@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize("name", FORMATS)
def test_named(name, api):
    model = Model(name, make_request(api, "get_weather"))
    render = model.format.render
    assert model.accepts(render(ROME))
    assert not model.accepts(render(MAP))
    assert not model.accepts(render(ROME, ROME))


@pytest.mark.parametrize("name", FORMATS)
def test_parallel_calls_can_be_disabled(name):
    request = make_request("chat", "required", parallel_tool_calls=False)
    model = Model(name, request)
    assert model.accepts(model.format.render(ROME))
    assert not model.accepts(model.format.render(ROME, MAP))


@pytest.mark.parametrize("size", [1, 7, 1000])
@pytest.mark.parametrize("name", FORMATS)
def test_accepted_output_is_parsed_as_calls(name, size):
    model = Model(name, make_request("chat", "required"))
    calls = [FULL, NO_ARGUMENTS, MAP]
    text = model.format.reasoning + model.format.render(*calls)
    assert model.stream(text, size) == ("", calls)


@pytest.mark.parametrize("name", FORMATS)
def test_numbers_can_be_written_with_trailing_zeros(name):
    model = Model(name, make_request("chat", "required"))
    text = model.format.render(("get_weather_map", {"zoom": "19.90"}))
    assert model.accepts(text)
    calls = [("get_weather_map", {"zoom": 19.9})]
    assert model.stream(model.format.reasoning + text, 1) == ("", calls)


@pytest.mark.parametrize("name", FORMATS)
def test_auto_is_not_constrained(name):
    assert Model(name, make_request("chat", "auto")).tag is None
    assert Model(name, make_request("responses", "auto")).tag is None


@pytest.mark.parametrize("name", FORMATS)
def test_answer_format_does_not_apply_to_a_forced_call(name):
    schema = {"name": "answer", "schema": {"type": "object"}}
    chat = make_request(
        "chat",
        "required",
        response_format={"type": "json_schema", "json_schema": schema},
    )
    responses = make_request(
        "responses", "required", text={"format": {"type": "json_schema", **schema}}
    )
    assert Model(name, chat).tag == Model(name, responses).tag is not None


@pytest.mark.parametrize("name", FORMATS)
def test_schemas_without_plain_properties(name):
    tools = {
        "no_parameters": None,
        "reference": {"$ref": "#/$defs/A", "$defs": {"A": WEATHER}},
        "closed": {"type": "object", "additionalProperties": False},
        "mapping": {"type": "object", "additionalProperties": {"type": "string"}},
        "lookahead": {
            "type": "object",
            "properties": {"code": {"type": "string", "pattern": "(?=a)b"}},
        },
    }
    model = Model(name, make_request("chat", "required", tools))
    for call in [
        ("reference", {"city": "Rome"}),
        ("mapping", {"any": "x"}),
        ("lookahead", {"code": "x"}),
    ]:
        assert model.accepts(model.format.render(call)), call
    for call in [
        ("other", {}),
        ("reference_two", {"city": "Rome"}),
        ("no_parameters", {"city": "Rome"}),
        ("closed", {"city": "Rome"}),
    ]:
        assert not model.accepts(model.format.render(call)), call


@pytest.mark.parametrize("name", FORMATS)
def test_additional_properties_keep_the_declared_ones(name):
    model = Model(
        name,
        make_request(
            "chat",
            "required",
            {
                "f": {
                    "type": "object",
                    "properties": {"x": {"type": "integer"}},
                    "required": ["x"],
                    "additionalProperties": True,
                }
            },
        ),
    )
    assert model.accepts(model.format.render(("f", {"x": 1})))
    assert model.accepts(model.format.render(("f", {"x": 1, "y": "z"})))
    assert not model.accepts(model.format.render(("f", {})))
    assert not model.accepts(model.format.render(("f", {"x": "one"})))


@pytest.mark.parametrize("name", FORMATS)
def test_referenced_types(name):
    parameters = {
        "type": "object",
        "properties": {"count": {"$ref": "#/$defs/N"}, "place": {"$ref": "#/$defs/P"}},
        "required": ["count", "place"],
        "$defs": {
            "N": {"type": "integer"},
            "P": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    }
    model = Model(name, make_request("chat", "required", {"f": parameters}))
    text = model.format.render(("f", {"count": 42, "place": '{"city": "Rome"}'}))
    assert model.accepts(text)
    assert not model.accepts(text.replace("42", "many"))
    calls = [("f", {"count": 42, "place": {"city": "Rome"}})]
    for size in (1, 1000):
        assert model.stream(model.format.reasoning + text, size) == ("", calls)


DEFS = {
    "F": {
        "type": "object",
        "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
        "required": ["city"],
    },
    "Id": {"type": ["integer", "string"]},
    "AnyId": {"anyOf": [{"type": "integer"}, {"type": "string"}]},
    "Name": {"type": "string"},
    "Unit": {"type": "string", "enum": ["C", "F"]},
    "Priority": {"type": "integer", "enum": [1, 2]},
    "Point": {"type": "object", "properties": {"x": {"type": "integer"}}},
}


@pytest.mark.parametrize("name", FORMATS)
@pytest.mark.parametrize(
    "extra, valid, invalid",
    [
        ({}, {"city": "Rome", "days": 3}, {"days": 3}),
        ({"required": ["days"]}, {"city": "Rome", "days": 3}, {"city": "Rome"}),
        (
            {"properties": {"unit": {"type": "string"}}, "required": ["unit"]},
            {"city": "Rome", "unit": "C"},
            {"unit": "C"},
        ),
    ],
)
def test_reference_at_the_top_level(name, extra, valid, invalid):
    schema = {"$ref": "#/$defs/F", "$defs": DEFS, **extra}
    model = Model(name, make_request("chat", "required", {"f": schema}))
    text = model.format.render(("f", valid))
    assert model.accepts(text)
    assert not model.accepts(model.format.render(("f", invalid)))
    for size in (1, 1000):
        stream = model.stream(model.format.reasoning + text, size)
        assert stream == ("", [("f", valid)])


@pytest.mark.parametrize("name", FORMATS)
@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize(
    "target, local, valid, invalid",
    [
        ("Id", {"type": "string"}, "00123", None),
        ("AnyId", {"type": "string"}, "00123", None),
        ("Name", {"type": ["string", "integer"]}, "00123", None),
        ("Name", {"enum": ["C", "F"]}, "C", "K"),
        ("Unit", {"enum": ["C", "K"]}, "C", "K"),
        ("Priority", {"description": "Urgency"}, 2, 3),
        ("Point", {"description": "Place"}, {"x": 1}, None),
    ],
)
def test_keywords_next_to_a_reference(name, wrapped, target, local, valid, invalid):
    """``wrapped`` is how Pydantic v1 adds a description to a reference."""
    reference: dict[str, object] = {"$ref": f"#/$defs/{target}"}
    reference = {"allOf": [reference]} if wrapped else reference
    schema = {
        "type": "object",
        "properties": {"x": {**reference, **local}},
        "required": ["x"],
        "$defs": DEFS,
    }
    model = Model(name, make_request("chat", "required", {"f": schema}))
    text = model.format.render(("f", {"x": valid}))
    assert model.accepts(text)
    for size in (1, 1000):
        stream = model.stream(model.format.reasoning + text, size)
        assert stream == ("", [("f", {"x": valid})])
    if invalid:
        assert not model.accepts(model.format.render(("f", {"x": invalid})))


@pytest.mark.parametrize("name", ["glm47", "hy_v4"])
def test_values_cannot_contain_markers(name):
    """The parsers could not tell them from the ones around the value."""
    model = Model(name, make_request("chat", "required"))
    for marker in model.format.markers:
        if marker not in THINK and marker != "</arg_value>":
            call = ("get_weather", {"city": f"a {marker} b"})
            assert not model.accepts(model.format.render(call)), marker


@pytest.mark.parametrize("name", ["hy_v4", "qwen3_coder", "qwen4"])
def test_opening_marker_must_be_the_control_token(name):
    """The streaming parsers look for its ID, not for its text."""
    model = Model(name, make_request("chat", "required"))
    text = model.format.render(ROME)
    marker, rest = text[: text.index(">") + 1], text[text.index(">") + 1 :]
    spelled = [model.tokenizer.encode(char)[0] for char in marker]
    assert not model.accepts(spelled + model.tokenizer.encode(rest))


@pytest.mark.parametrize("name", FORMATS)
def test_grammar_and_reasoning(name):
    """Muse Glimmer picks the tool before its reasoning parser reports an end."""
    request = make_request("chat", "required")
    model = Model(name, request)
    covers = model.format.constrains_reasoning
    assert request._grammar_covers_reasoning is covers
    assert request.structured_outputs._after_reasoning is not covers
    output = model.format.reasoning + model.format.render(ROME)
    assert model.accepts(output) is covers


def test_muse_glimmer_announces_the_call():
    """The model tells the user what it does before it picks the tool."""
    model = Model("muse_glimmer", make_request("chat", "required"))
    preamble = " to=commentary<|message|>I will check.<|eom|><|start|>assistant"
    call = model.format.render(ROME)
    assert model.accepts(model.format.reasoning + preamble + call)
    assert model.accepts(preamble + call)
    assert not model.accepts(preamble)
    # Repeating these messages would put the call off without an end.
    assert not model.accepts(preamble + preamble + call)
    assert not model.accepts(model.format.reasoning * 2 + call)
    answer = " to=user<|message|>Sunny.<|eom|><|start|>assistant"
    assert not model.accepts(answer + call)


def test_builtin_tools_alone_are_not_constrained():
    request = make_request("responses", "required")
    request.tools = [WebSearchPreviewTool(type="web_search_preview")]
    assert Model("glm47", request).tag is None


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_muse_glimmer_continues_a_message(api):
    request = make_request(api, "required")
    if api == "chat":
        request.continue_final_message = True
    else:
        request.input = [
            ResponseOutputMessage(
                id="m",
                type="message",
                role="assistant",
                status="in_progress",
                content=[],
            )
        ]
    assert Model("muse_glimmer", request).tag is None


@pytest.mark.parametrize("size", [1, 7, 1000])
@pytest.mark.parametrize("name", ["qwen3_coder", "qwen4"])
def test_qwen_opener_inside_the_reasoning(name, size):
    """The engine ends the reasoning at this opener and applies the grammar to
    the text after it, which then starts with an opener again."""
    model = Model(name, make_request("chat", "required"))
    text = "Hm.<tool_call>" + model.format.render(ROME)
    assert model.stream(text, size) == ("", [ROME])
    parser = model.new_parser(model.request)
    ids = model.tokenizer.encode(text)
    reasoning, content = parser.reasoning_parser.extract_reasoning_with_token_ids(
        text, ids, model.request
    )
    assert (reasoning, content) == ("Hm.", model.format.render(ROME))


@pytest.mark.parametrize("name", FORMATS)
def test_optional_values(name):
    """Pydantic writes ``Priority | None`` and ``int | None`` like this."""
    null = {"type": "null"}
    schema = {
        "type": "object",
        "properties": {
            "priority": {"anyOf": [{"$ref": "#/$defs/Priority"}, null]},
            "count": {"anyOf": [{"type": "integer"}, null]},
            "note": {"anyOf": [{"type": "string"}, null]},
        },
        "required": ["priority", "count", "note"],
        "$defs": DEFS,
    }
    model = Model(name, make_request("chat", "required", {"f": schema}))
    valid = {"priority": 2, "count": None, "note": "Call back"}
    text = model.format.render(("f", valid))
    assert model.accepts(text)
    for size in (1, 1000):
        stream = model.stream(model.format.reasoning + text, size)
        assert stream == ("", [("f", valid)])
    for wrong in ({"priority": 3}, {"priority": 1.5}, {"count": 1.5}):
        assert not model.accepts(model.format.render(("f", valid | wrong))), wrong


def test_rust_forced_xml_preserves_sibling_constraints_and_relaxes_one_tool():
    import logging

    from vllm.tool_parsers.qwen_xml_tool_grammar import prepare_forced_xml

    def tag(name, field):
        return {
            "type": "tag",
            "begin": {"type": "token", "token": f"<{name}>"},
            "content": {
                "type": "sequence",
                "elements": [
                    {
                        "type": "json_schema",
                        "style": "qwen_xml",
                        "json_schema": {
                            "type": "object",
                            "properties": {"x": field},
                            "required": ["x"],
                            "$defs": {
                                "color": {"type": "string", "enum": ["red", "blue"]}
                            },
                        },
                    }
                ],
            },
            "end": {"type": "token", "token": f"</{name}>"},
        }

    restricted = tag("color", {"$ref": "#/$defs/color", "enum": ["red"]})
    unsupported = tag("pattern", {"type": "string", "pattern": "^(?=.{3}$)[a-z]+$"})
    for fmt in (
        restricted,
        {
            "type": "tags_with_separator",
            "tags": [restricted, unsupported],
            "separator": "\n",
            "at_least_one": True,
        },
    ):
        raw = json.dumps({"type": "structural_tag", "format": fmt})
        result = prepare_forced_xml(raw, logging.getLogger(__name__))
        calls = json.loads(result)["format"]
        schemas = [
            c["content"]["elements"][0]["json_schema"]
            for c in calls.get("tags", [calls])
        ]
        assert schemas[0]["properties"]["x"]["enum"] == ["red"]
        assert "$ref" not in schemas[0]["properties"]["x"]
        if fmt is not restricted:
            assert schemas[1] is True


@pytest.mark.parametrize("choice", ["required", "f"])
@pytest.mark.parametrize(
    "target, local, valid, invalid",
    [
        (
            {"anyOf": [{"type": "string", "enum": ["red"]}, {"type": "null"}]},
            {"type": "string"},
            "red",
            ["blue", "green", None],
        ),
        ({"type": "integer", "minimum": 5}, {"minimum": 1}, 5, [1, 0]),
        (
            {"type": "string", "pattern": "^red$"},
            {"pattern": "^[a-z]+$"},
            "red",
            ["blue", "green"],
        ),
        (
            {
                "type": "object",
                "properties": {"color": {"type": "string", "enum": ["red"]}},
                "required": ["color"],
            },
            {"properties": {"color": {"type": "string", "description": "Color"}}},
            {"color": "red"},
            [{"color": "blue"}],
        ),
        (
            {"anyOf": [{"$ref": "#/$defs/Range"}, {"type": "null"}]},
            {"type": "integer", "maximum": 7},
            5,
            [None, 4, 8],
        ),
        (
            {
                "anyOf": [
                    {"type": "integer", "maximum": 0},
                    {"type": "number", "minimum": 1},
                ]
            },
            {"type": "integer"},
            2,
            [1.5],
        ),
        (
            {"anyOf": [{"type": "integer", "enum": [1, 5, 7]}, {"type": "null"}]},
            {"type": "integer", "minimum": 5},
            5,
            [1],
        ),
        (
            {
                "type": "object",
                "properties": {"color": {"$ref": "#/$defs/Color"}},
                "required": ["color"],
            },
            {"properties": {"color": {"enum": ["red"]}}},
            {"color": "red"},
            [{"color": "blue"}],
        ),
        (
            {
                "anyOf": [
                    {"type": "integer", "maximum": 0},
                    {"type": "number", "minimum": 1},
                ]
            },
            {"type": "integer", "minimum": 2},
            2,
            ["oops", 0, 1, 1.5],
        ),
        (
            {
                "anyOf": [
                    {"type": "integer", "enum": [0, 1]},
                    {"type": "integer", "enum": [2, 3]},
                ]
            },
            {"type": "integer", "minimum": 2},
            2,
            ["oops", 0, 1],
        ),
        (
            {"anyOf": [{"type": "number", "minimum": 1.5}, {"type": "null"}]},
            {"type": "integer"},
            2,
            ["oops", 1, 1.5],
        ),
        ({"enum": [1, 2, 3]}, {"minimum": 2}, 2, [1]),
        ({"type": ["integer", "null"], "enum": [1, 2, None]}, {"minimum": 2}, 2, [1]),
        ({"type": "number", "enum": [1, 1.5, 2]}, {"type": "integer"}, 2, [1.5]),
        (
            {"type": ["integer", "null"], "enum": [1, 2, None]},
            {"type": "integer", "minimum": 2},
            2,
            [1, None],
        ),
        (
            {
                "anyOf": [
                    {"type": "integer", "enum": [1, 2]},
                    {"type": "integer", "enum": [4, 5]},
                ]
            },
            {"type": "integer", "enum": [1, 3, 4]},
            4,
            [2, 3, 5],
        ),
        (
            {
                "anyOf": [
                    {"type": "integer", "enum": [1, 2]},
                    {"type": "integer", "enum": [4, 5]},
                ]
            },
            {"type": "integer", "enum": [1, 2]},
            2,
            [3, 4, 5],
        ),
        (
            {
                "type": "integer",
                "enum": [1, 2],
                "allOf": [
                    {
                        "anyOf": [
                            {"type": "integer", "enum": [1]},
                            {
                                "type": "number",
                                "anyOf": [
                                    {"type": "integer", "enum": [4]},
                                    {"type": "number", "enum": [1.5]},
                                ],
                            },
                        ]
                    }
                ],
            },
            {"type": "integer", "maximum": 2},
            1,
            [0, 1.5, 2, 3, 4, 5],
        ),
    ],
)
def test_qwen_forced_reference_preserves_target(choice, target, local, valid, invalid):
    schema = {
        "type": "object",
        "properties": {"city": {"$ref": "#/$defs/A", **local}},
        "required": ["city"],
        "$defs": {
            "A": target,
            "Range": {"type": "integer", "minimum": 5},
            "Color": {"type": "string", "enum": ["blue", "red"]},
        },
    }
    model = Model("qwen3_coder", make_request("chat", choice, {"f": schema}))

    def accepts(value):
        return model.accepts(model.format.render(("f", {"city": value})))

    assert accepts(valid)
    for value in invalid:
        assert not accepts(value)


def test_parameter_union_keeps_root_definitions_and_resolves_local_branches():
    from vllm.tool_parsers.utils import resolve_parameters

    defs = {
        "Action": {
            "oneOf": [
                {"type": "object", "properties": {"p": {"$ref": "#/$defs/P"}}},
                {"type": "object", "properties": {"q": {"type": "string"}}},
            ]
        },
        "P": {"type": "integer"},
        "Base": {"description": "Optional count"},
    }
    root = resolve_parameters(
        {
            "$defs": defs,
            "$ref": "#/$defs/Action",
            "type": "object",
            "properties": {"days": {"type": "integer"}},
        }
    )
    assert root["$defs"] == defs
    assert root["properties"]["days"] == {"type": "integer"}
    params = resolve_parameters(
        {
            "$defs": defs,
            "properties": {
                "days": {
                    "$ref": "#/$defs/Base",
                    "anyOf": [{"$ref": "#/$defs/P"}, {"type": "null"}],
                }
            },
        }
    )
    assert params["properties"]["days"]["anyOf"][0] == {"type": "integer"}
