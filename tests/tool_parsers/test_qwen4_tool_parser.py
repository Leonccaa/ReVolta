# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import json
import os

import pytest
from xgrammar import GrammarCompiler, GrammarMatcher, TokenizerInfo

from tests.entrypoints.openai.chat_completion.test_output_correctness import (
    _byte_tokenizer,
    _generate,
    _output,
    _request,
    _serving,
)
from tests.entrypoints.openai.chat_completion.test_qwen3_boundaries import (
    detok,
    encode,
    literal,
)
from tests.tool_parsers.test_qwen_xml_tool_grammar import (
    ANSWER_SCHEMA,
    JSON_SCHEMA,
    make_request,
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.engine.protocol import RequestResponseMetadata
from vllm.entrypoints.openai.responses.context import ParsableContext
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.parser.parser_manager import ParserManager
from vllm.reasoning import ReasoningParserManager
from vllm.sampling_params import StructuredOutputsParams
from vllm.tokenizers import get_tokenizer
from vllm.tokenizers.detokenizer_utils import decode_spaced_prefix
from vllm.tool_parsers import ToolParserManager, qwen4_tool_parser

_CALL = "<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n"
_WRAPPED_CALL = f"<tool_call>\n{_CALL}</tool_call>"
_JSON_TOOL_EXAMPLE = json.dumps(
    {"answer": "<tool_call><function=get_weather></function></tool_call>"}
)


def test_qwen4_tool_call_opens_on_the_control_token():
    tokenizer = _byte_tokenizer()
    parser_cls = ParserManager.get_parser(
        tool_parser_name="qwen4",
        reasoning_parser_name="qwen4",
        enable_auto_tools=True,
    )
    assert parser_cls is not None
    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "hi"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "f",
                    "parameters": {
                        "type": "object",
                        "properties": {"a": {"type": "integer"}},
                    },
                },
            }
        ],
    )
    prompt_ids = tokenizer.encode("<think></think>")

    def make_parser():
        return parser_cls(
            tokenizer, request.tools, chat_template_kwargs={"thinking": False}
        )

    request = make_parser().adjust_request(request)

    def stream(ids):
        parser = make_parser()
        text, emitted, names, arguments = "", "", [], ""
        for i, token_id in enumerate(ids):
            delta = tokenizer.decode([token_id], clean_up_tokenization_spaces=False)
            text += delta
            output = parser.parse_delta(
                delta, [token_id], request, prompt_ids, finished=i == len(ids) - 1
            )
            if output is None:
                continue
            emitted += output.content or ""
            for call in output.tool_calls:
                if call.function.name:
                    names.append(call.function.name)
                arguments += call.function.arguments or ""
        assert text == tokenizer.decode(ids, clean_up_tokenization_spaces=False)
        return emitted, names, arguments

    ordinary_ids = [
        token_id for char in _WRAPPED_CALL for token_id in tokenizer.encode(char)
    ]
    control_ids = tokenizer.encode(_WRAPPED_CALL)
    tokenizer.add_special_tokens({"additional_special_tokens": ["</think>"]})
    content, names, arguments = stream(tokenizer.encode("</think>") + control_ids)
    assert content == ""
    assert names == ["f"]
    assert json.loads(arguments) == {"a": 1}

    assert stream(tokenizer.encode(_CALL)) == (_CALL, [], "")
    assert stream(ordinary_ids) == (_WRAPPED_CALL, [], "")
    content, names, arguments = stream(ordinary_ids + control_ids)
    assert content == _WRAPPED_CALL
    assert names == ["f"]
    assert json.loads(arguments) == {"a": 1}

    parser = make_parser()
    bare = parser.extract_tool_calls(_CALL, request)
    assert not bare.tools_called
    assert bare.content == _CALL
    wrapped = parser.extract_tool_calls(_WRAPPED_CALL, request)
    assert wrapped.tools_called
    assert wrapped.tool_calls[0].function.name == "f"
    assert json.loads(wrapped.tool_calls[0].function.arguments) == {"a": 1}


@pytest.mark.parametrize("spaced", [False, True])
@pytest.mark.parametrize("lag", [0, 3])
def test_qwen4_stream_mask_is_incremental(spaced, lag, monkeypatch):
    """The mask kept across deltas equals one computed from scratch for the
    same output, and each control token is located by a single prefix decode."""
    tokenizer = _byte_tokenizer()
    parser_cls = ToolParserManager.get_tool_parser("qwen4")
    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "hi"}],
        spaces_between_special_tokens=spaced,
    )
    literal = [i for char in _WRAPPED_CALL for i in tokenizer.encode(char)]
    ids = (
        tokenizer.encode("see ")
        + literal
        + tokenizer.encode(" then ")
        + tokenizer.encode(_WRAPPED_CALL)
        + tokenizer.encode(" and ")
        + literal
        + tokenizer.encode(_WRAPPED_CALL)
        + tokenizer.encode(" done")
    )
    controls = sum(
        token_id in (tokenizer.vocab["<tool_call>"], tokenizer.vocab["</tool_call>"])
        for token_id in ids
    )
    assert controls == 4

    def text_of(count):
        prefix = list(ids[:count])
        text = (
            decode_spaced_prefix(tokenizer, prefix, "")
            if spaced
            else tokenizer.decode(prefix)
        )
        # Stop-string lookback can hold the text behind the token IDs.
        return text[: max(len(text) - lag, 0)] if count < len(ids) else text

    def from_scratch(count):
        return parser_cls(tokenizer)._mask_streaming_tool_calls(
            text_of(count), ids[:count], request
        )

    parser = parser_cls(tokenizer)
    decodes = 0
    original = qwen4_tool_parser.decode_spaced_prefix

    def counted_spaced(*args):
        nonlocal decodes
        decodes += 1
        return original(*args)

    def counted_decode(*args, **kwargs):
        nonlocal decodes
        decodes += 1
        return type(tokenizer).decode(tokenizer, *args, **kwargs)

    for count in range(1, len(ids) + 1):
        expected = from_scratch(count)
        text = text_of(count)
        with monkeypatch.context() as patch:
            if spaced:
                patch.setattr(qwen4_tool_parser, "decode_spaced_prefix", counted_spaced)
            else:
                patch.setattr(tokenizer, "decode", counted_decode, raising=False)
            mask = parser._mask_streaming_tool_calls(text, ids[:count], request)
        assert mask == expected
    final = text_of(len(ids))
    # Only the two real calls keep their delimiters.
    assert mask.count("<tool_call>") == 2
    assert mask.count("</tool_call>") == 2
    assert len(mask) == len(final)
    # One prefix decode per control token, plus one for each delta that a
    # held-back delimiter waits for its text.
    assert controls <= decodes <= controls * (1 + lag)


@pytest.mark.parametrize("burst", [1, 1000])
def test_qwen4_two_calls_after_reasoning(burst):
    """Reasoning ended by a tool call: every call is returned, also when the
    calls arrive in one delta."""
    tokenizer = _byte_tokenizer()
    parser_cls = ParserManager.get_parser(
        tool_parser_name="qwen4",
        reasoning_parser_name="qwen4",
        enable_auto_tools=True,
    )
    assert parser_cls is not None
    tools = [
        {"type": "function", "function": {"name": name, "parameters": {}}}
        for name in ("first", "second")
    ]
    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "hi"}], tools=tools
    )
    parser = parser_cls(tokenizer, request.tools)
    request = parser.adjust_request(request)
    prompt_ids = tokenizer.encode("<think>")
    ids = tokenizer.encode(
        "plan"
        + "".join(
            f"<tool_call>\n<function={name}>\n</function>\n</tool_call>"
            for name in ("first", "second")
        )
    )

    reasoning, names = "", []
    for start in range(0, len(ids), burst):
        delta_ids = ids[start : start + burst]
        output = parser.parse_delta(
            tokenizer.decode(delta_ids, clean_up_tokenization_spaces=False),
            delta_ids,
            request,
            prompt_ids,
            finished=start + burst >= len(ids),
        )
        if output is None:
            continue
        reasoning += output.reasoning or ""
        names += [
            call.function.name for call in output.tool_calls if call.function.name
        ]

    assert reasoning == "plan"
    assert names == ["first", "second"]


def test_qwen4_full_response_opens_on_the_control_token():
    """The full response follows the streamed one: text that spells a wrapped
    call is content, and only control tokens open a call."""
    tokenizer = _byte_tokenizer()
    parser_cls = ToolParserManager.get_tool_parser("qwen4")
    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "hi"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "f",
                    "parameters": {
                        "type": "object",
                        "properties": {"a": {"type": "integer"}},
                    },
                },
            }
        ],
    )
    request = parser_cls(tokenizer, request.tools).adjust_request(request)
    literal = [i for char in _WRAPPED_CALL for i in tokenizer.encode(char)]
    control = tokenizer.encode(_WRAPPED_CALL)

    def parse(ids, text=None):
        text = tokenizer.decode(ids) if text is None else text
        return parser_cls(tokenizer, request.tools).extract_tool_calls_with_token_ids(
            text, ids, request
        )

    example = parse(literal)
    assert not example.tools_called
    assert example.content == _WRAPPED_CALL

    both = parse(tokenizer.encode("see ") + literal + control)
    assert [call.function.name for call in both.tool_calls] == ["f"]
    assert json.loads(both.tool_calls[0].function.arguments) == {"a": 1}
    assert both.content == "see " + _WRAPPED_CALL

    # Token IDs that do not reproduce the text fall back to parsing the text.
    misaligned = parse(control, "x" + _WRAPPED_CALL)
    assert [call.function.name for call in misaligned.tool_calls] == ["f"]


@pytest.mark.parametrize("real_call", [False, True])
def test_qwen4_chat_completion_full_response_reads_content_token_ids(real_call):
    """Through the Chat Completions full generator: after the reasoning span,
    an example spelled in text stays content and a real call is returned."""
    tokenizer = _byte_tokenizer()
    serving = _serving()
    serving.tool_parser = ToolParserManager.get_tool_parser("qwen4")
    reasoning_parser = ReasoningParserManager.get_reasoning_parser("qwen4")(tokenizer)
    request = reasoning_parser.adjust_request(
        _request(stream=False, tool_choice="auto")
    )
    call = "<tool_call>\n<function=f>\n</function>\n</tool_call>"
    call_ids = (
        tokenizer.encode(call)
        if real_call
        else [i for char in call for i in tokenizer.encode(char)]
    )
    ids = tokenizer.encode("plan</think>") + call_ids
    output = _output(tokenizer.decode(ids), ids, "stop")
    output.prompt_token_ids = tokenizer.encode("q<think>")

    response = asyncio.run(
        serving.chat_completion_full_generator(
            request,
            _generate([output]),
            "test",
            "test",
            [],
            tokenizer,
            RequestResponseMetadata(request_id="test"),
            reasoning_parser=reasoning_parser,
        )
    )

    message = response.choices[0].message
    assert message.reasoning == "plan"
    if real_call:
        assert [tool.function.name for tool in message.tool_calls] == ["f"]
    else:
        assert not message.tool_calls
        assert message.content == call


@pytest.mark.parametrize("grammar_branch", ["pure-json", "union-json", "union-xml"])
def test_qwen4_chat_full_response_respects_grammar_branch(grammar_branch):
    tokenizer = _byte_tokenizer()
    tool_parser = ToolParserManager.get_tool_parser("qwen4")
    reasoning_parser = ReasoningParserManager.get_reasoning_parser("qwen4")(tokenizer)
    if grammar_branch == "pure-json":
        request = make_request({"structured_outputs": {"json": ANSWER_SCHEMA}})
        boundary = "</think>"
    else:
        request = make_request({"response_format": JSON_SCHEMA})
        # The scheduler starts applying the union after the implicit end token.
        boundary = "<tool_call>"
    request = tool_parser(tokenizer, request.tools).adjust_request(request)
    params = request.to_sampling_params(128, {}).structured_outputs
    compiler = GrammarCompiler(TokenizerInfo.from_huggingface(tokenizer))
    grammar = (
        compiler.compile_json_schema(params.json)
        if grammar_branch == "pure-json"
        else compiler.compile_structural_tag(params.structural_tag)
    )
    body = (
        " \n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n"
        "</parameter>\n</function>\n</tool_call>"
        if grammar_branch == "union-xml"
        else _JSON_TOOL_EXAMPLE
    )
    body_ids = encode(tokenizer, body)
    assert tokenizer.vocab["<tool_call>"] in body_ids
    assert tokenizer.vocab["</tool_call>"] in body_ids
    matcher = GrammarMatcher(grammar, terminate_without_stop_token=True)
    assert all(matcher.accept_token(token_id) for token_id in body_ids)
    assert matcher.is_terminated()

    serving = _serving()
    serving.tool_parser = tool_parser
    ids = encode(tokenizer, "plan" + boundary) + body_ids
    output = _output(tokenizer.decode(ids), ids, "stop")
    output.prompt_token_ids = encode(tokenizer, "q<think>")
    response = asyncio.run(
        serving.chat_completion_full_generator(
            request,
            _generate([output]),
            "test",
            "test",
            [],
            tokenizer,
            RequestResponseMetadata(request_id="test"),
            reasoning_parser=reasoning_parser,
        )
    )
    choice = response.choices[0]
    assert choice.message.reasoning == "plan"
    if grammar_branch == "union-xml":
        (call,) = choice.message.tool_calls
        assert call.function.name == "get_weather"
        assert json.loads(call.function.arguments) == {"city": "Paris"}
        assert choice.message.content is None
        assert choice.finish_reason == "tool_calls"
    else:
        assert choice.message.content == body
        assert not choice.message.tool_calls
        assert choice.finish_reason == "stop"


def _responses_parser(reasoning, tool, tokenizer, request, **kwargs):
    parser_cls = ParserManager.get_parser(
        tool_parser_name=tool, reasoning_parser_name=reasoning, enable_auto_tools=True
    )
    assert parser_cls is not None
    return parser_cls(tokenizer, request.tools, **kwargs)


@pytest.fixture(scope="module")
def native_tokenizer():
    if not (path := os.environ.get("QWEN4_CHECKPOINT_DIR")):
        pytest.skip("Set QWEN4_CHECKPOINT_DIR to a local Qwen4 checkpoint")
    return get_tokenizer(path, tokenizer_mode="qwen4", trust_remote_code=True)


@pytest.mark.parametrize(
    ("api", "real_call"), [("chat", False), ("responses", False), ("chat", True)]
)
def test_qwen4_full_response_matches_stream_after_implicit_end(
    native_tokenizer, api, real_call
):
    tokenizer = native_tokenizer
    schema = {
        "type": "object",
        "properties": {"example": {"type": "string"}},
        "required": ["example"],
    }
    call = "<tool_call>\n<function=f>\n</function>\n</tool_call>"
    answer = json.dumps({"example": call})
    if api == "chat":
        request = _request(
            stream=False,
            tool_choice="auto",
            structured_outputs=None
            if real_call
            else StructuredOutputsParams(json=schema),
        )
    else:
        request = ResponsesRequest.model_validate(
            {
                "input": "hi",
                "tool_choice": "auto",
                "tools": [{"type": "function", "name": "f", "parameters": {}}],
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": "example",
                        "schema": schema,
                    }
                },
            }
        )

    def make_parser():
        return _responses_parser("qwen4", "qwen4", tokenizer, request)

    request = make_parser().adjust_request(request)
    decoder = detok(
        tokenizer,
        skip_special_tokens=request.skip_special_tokens,
        spaces_between_special_tokens=getattr(
            request, "spaces_between_special_tokens", True
        ),
    )
    ids = encode(tokenizer, "Plan" + (call if real_call else "<tool_call>"))
    if not real_call:
        ids += literal(tokenizer, answer)
    decoder.update(ids, stop_terminated=False)
    text = decoder.get_next_output_text(finished=True, delta=False)
    prompt_ids = encode(tokenizer, "q<think>\n")

    streamed = make_parser().parse_delta(text, ids, request, prompt_ids, finished=True)
    assert streamed is not None
    expected = (
        "Plan " if api == "responses" else "Plan",
        " " + answer if api == "responses" else None if real_call else answer,
        ["f"] if real_call else [],
    )
    assert (
        streamed.reasoning,
        streamed.content or None,
        [call.function.name for call in streamed.tool_calls],
    ) == expected

    if isinstance(request, ChatCompletionRequest):
        serving = _serving()
        serving.tool_parser = ToolParserManager.get_tool_parser("qwen4")
        output = _output(text, ids, "stop")
        output.prompt_token_ids = prompt_ids
        response = asyncio.run(
            serving.chat_completion_full_generator(
                request,
                _generate([output]),
                "test",
                "test",
                [],
                tokenizer,
                RequestResponseMetadata(request_id="test"),
                reasoning_parser=ReasoningParserManager.get_reasoning_parser("qwen4")(
                    tokenizer
                ),
            )
        )
        message = response.choices[0].message
        full = (
            message.reasoning,
            message.content,
            [call.function.name for call in message.tool_calls],
        )
    else:
        reasoning, message = make_parser().extract_response_outputs(
            model_output=text,
            model_output_token_ids=ids,
            request=request,
            enable_auto_tools=True,
            prompt_token_ids=prompt_ids,
        )
        assert reasoning.type == "reasoning" and message.type == "message"
        full = (reasoning.content[0].text, message.content[0].text, [])
    assert full == expected


@pytest.mark.parametrize("real_call", [False, True])
def test_qwen4_responses_full_response_reads_content_token_ids(real_call):
    """The Responses full response applies the control-token rule as Chat
    Completions does."""
    tokenizer = _byte_tokenizer()
    request = ResponsesRequest(
        input="hi",
        tools=[{"type": "function", "name": "f", "parameters": {}}],
        tool_choice="auto",
    )
    call = "<tool_call>\n<function=f>\n</function>\n</tool_call>"
    call_ids = (
        tokenizer.encode(call)
        if real_call
        else [i for char in call for i in tokenizer.encode(char)]
    )
    ids = tokenizer.encode("plan</think>") + call_ids
    parser = _responses_parser("qwen4", "qwen4", tokenizer, request)
    request.spaces_between_special_tokens = False

    items = parser.extract_response_outputs(
        model_output=tokenizer.decode(ids),
        model_output_token_ids=ids,
        request=request,
        enable_auto_tools=True,
        prompt_token_ids=tokenizer.encode("q<think>"),
    )

    kinds = [item.type for item in items]
    assert kinds == ["reasoning", "function_call" if real_call else "message"]


def test_qwen4_responses_full_response_preserves_json_tool_example():
    tokenizer = _byte_tokenizer()
    request = ResponsesRequest.model_validate(
        {
            "input": "Return the example in JSON",
            "tool_choice": "auto",
            "tools": [{"type": "function", "name": "get_weather", "parameters": {}}],
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "answer",
                    "schema": ANSWER_SCHEMA,
                }
            },
        }
    )
    parser = _responses_parser("qwen4", "qwen4", tokenizer, request)
    request = parser.adjust_request(request)
    body_ids = encode(tokenizer, _JSON_TOOL_EXAMPLE)
    assert tokenizer.vocab["<tool_call>"] in body_ids
    assert tokenizer.vocab["</tool_call>"] in body_ids
    ids = encode(tokenizer, "plan<tool_call>") + body_ids
    reasoning, message = parser.extract_response_outputs(
        model_output=tokenizer.decode(ids),
        model_output_token_ids=ids,
        request=request,
        enable_auto_tools=True,
        prompt_token_ids=encode(tokenizer, "q<think>"),
    )
    assert reasoning.type == "reasoning"
    assert reasoning.content[0].text == "plan"
    assert message.type == "message"
    assert message.content[0].text == _JSON_TOOL_EXAMPLE


def test_qwen_responses_full_response_follows_reasoning_closed_in_prompt():
    """A template that closed reasoning in the prompt on a switch the parser
    does not read: the Responses full response is content, as when streamed."""
    tokenizer = _byte_tokenizer()
    request = ResponsesRequest(input="hi")
    parser = _responses_parser(
        "qwen3",
        "qwen3_coder",
        tokenizer,
        request,
        chat_template_kwargs={"reasoning_effort": "off"},
    )
    ids = tokenizer.encode("Yes.")

    def kinds(prompt):
        items = parser.extract_response_outputs(
            model_output="Yes.",
            model_output_token_ids=ids,
            request=request,
            prompt_token_ids=tokenizer.encode(prompt),
        )
        return [item.type for item in items]

    assert kinds("q<think></think>") == ["message"]
    assert kinds("q<think>") == ["reasoning"]


def test_qwen_responses_tool_loop_uses_current_prompt_token_ids():
    tokenizer = _byte_tokenizer()
    context = ParsableContext(
        response_messages=[],
        tokenizer=tokenizer,
        reasoning_parser_cls=ReasoningParserManager.get_reasoning_parser("qwen3"),
        request=ResponsesRequest(input="hi"),
        available_tools=None,
        tool_parser_cls=None,
        chat_template=None,
        chat_template_content_format="auto",
    )

    for prompt, kind in [("q<think>", "reasoning"), ("q<think></think>", "message")]:
        output = _output("Yes.", tokenizer.encode("Yes."), "stop")
        output.prompt_token_ids = tokenizer.encode(prompt)
        context.append_output(output)
        assert context.parser.response_messages[-1].type == kind


def test_qwen4_responses_tool_loop_uses_current_content_token_ids():
    tokenizer = _byte_tokenizer()
    request = ResponsesRequest(
        input="hi",
        tools=[{"type": "function", "name": "f", "parameters": {}}],
        tool_choice="auto",
    )
    request.spaces_between_special_tokens = False
    context = ParsableContext(
        response_messages=[],
        tokenizer=tokenizer,
        reasoning_parser_cls=ReasoningParserManager.get_reasoning_parser("qwen4"),
        request=request,
        available_tools=None,
        tool_parser_cls=ToolParserManager.get_tool_parser("qwen4"),
        chat_template=None,
        chat_template_content_format="auto",
    )
    call = "<tool_call>\n<function=f>\n</function>\n</tool_call>"

    control_ids = tokenizer.encode(call)
    literal_ids = [i for char in call for i in tokenizer.encode(char)]
    for call_ids in (control_ids, literal_ids):
        ids = tokenizer.encode("plan</think>") + call_ids
        output = _output(tokenizer.decode(ids), ids, "stop")
        output.prompt_token_ids = tokenizer.encode("q<think>")
        context.append_output(output)

    reasoning, tool, next_reasoning, message = context.parser.response_messages
    assert reasoning.type == next_reasoning.type == "reasoning"
    assert tool.type == "function_call"
    assert tool.name == "f"
    assert message.type == "message"
    assert message.content[0].type == "output_text"
    assert message.content[0].text == call


def test_qwen4_full_response_ignores_a_closer_hidden_by_stop():
    """A stop on the closing control token hides its text but keeps its ID.
    The delimiters still visible keep deciding which calls are real."""
    tokenizer = _byte_tokenizer()
    parser_cls = ToolParserManager.get_tool_parser("qwen4")
    tools = [
        {"type": "function", "function": {"name": name, "parameters": {}}}
        for name in ("first", "second")
    ]
    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "hi"}], tools=tools
    )
    request = parser_cls(tokenizer, request.tools).adjust_request(request)
    example = "<tool_call>\n<function=first>\n</function>\n</tool_call>"
    real = "<tool_call>\n<function=second>\n</function>\n</tool_call>"
    ids = [i for char in example for i in tokenizer.encode(char)]
    ids += tokenizer.encode(real)
    text = tokenizer.decode(ids).removesuffix("</tool_call>")

    parsed = parser_cls(tokenizer, request.tools).extract_tool_calls_with_token_ids(
        text, ids, request
    )

    assert [call.function.name for call in parsed.tool_calls] == ["second"]


def test_qwen4_stream_keeps_a_call_whose_argument_holds_the_end_token():
    """Reasoning ended by a tool call whose string argument contains the
    reasoning end token: the call is still returned as a call."""
    tokenizer = _byte_tokenizer()
    parser_cls = ParserManager.get_parser(
        tool_parser_name="qwen4",
        reasoning_parser_name="qwen4",
        enable_auto_tools=True,
    )
    assert parser_cls is not None
    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "hi"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "f",
                    "parameters": {
                        "type": "object",
                        "properties": {"x": {"type": "string"}},
                    },
                },
            }
        ],
    )
    parser = parser_cls(tokenizer, request.tools)
    request = parser.adjust_request(request)
    ids = tokenizer.encode(
        "plan<tool_call>\n<function=f>\n<parameter=x>\na</think>b\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    assert tokenizer.vocab["</think>"] in ids

    output = parser.parse_delta(
        tokenizer.decode(ids, clean_up_tokenization_spaces=False),
        ids,
        request,
        tokenizer.encode("<think>"),
        finished=True,
    )

    assert output is not None
    assert output.reasoning == "plan"
    assert [call.function.name for call in output.tool_calls] == ["f"]
    arguments = "".join(call.function.arguments or "" for call in output.tool_calls)
    assert json.loads(arguments) == {"x": "a</think>b"}


@pytest.mark.parametrize("step", [1, 8])
def test_qwen4_example_call_with_literal_delimiters_in_an_argument(step):
    """A fenced example call written with ordinary tokens stays argument text."""
    tokenizer = _byte_tokenizer()
    parser_cls = ParserManager.get_parser(
        tool_parser_name="qwen4", reasoning_parser_name=None, enable_auto_tools=True
    )
    assert parser_cls is not None
    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "hi"}],
        tools=[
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
                    },
                },
            }
        ],
    )
    request = parser_cls(tokenizer, request.tools).adjust_request(request)
    fence = "`" * 3
    content = (
        f"Example:\n{fence}xml\n<tool_call>\n<function=Write>\n"
        f"<parameter=content>\nhi\n</parameter>\n</function>\n</tool_call>\n"
        f"{fence}\nDone."
    )
    ids = (
        tokenizer.encode("<tool_call>")
        + tokenizer.encode(
            "\n<function=Write>\n<parameter=file_path>\na.md\n</parameter>\n"
            "<parameter=content>\n"
        )
        + [i for char in content for i in tokenizer.encode(char)]
        + tokenizer.encode("\n</parameter>\n</function>\n")
        + tokenizer.encode("</tool_call>")
    )
    expected = {"file_path": "a.md", "content": content}
    text = tokenizer.decode(ids, clean_up_tokenization_spaces=False)

    tool_parser = qwen4_tool_parser.Qwen4ToolParser(tokenizer, request.tools)
    full = tool_parser.extract_tool_calls_with_token_ids(text, ids, request)
    assert [json.loads(c.function.arguments) for c in full.tool_calls] == [expected]

    parser = parser_cls(tokenizer, request.tools)
    names, arguments, emitted = [], "", ""
    for i in range(0, len(ids), step):
        chunk = ids[i : i + step]
        output = parser.parse_delta(
            tokenizer.decode(chunk, clean_up_tokenization_spaces=False),
            chunk,
            request,
            [],
            finished=i + step >= len(ids),
        )
        if output is None:
            continue
        emitted += output.content or ""
        for call in output.tool_calls:
            if call.function.name:
                names.append(call.function.name)
            arguments += call.function.arguments or ""
    assert emitted.strip() == ""
    assert names == ["Write"]
    assert json.loads(arguments) == expected
