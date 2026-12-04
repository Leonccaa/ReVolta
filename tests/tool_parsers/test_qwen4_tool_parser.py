# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json

import pytest

from tests.entrypoints.openai.chat_completion.test_output_correctness import (
    _byte_tokenizer,
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.parser_manager import ParserManager
from vllm.tokenizers.detokenizer_utils import decode_spaced_prefix
from vllm.tool_parsers import ToolParserManager, qwen4_tool_parser

_CALL = "<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n"
_WRAPPED_CALL = f"<tool_call>\n{_CALL}</tool_call>"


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
