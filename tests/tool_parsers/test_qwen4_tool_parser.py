# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json

from tests.entrypoints.openai.chat_completion.test_output_correctness import (
    _byte_tokenizer,
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.parser_manager import ParserManager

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
