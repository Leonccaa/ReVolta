# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tool-call parser for the ATEM format of Muse Glimmer.

Each call is its own message, addressed to the tool::

    <|start|>assistant to=get_weather<|message|><atem:function_calls>
    <atem:invoke name="get_weather">
    <atem:parameter name="city">Paris</atem:parameter>
    </atem:invoke>
    </atem:function_calls><|eom|>

Calls are only read from messages addressed to a tool, so markup quoted in the
reasoning or in the answer is never executed. The rules follow the Muse Glimmer
parser of upstream vLLM.
"""

import json
from collections.abc import Iterable, Sequence
from typing import Any

import regex as re
from xgrammar.structural_tag import (
    AnyTextFormat,
    ConstStringFormat,
    OptionalFormat,
    SequenceFormat,
    StarFormat,
    StructuralTag,
    TagFormat,
)

from vllm.entrypoints.chat_utils import make_tool_call_id
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.engine.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.logger import init_logger
from vllm.reasoning.muse_glimmer_reasoning_parser import (
    CONTENT_RECIPIENTS,
    EOM,
    EOT,
    MESSAGE,
    REASONING_RECIPIENT,
    START,
    TOOL_CALL_END,
    ChannelText,
    MuseGlimmerChannelSplitter,
)
from vllm.tokenizers import TokenizerLike
from vllm.tool_parsers.abstract_tool_parser import Tool, ToolParser
from vllm.tool_parsers.structural_tag_registry import (
    build_forced_calls,
    build_markup_arguments,
    get_forced_tools,
    is_forced_tool_choice,
)
from vllm.tool_parsers.utils import (
    _extract_tool_info,
    coerce_to_schema_type,
    extract_types_from_schema,
)

logger = init_logger(__name__)

_INVOKE_OPEN = "<atem:invoke"
_NAME_RE = re.compile(r'<atem:invoke\b[^<>]*?\bname="([^"]+)"')
_PARAMETER_RE = re.compile(
    r'<atem:parameter\b[^<>]*?\bname="([^"]+)"[^<>]*?>(.*?)</atem:parameter>',
    re.DOTALL,
)


def _resolve_refs(schema: Any, root: Any, hops: int = 8) -> Any:
    """Replace the local references that decide the type of a parameter."""
    if not isinstance(schema, dict):
        return schema
    if hops and str(schema.get("$ref")).startswith("#/"):
        target = root
        for key in schema["$ref"][2:].split("/"):
            key = key.replace("~1", "/").replace("~0", "~")
            target = target.get(key) if isinstance(target, dict) else None
        if target is not None:
            return _resolve_refs(target, root, hops - 1)
    return {
        key: [_resolve_refs(item, root, hops - 1) for item in value]
        if hops and key in ("anyOf", "oneOf", "allOf")
        else value
        for key, value in schema.items()
    }


def _type_is_known(schema: Any) -> bool:
    choices = [
        choice
        for key in ("anyOf", "oneOf", "allOf")
        for choice in schema.get(key, [])
        if isinstance(choice, dict)
    ]
    return "$ref" not in schema and all(map(_type_is_known, choices))


def _convert_value(raw: str, schema: Any) -> Any:
    """Read a parameter by its schema, or as JSON when the type is unknown."""
    known = isinstance(schema, dict) and schema and _type_is_known(schema)
    return coerce_to_schema_type(
        raw, extract_types_from_schema(schema) if known else []
    )


class MuseGlimmerToolParser(ToolParser):
    # Named and required choices also arrive as ATEM markup, not as JSON.
    supports_required_and_named = False

    def __init__(self, tokenizer: TokenizerLike, tools: list[Tool] | None = None):
        super().__init__(tokenizer, tools)
        self._parameters: dict[str, Any] = dict(map(_extract_tool_info, self.tools))
        self._reset()

    def _reset(self) -> None:
        self._splitter = MuseGlimmerChannelSplitter()
        self._call_text = ""
        self._follows_output = False

    def adjust_request(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> ChatCompletionRequest | ResponsesRequest:
        request.skip_special_tokens = False
        return super().adjust_request(request)

    def get_structural_tag(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> StructuralTag | None:
        """Allow reasoning, then require the calls, from the first token on.

        The tool is chosen in the header of a message, before the reasoning
        parser could tell the engine to start applying a grammar.
        """
        if not is_forced_tool_choice(request.tool_choice) or getattr(
            request, "continue_final_message", False
        ):
            return None
        markers = [START, MESSAGE, EOM, EOT]
        next_message = f"{EOM}{START}assistant"
        reasoning = TagFormat(
            begin=f" to={REASONING_RECIPIENT}{MESSAGE}",
            content=AnyTextFormat(excludes=markers),
            end=next_message,
        )
        calls = [
            TagFormat(
                begin=f" to={name}{MESSAGE}<atem:function_calls>\n"
                f'<atem:invoke name="{name}">\n',
                content=build_markup_arguments(
                    parameters,
                    begin='<atem:parameter name="{}">',
                    end="</atem:parameter>\n",
                    excludes=[*markers, TOOL_CALL_END],
                ),
                end=f"{TOOL_CALL_END}\n</atem:function_calls>",
            )
            for name, parameters in get_forced_tools(request)
        ]
        request._grammar_covers_reasoning = True
        return StructuralTag(
            format=SequenceFormat(
                elements=[
                    StarFormat(content=reasoning),
                    build_forced_calls(request, calls, separator=next_message),
                    OptionalFormat(content=ConstStringFormat(value=EOT)),
                ]
            )
        )

    def _registered_name(self, name: str) -> str:
        """Map ``tool.suffix`` back to a tool registered as ``tool``.

        The model may fill in a namespace for a bare name, e.g.
        ``get_weather.get_weather``. Other suffixes are ambiguous when the
        request also registers names below ``tool.``.
        """
        if name in self._parameters:
            return name
        head, _, tail = name.partition(".")
        if head in self._parameters and (
            head == tail
            or not any(tool.startswith(f"{head}.") for tool in self._parameters)
        ):
            return head
        logger.warning("Muse Glimmer called an unregistered tool: %r", name)
        return name

    def _parse_invoke(self, invoke: str) -> FunctionCall | None:
        match = _NAME_RE.search(invoke)
        if match is None:
            return None
        name = self._registered_name(match.group(1))
        root = self._parameters.get(name)
        properties: dict[str, Any] = {}
        for schema in (_resolve_refs(root, root), root):
            if isinstance(schema, dict):
                for key, value in (schema.get("properties") or {}).items():
                    known = properties.get(key)
                    if isinstance(known, dict) and isinstance(value, dict):
                        value = known | value
                    properties[key] = value
        arguments = {
            key: _convert_value(raw, _resolve_refs(properties.get(key), root))
            for key, raw in _PARAMETER_RE.findall(invoke)
        }
        return FunctionCall(
            name=name, arguments=json.dumps(arguments, ensure_ascii=False)
        )

    def _read(
        self, pieces: Iterable[ChannelText]
    ) -> tuple[str, str, list[FunctionCall]]:
        """Return the new reasoning, content and completed calls."""
        reasoning = content = ""
        calls: list[FunctionCall] = []
        for piece in pieces:
            if piece.recipient == REASONING_RECIPIENT:
                if piece.opens and self._follows_output:
                    reasoning += "\n"
                reasoning += piece.text
            elif piece.recipient in CONTENT_RECIPIENTS:
                content += piece.text
            else:
                if piece.opens:
                    self._call_text = ""
                searched = max(0, len(self._call_text) - len(TOOL_CALL_END))
                self._call_text += piece.text
                while (end := self._call_text.find(TOOL_CALL_END, searched)) != -1:
                    end += len(TOOL_CALL_END)
                    if call := self._parse_invoke(self._call_text[:end]):
                        calls.append(call)
                    self._call_text = self._call_text[end:]
                    searched = 0
            self._follows_output = True
        return reasoning, content, calls

    def _warn_if_truncated(self) -> None:
        if _INVOKE_OPEN in self._call_text:
            logger.warning("Muse Glimmer output ended inside a tool call.")

    def extract_tool_calls(
        self, model_output: str, request: ChatCompletionRequest
    ) -> ExtractedToolCallInformation:
        self._reset()
        pieces = list(self._splitter.feed(model_output))
        if tail := self._splitter.finish():
            pieces.append(tail)
        _, content, calls = self._read(pieces)
        self._warn_if_truncated()
        return ExtractedToolCallInformation(
            tools_called=bool(calls),
            tool_calls=[ToolCall(function=call) for call in calls],
            content=content or None,
        )

    def _delta(self, pieces: Iterable[ChannelText]) -> DeltaMessage | None:
        reasoning, content, calls = self._read(pieces)
        if not reasoning and not content and not calls:
            return None
        tool_calls = []
        for call in calls:
            tool_calls.append(
                DeltaToolCall(
                    index=len(self.prev_tool_call_arr),
                    type="function",
                    id=make_tool_call_id(),
                    function=DeltaFunctionCall(
                        name=call.name, arguments=call.arguments
                    ).model_dump(exclude_none=True),
                )
            )
            self.prev_tool_call_arr.append(
                {"name": call.name, "arguments": call.arguments}
            )
            self.streamed_args_for_tool.append(call.arguments)
        return DeltaMessage(
            reasoning=reasoning or None, content=content or None, tool_calls=tool_calls
        )

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        request: ChatCompletionRequest,
    ) -> DeltaMessage | None:
        return self._delta(self._splitter.feed(delta_text))

    def finish_streaming(self) -> DeltaMessage | None:
        tail = self._splitter.finish()
        delta = self._delta([tail]) if tail else None
        self._warn_if_truncated()
        return delta
