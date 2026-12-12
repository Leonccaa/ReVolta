# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import uuid
from collections.abc import Sequence
from typing import Any

import regex as re
from openai.types.responses.function_tool import FunctionTool

from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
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
from vllm.envs import VLLM_ENFORCE_STRICT_TOOL_CALLING
from vllm.logger import init_logger
from vllm.tokenizers import TokenizerLike
from vllm.tool_parsers.abstract_tool_parser import (
    Tool,
    ToolParser,
)
from vllm.tool_parsers.qwen_xml_tool_grammar import adjust_qwen_xml_tool_request
from vllm.tool_parsers.structural_tag_registry import (
    get_enable_structured_outputs_in_reasoning,
    get_model_structural_tag,
)
from vllm.tool_parsers.utils import (
    _TYPE_ALIASES,
    _extract_tool_info,
    coerce_to_schema_type,
    extract_types_from_schema,
    find_tool_properties,
)

logger = init_logger(__name__)

# A markdown code fence starts at a line that begins with three or more
# backticks. The rest of the line may not hold a backtick, so an inline code
# span such as ```tool_call``` does not open a fence. A fence closes at a line
# of at least as many backticks and nothing else. Tag shaped text inside a
# fence is documentation, not a tool call. The pattern only takes the leading
# backticks; the scan checks the rest of the line, so tags that follow them on
# the same line are still seen.
_CODE_FENCE_PATTERN = r"^[ \t]*(`{3,})"


class _JSONObject(dict):
    """Keep pairs for top-level argument deduplication; nested dicts stay last-wins."""

    def __init__(self, pairs):
        super().__init__(pairs)
        self.pairs = pairs


class Qwen3CoderToolParser(ToolParser):
    supports_required_and_named: bool = not VLLM_ENFORCE_STRICT_TOOL_CALLING
    _allow_bare_function = True

    def __init__(self, tokenizer: TokenizerLike, tools: list[Tool] | None = None):
        super().__init__(tokenizer, tools)

        self.current_tool_name_sent: bool = False
        self.prev_tool_call_arr: list[dict] = []
        # Override base class type - we use string IDs for tool calls
        self.current_tool_id: str | None = None  # type: ignore
        self.streamed_args_for_tool: list[str] = []

        # Sentinel tokens for streaming mode
        self.tool_call_start_token: str = "<tool_call>"
        self.tool_call_end_token: str = "</tool_call>"
        self.tool_call_prefix: str = "<function="
        self.function_end_token: str = "</function>"
        self.parameter_prefix: str = "<parameter="
        self.parameter_end_token: str = "</parameter>"
        self.is_tool_call_started: bool = False
        self.failed_count: int = 0

        # Enhanced streaming state - reset for each new message
        self._reset_streaming_state()

        # Regex patterns
        self.tool_call_complete_regex = re.compile(
            r"<tool_call>(.*?)</tool_call>", re.DOTALL
        )
        self.tool_call_regex = re.compile(
            r"<tool_call>(.*?)</tool_call>|<tool_call>(.*?)$", re.DOTALL
        )
        self.tool_call_function_regex = re.compile(
            r"<function=(.*?)</function>|<function=(.*)$", re.DOTALL
        )
        self.tool_call_parameter_regex = re.compile(
            r"<parameter=(.*?)(?:</parameter>|(?=<parameter=)|(?=</function>)|$)",
            re.DOTALL,
        )

        if not self.model_tokenizer:
            raise ValueError(
                "The model tokenizer must be passed to the ToolParser "
                "constructor during construction."
            )

        self.tool_call_start_token_id = self.vocab.get(self.tool_call_start_token)
        self.tool_call_end_token_id = self.vocab.get(self.tool_call_end_token)

        # The fence markers and the tool call markers in one scan, so a fence
        # inside a call (an argument value with a code block) does not decide
        # whether a later call is a call.
        self._fence_or_call_re = re.compile(
            "|".join(
                re.escape(token)
                for token in (
                    self.tool_call_start_token,
                    self.tool_call_end_token,
                    self.tool_call_prefix,
                    self.function_end_token,
                )
            )
            + "|"
            + _CODE_FENCE_PATTERN,
            re.MULTILINE,
        )

        # An example call written inside an argument value.
        self._nested_call_re = re.compile(r"\s*" + re.escape(self.tool_call_prefix))
        # A line that starts with backticks: a code fence opens or closes.
        self._fence_line_re = re.compile(r"^[ \t]*(`{3,})(.*)$", re.MULTILINE)
        self._parameter_tag_re = re.compile(
            re.escape(self.parameter_prefix) + "|" + re.escape(self.parameter_end_token)
        )
        # A sibling function right after a closed one in the same block.
        self._sibling_function_re = re.compile(
            re.escape(self.function_end_token)
            + r"\s*"
            + re.escape(self.tool_call_prefix)
        )

        if self.tool_call_start_token_id is None or self.tool_call_end_token_id is None:
            raise RuntimeError(
                "Qwen3 XML Tool parser could not locate tool call start/end "
                "tokens in the tokenizer!"
            )

        logger.debug(
            "vLLM Successfully import tool parser %s !", self.__class__.__name__
        )

    def _generate_tool_call_id(self) -> str:
        """Generate a unique tool call ID."""
        return f"call_{uuid.uuid4().hex[:24]}"

    def _reset_streaming_state(self):
        """Reset all streaming state."""
        # The block cursor also advances over skipped whitespace-only blocks.
        self.current_tool_index = 0
        self.skipped_tool_blocks = 0
        self.content_search_start = 0
        self.is_tool_call_started = False
        self.header_sent = False
        self.current_tool_id = None
        self.current_function_name = None
        self.current_param_name = None
        self.current_param_value = ""
        self.param_count = 0
        self.in_param = False
        self.in_function = False
        self.accumulated_text = ""
        self.json_started = False
        self.json_closed = False
        # Store accumulated parameters for type conversion
        self.accumulated_params = {}
        self.streaming_request = None
        self.json_tool_calls_streamed = 0
        self._duplicate_params_warned: set[int] = set()
        self._string_param_start: int | None = None
        self._string_sent_to = 0
        self._string_tool_start = 0
        self._string_waiting_space = False
        self._has_streamed_string = False
        self._string_waiting_header = False
        self._fallback_text = ""
        self._content_chars_sent = 0
        # The stream wraps its calls in <tool_call>. Then a </function> waits
        # until the text after it shows whether it closes (_function_close).
        self._wrapped_calls = False

    def _current_call_index(self) -> int:
        """Keep emitted call indices dense while the block cursor skips empties."""
        return self.current_tool_index - self.skipped_tool_blocks

    def _skip_empty_tool_block(
        self, current_text: str, block_start_idx: int, block_end_idx: int
    ) -> DeltaMessage | None:
        self.current_tool_index += 1
        self.skipped_tool_blocks += 1
        self.content_search_start = block_end_idx + len(self.tool_call_end_token)
        # finish_streaming must not replay the skipped wrapper and whitespace.
        self._content_chars_sent += self.content_search_start - block_start_idx
        self.is_tool_call_started = False

        next_start = current_text.find(
            self.tool_call_start_token, self.content_search_start
        )
        if next_start != -1:
            tail = current_text[self.content_search_start : next_start]
            if not tail.strip():
                self._content_chars_sent += len(tail)
                return None
        else:
            tail = current_text[self.content_search_start :]
            held_prefix = self._trailing_tool_marker_prefix(current_text)
            if held_prefix:
                tail = tail[: -len(held_prefix)]
        # The existing feed loop will consume any following block iteratively.
        return DeltaMessage(content=tail) if tail else None

    def _convert_param_value(
        self, param_value: str, param_name: str, param_config: dict, func_name: str
    ) -> Any:
        """Convert parameter value based on its type in the schema."""
        if not isinstance(param_value, str):
            return param_value
        param_types = extract_types_from_schema(
            self._param_schema(param_name, param_config, func_name)
        )
        return coerce_to_schema_type(param_value, param_types)

    def _param_schema(self, name: str, config: dict, function_name: str) -> Any:
        """The schema of a parameter; an extra key takes additionalProperties."""
        if name in config:
            return config[name]
        extra = self._additional_properties(function_name)
        return extra if isinstance(extra, dict) else {}

    def _bare_json_range(self, text: str, header_start: int) -> tuple[int, int] | None:
        """Return the span of a bare JSON object after a function header.

        A JSON object that is still being written covers the rest of the text.
        Tag shaped text inside its strings is argument data, not markup.
        """
        header_end = text.find(">", header_start)
        if header_end == -1:
            return None
        return self._json_range(text, header_end + 1)

    def _json_range(self, text: str, start: int) -> tuple[int, int] | None:
        """Return the span of a JSON object at ``start``, after whitespace."""
        while start < len(text) and text[start].isspace():
            start += 1
        if not text.startswith("{", start):
            return None
        try:
            return start, json.JSONDecoder().raw_decode(text, start)[1]
        except json.JSONDecodeError as error:
            # A prefix that may still grow into a valid object fails only at
            # its unfinished tail, so no tag follows the error; keep it masked
            # to the end. A bad object is left to the completion fallback.
            if error.msg.startswith("Unterminated") or "<" not in text[error.pos :]:
                return start, len(text)
            return None

    def _function_close_state(
        self, text: str, position: int, *, complete: bool
    ) -> bool | None:
        """Whether the ``</function>`` at ``position`` closes its function.

        Inside a ``<tool_call>`` it does only when ``</tool_call>`` or a
        sibling ``<function=`` follows, or the text ends there. Otherwise it
        is argument text, such as source code that names the tag. Returns None
        while streaming when the lookahead has not arrived yet.
        """
        after = position + len(self.function_end_token)
        while after < len(text) and text[after].isspace():
            after += 1
        markers = (self.tool_call_end_token, self.tool_call_prefix)
        # Only the next few characters decide; do not copy the rest.
        rest = text[after : after + max(map(len, markers))]
        if not rest:
            return True if complete else None
        if rest.startswith(markers):
            return True
        if not complete and any(marker.startswith(rest) for marker in markers):
            return None
        return False

    def _function_close(self, mask: str, start: int) -> int:
        """Return the first ``</function>`` at or after ``start`` that closes.

        Literal closes are already blanked in ``mask``. While streaming a
        wrapped call, a close whose lookahead has not arrived yet is not one
        (-1): it may still turn out to be argument text.
        """
        position = mask.find(self.function_end_token, start)
        if (
            position != -1
            and self._wrapped_calls
            and self._function_close_state(mask, position, complete=False) is None
        ):
            return -1
        return position

    def _example_fence_close(
        self,
        text: str,
        body_start: int,
        start: int,
        ranges: list[tuple[int, int]],
    ) -> int:
        """Where the code fence holding an example call at start closes, or -1.

        The fence is the one still open at start in the argument value that
        holds the example, which starts after the last parameter tag from
        body_start that starts a parameter, outside the protected ranges.
        Without one, the next fence line closes the example. A fence closes on
        a line of at least as many backticks and nothing else, as outside
        calls.
        """
        header_end = text.find(">", body_start, start)
        tag = start
        while True:
            tag = text.rfind(self.parameter_prefix, body_start, tag)
            if tag == -1:
                break
            if any(a <= tag < b for a, b in ranges):
                continue
            # A parameter tag starts a line, follows a close, or follows the
            # function header; one inside a line of text is argument text.
            line_start = text.rfind("\n", 0, tag) + 1
            if (
                not text[line_start:tag].strip()
                or text[:tag].rstrip().endswith(self.parameter_end_token)
                or not text[header_end + 1 : tag].strip()
            ):
                break
        if tag != -1:
            header_end = text.find(">", tag, start)
            body_start = tag if header_end == -1 else header_end + 1
        ticks = ""
        # The value starts a line: slice it so that ^ matches there.
        for line in self._fence_line_re.finditer(text[body_start:start]):
            if not ticks:
                if "`" not in line.group(2):
                    ticks = line.group(1)
            elif len(line.group(1)) >= len(ticks) and not line.group(2).strip():
                ticks = ""
        for line in self._fence_line_re.finditer(text, start):
            if len(line.group(1)) >= len(ticks) and not line.group(2).strip():
                return line.start()
        return -1

    def _unopened_parameter_close(self, text: str, start: int, end: int) -> int:
        """The first </parameter> in text[start:end] that no parameter tag there
        opened, or -1. It closes the argument value an example is written in.
        """
        depth = 0
        for tag in self._parameter_tag_re.finditer(text, start, end):
            if tag.group() == self.parameter_prefix:
                depth += 1
            elif depth:
                depth -= 1
            else:
                return tag.start()
        return -1

    def _protected_ranges(
        self, text: str, *, complete: bool = True
    ) -> list[tuple[int, int]]:
        """Return the ranges of text whose tags are not tool call markup.

        These are markdown code fences, which hold documentation, bare JSON
        argument objects, whose strings may hold any text, and tool call tags
        written inside an XML argument value. Fences are only looked for
        outside calls, so a code block in an argument value does not decide
        whether a later call is a call.
        """
        markers = ("```", self.tool_call_prefix, self.tool_call_start_token)
        if all(marker not in text for marker in markers):
            return []
        ranges: list[tuple[int, int]] = []
        depth = 0
        in_function = False
        # A function inside <tool_call> whose close has not been seen yet.
        in_wrapped_function = False
        wrapped_body_start = 0
        opened: tuple[int, str] | None = None
        skip_until = 0
        for match in self._fence_or_call_re.finditer(text):
            if match.start() < skip_until:
                continue
            token = match.group()
            ticks = match.group(1)
            if ticks is not None:
                line_end = text.find("\n", match.end())
                rest = text[match.end() : None if line_end == -1 else line_end]
            if opened is not None:
                if (
                    ticks is not None
                    and len(ticks) >= len(opened[1])
                    and not rest.strip()
                ):
                    ranges.append((opened[0], match.end()))
                    opened = None
            elif ticks is not None:
                if depth == 0 and not in_function and "`" not in rest:
                    opened = (match.start(), ticks)
            elif in_wrapped_function and token == self.tool_call_start_token:
                # A call cannot open inside an argument value. A whole example
                # call written there is argument text up to its own close.
                # The example cannot close past the fence it is written in.
                end = match.end()
                if self._nested_call_re.match(text, end):
                    fence = self._example_fence_close(
                        text, wrapped_body_start, match.start(), ranges
                    )
                    limit = len(text) if fence == -1 else fence
                    # Nor past the argument value it is written in.
                    value_end = self._unopened_parameter_close(text, end, limit)
                    if value_end != -1:
                        limit = value_end
                    close = text.find(self.tool_call_end_token, end, limit)
                    if close != -1:
                        end = close + len(self.tool_call_end_token)
                    elif not complete and limit == len(text):
                        # Until then it runs to the end, short of a
                        # </parameter> that has not fully arrived.
                        tail = self.parameter_end_token
                        end = len(text) - next(
                            (
                                n
                                for n in range(len(tail) - 1, 0, -1)
                                if text.endswith(tail[:n])
                            ),
                            0,
                        )
                ranges.append((match.start(), end))
                skip_until = end
            elif in_wrapped_function and token == self.tool_call_end_token:
                # For a function whose </function> is missing, the wrapper
                # closes the call after a complete argument, or when no
                # argument value is open at all.
                before = match.start()
                while before > 0 and text[before - 1].isspace():
                    before -= 1
                if text.endswith(self.parameter_end_token, 0, before) or (
                    text.find(self.parameter_prefix, wrapped_body_start, before) == -1
                ):
                    in_wrapped_function = False
                    depth = max(0, depth - 1)
                else:
                    ranges.append(match.span())
            elif in_wrapped_function and token == self.function_end_token:
                closes = self._function_close_state(
                    text, match.start(), complete=complete
                )
                if closes is False:
                    ranges.append(match.span())
                else:
                    in_wrapped_function = False
            elif token == self.tool_call_start_token:
                depth += 1
                # A JSON call body may hold any tag in its strings.
                json_range = self._json_range(text, match.end())
                if json_range is not None:
                    ranges.append(json_range)
                    skip_until = json_range[1]
            elif token == self.tool_call_end_token:
                depth = max(0, depth - 1)
            elif token == self.function_end_token:
                in_function = False
            else:
                if depth == 0:
                    line_start = text.rfind("\n", 0, match.start()) + 1
                    if text[line_start : match.start()].strip():
                        continue
                    in_function = True
                else:
                    in_wrapped_function = True
                    wrapped_body_start = match.end()
                json_range = self._bare_json_range(text, match.end())
                if json_range is not None:
                    ranges.append(json_range)
                    skip_until = json_range[1]
        if opened is not None:
            ranges.append((opened[0], len(text)))
        return ranges

    def _mask_protected(self, text: str, *, complete: bool = True) -> str:
        """Blank out the protected ranges, keeping every other index in place.

        Use the result to find tool call candidates; read their content from
        the original text. Pass ``complete=False`` for streamed text that may
        still grow.
        """
        parts: list[str] = []
        last = 0
        for start, end in self._protected_ranges(text, complete=complete):
            parts.append(text[last:start])
            parts.append(re.sub(r"[^\n]", " ", text[start:end]))
            last = end
        if not parts:
            return text
        parts.append(text[last:])
        return "".join(parts)

    def _parameter_start_positions(
        self,
        text: str,
        param_config: dict,
        function_name: str,
    ) -> list[int]:
        """Find parameter tags without treating inline code as markup.

        Qwen's wire format puts parameter tags on structural boundaries. Tool
        values, especially code and JSON passed to Write/Edit, may themselves
        contain strings such as ``<parameter=x>``. A raw substring scan treats
        those literals as new arguments and corrupts the tool call.

        Unknown names are ignored when a schema is available, and so is a name
        already seen right after a mid-line close: both are written inside a
        string value, as in ``</parameter><parameter=x>``. Ported from
        1CatAI/1Cat-vLLM#1684. A schema that sets ``additionalProperties``
        still accepts an unknown name after a close.
        """
        extra_after_close = self._allows_extra_params(function_name)
        positions: list[int] = []
        seen_names: set[str] = set()
        search_idx = 0
        while True:
            position = text.find(self.parameter_prefix, search_idx)
            if position == -1:
                break
            search_idx = position + len(self.parameter_prefix)

            name_end = text.find(">", search_idx)
            if name_end == -1:
                break
            name = text[search_idx:name_end]

            line_start = text.rfind("\n", 0, position) + 1
            at_line_boundary = not text[line_start:position].strip()
            after_close = text[:position].rstrip().endswith(self.parameter_end_token)
            after_function_header = False
            if not positions:
                function_start = text.rfind(self.tool_call_prefix, 0, position)
                if function_start != -1:
                    function_header_end = text.find(">", function_start)
                    after_function_header = (
                        function_header_end != -1
                        and not text[function_header_end + 1 : position].strip()
                    )
                elif not text[:position].strip():
                    after_function_header = True

            is_structural = at_line_boundary or after_close or after_function_header
            if not is_structural:
                continue
            if (
                param_config
                and name not in param_config
                and not after_function_header
                and not (extra_after_close and after_close)
            ):
                continue
            if not at_line_boundary and after_close and name in seen_names:
                continue
            seen_names.add(name)
            positions.append(position)
        return positions

    def _find_structural_parameter_end(
        self,
        text: str,
        *,
        value_start: int,
        next_parameter_start: int | None,
        container_end: int | None,
        allow_text_end: bool,
    ) -> int | None:
        """Return a closing tag only when its suffix is structural.

        Literal ``</parameter>`` text is common in generated XML and source
        files. It closes the current value only when followed by the next real
        parameter, the function/tool boundary, or (for a complete non-streamed
        body) the end of the text. Streaming deliberately waits for that one-
        token lookahead instead of publishing a value that may later truncate.
        """
        search_idx = value_start
        limit = next_parameter_start
        if limit is None:
            limit = container_end
        if limit is None:
            limit = len(text)

        while True:
            position = text.find(self.parameter_end_token, search_idx)
            if position == -1 or position >= limit:
                return None
            suffix = position + len(self.parameter_end_token)
            while suffix < len(text) and text[suffix].isspace():
                suffix += 1
            if next_parameter_start is not None and suffix == next_parameter_start:
                return position
            if container_end is not None and suffix == container_end:
                return position
            if allow_text_end and suffix == len(text):
                return position
            search_idx = position + len(self.parameter_end_token)

    def _additional_properties(self, function_name: str) -> Any:
        for tool in self.tools or []:
            name, params = _extract_tool_info(tool)
            if name == function_name:
                return (params or {}).get("additionalProperties", False)
        return False

    def _allows_extra_params(self, function_name: str) -> bool:
        return self._additional_properties(function_name) is not False

    def _is_declared_tool(self, name: str) -> bool:
        tools = self.streaming_request.tools if self.streaming_request else self.tools
        return not tools or any(
            _extract_tool_info(tool)[0] == name
            for tool in tools
            if isinstance(tool, (ChatCompletionToolsParam, FunctionTool))
        )

    def _parse_xml_function_call(
        self, function_call_str: str, *, warn_duplicates: bool = True
    ) -> ToolCall | None:
        # Extract function name
        end_index = function_call_str.find(">")
        # If there's no ">" character, this is not a valid xml function call
        if end_index == -1:
            return None
        function_name = function_call_str[:end_index]
        if not self._is_declared_tool(function_name):
            return None
        param_config = find_tool_properties(self.tools, function_name)
        parameters = function_call_str[end_index + 1 :]
        # Some generations write the arguments as one JSON object instead of
        # using <parameter=...> tags.
        bare_arguments = self._parse_bare_json_body(parameters)
        if bare_arguments is not None:
            return ToolCall(
                type="function",
                function=FunctionCall(name=function_name, arguments=bare_arguments),
            )
        param_dict = {}
        # Find the tags in the masked body, as the stream does: tags in an
        # example call written in an argument value are argument text.
        wrapper = self.tool_call_start_token + self.tool_call_prefix
        masked = self._mask_protected(wrapper + function_call_str)
        masked = masked[len(wrapper) + end_index + 1 :]
        param_starts = self._parameter_start_positions(
            masked, param_config, function_name
        )
        for param_index, position in enumerate(param_starts):
            name_start = position + len(self.parameter_prefix)
            name_end = parameters.find(">", name_start)
            if name_end == -1:
                continue
            param_name = parameters[name_start:name_end]
            if param_name in param_dict:
                if warn_duplicates:
                    logger.warning(
                        "Ignoring duplicate tool parameter %r (first value wins)",
                        param_name,
                    )
                continue
            value_start = name_end + 1
            next_start = (
                param_starts[param_index + 1]
                if param_index + 1 < len(param_starts)
                else None
            )
            value_end = self._find_structural_parameter_end(
                masked,
                value_start=value_start,
                next_parameter_start=next_start,
                container_end=len(parameters),
                allow_text_end=True,
            )
            if value_end is None:
                value_end = next_start if next_start is not None else len(parameters)
            param_value = parameters[value_start:value_end]
            # Remove prefix and trailing \n
            if param_value.startswith("\n"):
                param_value = param_value[1:]
            if param_value.endswith("\n"):
                param_value = param_value[:-1]

            param_dict[param_name] = self._convert_param_value(
                param_value, param_name, param_config, function_name
            )
        return ToolCall(
            type="function",
            function=FunctionCall(
                name=function_name, arguments=json.dumps(param_dict, ensure_ascii=False)
            ),
        )

    def _parse_bare_json_body(self, body: str) -> str | None:
        """Return the arguments of a bare JSON body, or None for the XML form."""
        body = body.strip()
        if not body.startswith("{"):
            return None
        try:
            parsed = json.loads(body, object_pairs_hook=_JSONObject)
        except json.JSONDecodeError:
            return None
        return json.dumps(self._first_wins(parsed), ensure_ascii=False)

    def _first_wins(self, arguments: _JSONObject) -> dict:
        """Keep the first value of a duplicated argument name."""
        first_arguments = {}
        for param_name, value in arguments.pairs:
            if param_name in first_arguments:
                logger.warning(
                    "Ignoring duplicate tool parameter %r (first value wins)",
                    param_name,
                )
                continue
            first_arguments[param_name] = value
        return first_arguments

    def _parse_json_function_call(self, payload: str) -> ToolCall | None:
        """Parse the alternate Qwen/OpenCode JSON body inside ``<tool_call>``.

        Some Qwen coding prompts teach ``{"name": ..., "arguments": ...}``
        while the native model template teaches XML ``<function=...>``.  The
        wrapper token is unambiguous, so accepting the JSON body keeps both
        clients interoperable without treating arbitrary assistant JSON as a
        tool call.
        """
        try:
            raw_call = json.loads(payload.strip(), object_pairs_hook=_JSONObject)
        except (TypeError, json.JSONDecodeError):
            return None
        if not isinstance(raw_call, dict):
            return None

        name = raw_call.get("name")
        arguments = raw_call.get("arguments", {})
        if not isinstance(name, str) or not name:
            return None
        if not self._is_declared_tool(name):
            return None
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments, object_pairs_hook=_JSONObject)
            except json.JSONDecodeError:
                return None
        if not isinstance(arguments, dict):
            return None
        if isinstance(arguments, _JSONObject):
            arguments = self._first_wins(arguments)

        return ToolCall(
            type="function",
            function=FunctionCall(
                name=name,
                arguments=json.dumps(arguments, ensure_ascii=False),
            ),
        )

    def _get_json_function_calls(
        self, model_output: str, masked: str
    ) -> list[ToolCall]:
        calls: list[ToolCall] = []
        for match in self.tool_call_complete_regex.finditer(masked):
            parsed = self._parse_json_function_call(
                model_output[match.start(1) : match.end(1)]
            )
            if parsed is not None:
                calls.append(parsed)
        return calls

    def _get_function_calls(
        self, model_output: str, masked: str
    ) -> list[str | ToolCall | None]:
        # Find the calls in the masked text, then read them from the original:
        # a fence or a JSON string inside an argument value stays intact.
        raw_tool_calls = [
            (match.start(group), match.end(group), group == 1)
            for match in self.tool_call_regex.finditer(masked)
            for group in (1 if match.group(1) else 2,)
        ]

        # Back-off strategy if no tool_call tags found
        if not raw_tool_calls and self._allow_bare_function:
            return [
                model_output[match.start(1) : match.end(1)]
                for match in re.finditer(
                    r"^[^\S\n]*<function=(.*?)</function>",
                    masked,
                    re.MULTILINE | re.DOTALL,
                )
            ]

        # Each block holds XML functions or one JSON call, kept in block order.
        calls: list[str | ToolCall | None] = []
        for start, end, closed in raw_tool_calls:
            functions = [
                model_output[match.start(group) : match.end(group)]
                for match in self.tool_call_function_regex.finditer(masked, start, end)
                for group in (1 if match.group(1) else 2,)
            ]
            if functions:
                calls.extend(functions)
            elif closed:
                calls.append(self._parse_json_function_call(model_output[start:end]))
        return calls

    def _tool_start_positions(self, text: str) -> list[int]:
        """Find the call starts in the masked text.

        A ``<tool_call>`` block may hold several sibling functions; each one
        after the first starts its own call, as in the non-streaming path.
        """
        positions: list[int] = []
        idx = 0
        while True:
            idx = text.find(self.tool_call_start_token, idx)
            if idx == -1:
                break
            positions.append(idx)
            block_end = text.find(self.tool_call_end_token, idx)
            block = text[idx : None if block_end == -1 else block_end]
            positions.extend(
                idx + match.end() - len(self.tool_call_prefix)
                for match in self._sibling_function_re.finditer(block)
            )
            idx += len(self.tool_call_start_token)

        # Qwen3-Coder can emit a bare <function=...> block without the
        # surrounding <tool_call> tag. Non-streaming already falls back to this
        # format; keep streaming behavior consistent.
        if not positions and self._allow_bare_function:
            positions = [
                match.end() - len(self.tool_call_prefix)
                for match in re.finditer(r"^[^\S\n]*<function=", text, re.MULTILINE)
            ]
        return positions

    def _trailing_tool_marker_prefix(self, text: str) -> str:
        """Return the unfinished suffix of a possible tool-call marker."""
        markers: tuple[str, ...] = (self.tool_call_start_token,)
        if self._allow_bare_function:
            markers += (self.tool_call_prefix,)
        for marker in markers:
            max_len = min(len(marker) - 1, len(text))
            for prefix_len in range(max_len, 0, -1):
                if text.endswith(marker[:prefix_len]):
                    return marker[:prefix_len]
        return ""

    def _pending_tool_marker_delta_prefix(
        self, previous_text: str, current_text: str, delta_text: str
    ) -> str | None:
        """Hold only an unfinished marker prefix without dropping plain text.

        A streamed ``<`` may be the first token of ``<tool_call>`` or a
        normal HTML tag. The old code held the prefix but emitted only the
        next delta when it stopped matching a marker, permanently dropping
        the ``<``. Reconstruct the previously held suffix before emitting the
        newly confirmed non-tool text.
        """
        previous_prefix = self._trailing_tool_marker_prefix(previous_text)
        current_prefix = self._trailing_tool_marker_prefix(current_text)
        if not previous_prefix and not current_prefix:
            return None

        pending_and_delta = previous_prefix + delta_text
        if current_prefix:
            return pending_and_delta[: -len(current_prefix)]
        return pending_and_delta

    def _function_end(self, mask: str, start: int) -> int:
        """Return where the function ends: its close tag or its wrapper's."""
        function_end = mask.find(self.function_end_token, start)
        tool_end = mask.find(self.tool_call_end_token, start)
        if function_end != -1 and (tool_end == -1 or function_end < tool_end):
            return self._function_close(mask, start)
        return tool_end

    def _function_body_span(self, mask: str) -> tuple[int, int]:
        """Return the span of the body of the first function in the text."""
        func_start = mask.find(self.tool_call_prefix)
        header_end = mask.find(">", func_start)
        end = self._function_end(mask, header_end)
        return header_end + 1, len(mask) if end == -1 else end

    def _complete_unstreamed_arguments(self, tool_text: str, mask: str) -> str | None:
        """Arguments of a function that closed before any of them were sent."""
        if self.streamed_args_for_tool[self._current_call_index()]:
            return None
        func_start = mask.find(self.tool_call_prefix) + len(self.tool_call_prefix)
        func_content_end = self._function_end(mask, func_start)
        if func_content_end == -1:
            return None
        parsed_tool = self._parse_xml_function_call(
            tool_text[func_start:func_content_end]
        )
        return parsed_tool.function.arguments if parsed_tool is not None else None

    def _finish_streaming_function(self, tool_text: str, tool_mask: str) -> None:
        """Finalize one streamed XML function and its JSON argument state."""
        self.json_closed = True

        func_start = tool_text.find(self.tool_call_prefix) + len(self.tool_call_prefix)
        func_content_end = self._function_end(tool_mask, func_start)
        if func_content_end != -1:
            func_content = tool_text[func_start:func_content_end]
            try:
                parsed_tool = self._parse_xml_function_call(
                    func_content, warn_duplicates=False
                )
                if parsed_tool and self._current_call_index() < len(
                    self.prev_tool_call_arr
                ):
                    self.prev_tool_call_arr[self._current_call_index()]["arguments"] = (
                        parsed_tool.function.arguments
                    )
            except Exception:
                logger.debug(
                    "Failed to parse tool call during streaming: %s",
                    tool_text,
                    exc_info=True,
                )

        if self._current_call_index() < len(self.streamed_args_for_tool):
            self.streamed_args_for_tool[self._current_call_index()] += "}"
        else:
            logger.warning(
                "streamed_args_for_tool out of sync: index=%d len=%d",
                self._current_call_index(),
                len(self.streamed_args_for_tool),
            )

        self.in_function = False
        self.accumulated_params = {}

    def _extract_json_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        masked_text: str,
    ) -> DeltaMessage | None:
        """Emit complete alternate-format JSON calls as atomic deltas.

        Buffering until ``</tool_call>`` deliberately favors correctness over
        partial display: downstream agents must never observe malformed JSON
        arguments and then persist that broken call into the next turn.
        """
        matches = list(self.tool_call_complete_regex.finditer(masked_text))
        if self.json_tool_calls_streamed >= len(matches):
            return None
        # Calls keep block order: a block after the cursor waits for the XML
        # calls before it.
        starts = self._tool_start_positions(masked_text)
        cursor = (
            starts[self.current_tool_index]
            if self.current_tool_index < len(starts)
            else len(masked_text)
        )

        deltas: list[DeltaToolCall] = []
        first_new_match = None
        consumed = self.json_tool_calls_streamed
        for match_index in range(self.json_tool_calls_streamed, len(matches)):
            match = matches[match_index]
            if match.start() > cursor:
                break
            consumed = match_index + 1
            body = current_text[match.start(1) : match.end(1)]
            parsed = self._parse_json_function_call(body)
            if parsed is None:
                # The mask blanks a JSON object, so read emptiness from the
                # text and look for an XML header in the mask.
                if (
                    match.start() == cursor
                    and body.strip()
                    and self.tool_call_prefix
                    not in masked_text[match.start(1) : match.end(1)]
                ):
                    # A JSON block that is not a call: move the cursor on. An
                    # empty block is left to _skip_empty_tool_block.
                    self.current_tool_index += 1
                    self.skipped_tool_blocks += 1
                    cursor = (
                        starts[self.current_tool_index]
                        if self.current_tool_index < len(starts)
                        else len(masked_text)
                    )
                continue
            if first_new_match is None:
                first_new_match = match

            call_index = len(self.prev_tool_call_arr)
            call_id = self._generate_tool_call_id()
            arguments = parsed.function.arguments
            self.prev_tool_call_arr.append(
                {
                    "name": parsed.function.name,
                    "arguments": arguments,
                }
            )
            self.streamed_args_for_tool.append(arguments)
            deltas.append(
                DeltaToolCall(
                    index=call_index,
                    id=call_id,
                    function=DeltaFunctionCall(
                        name=parsed.function.name,
                        arguments=arguments,
                    ),
                    type="function",
                )
            )

        # Complete wrappers, including malformed ones, are consumed once.
        self.json_tool_calls_streamed = consumed
        if not deltas:
            return None

        self.is_tool_call_started = False
        self.header_sent = False
        self.in_function = False
        self.json_started = True
        self.json_closed = True

        content = None
        if first_new_match is not None and first_new_match.start() > len(previous_text):
            content = current_text[len(previous_text) : first_new_match.start()]
            if not content:
                content = None
        return DeltaMessage(content=content, tool_calls=deltas)

    def extract_tool_calls(
        self,
        model_output: str,
        request: ChatCompletionRequest,
    ) -> ExtractedToolCallInformation:
        # Tag shaped text inside a code fence is documentation, not a call.
        return self._extract_tool_calls(
            model_output, self._mask_protected(model_output), request
        )

    def _extract_tool_calls(
        self,
        model_output: str,
        parse_text: str,
        request: ChatCompletionRequest,
    ) -> ExtractedToolCallInformation:
        self.streaming_request = request
        # Quick check to avoid unnecessary processing
        if self.tool_call_prefix not in parse_text:
            json_tool_calls = self._get_json_function_calls(model_output, parse_text)
            if json_tool_calls:
                self.prev_tool_call_arr = [
                    {
                        "name": call.function.name,
                        "arguments": call.function.arguments,
                    }
                    for call in json_tool_calls
                ]
                content_index = parse_text.find(self.tool_call_start_token)
                content = model_output[:content_index]
                return ExtractedToolCallInformation(
                    tools_called=True,
                    tool_calls=json_tool_calls,
                    content=content if content else None,
                )
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )

        try:
            function_calls = self._get_function_calls(model_output, parse_text)
            if len(function_calls) == 0:
                return ExtractedToolCallInformation(
                    tools_called=False, tool_calls=[], content=model_output
                )

            tool_calls = [
                self._parse_xml_function_call(call) if isinstance(call, str) else call
                for call in function_calls
            ]
            # Populate prev_tool_call_arr for serving layer to set finish_reason
            self.prev_tool_call_arr.clear()  # Clear previous calls
            for tool_call in tool_calls:
                if tool_call:
                    self.prev_tool_call_arr.append(
                        {
                            "name": tool_call.function.name,
                            "arguments": tool_call.function.arguments,
                        }
                    )

            # Extract content before tool calls
            content_index = parse_text.find(self.tool_call_start_token)
            idx = next(iter(self._tool_start_positions(parse_text)), -1)
            content_index = content_index if content_index >= 0 else idx
            content = model_output[:content_index]  # .rstrip()
            valid_tool_calls = [tc for tc in tool_calls if tc is not None]
            if not valid_tool_calls:
                return ExtractedToolCallInformation(
                    tools_called=False, tool_calls=[], content=model_output
                )
            return ExtractedToolCallInformation(
                tools_called=(len(valid_tool_calls) > 0),
                tool_calls=valid_tool_calls,
                content=content if content else None,
            )

        except Exception:
            logger.exception("Error in extracting tool call from response.")
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )

    def _is_string_param(self, name: str, config: dict, function_name: str) -> bool:
        types = extract_types_from_schema(
            self._param_schema(name, config, function_name)
        )
        return {
            _TYPE_ALIASES.get(t.strip().lower(), t.strip().lower()) for t in types
        } == {"string"}

    def _safe_string_end(self, text: str, start: int) -> tuple[int, bool]:
        """Hold the earliest unresolved structural suffix, not just the last <.

        A literal </parameter> is released only when lookahead disproves a
        structural close. Retain all whitespace after a possible close. This
        intentionally cannot promise bounded silence for ambiguous input.
        """
        markers = (
            self.parameter_end_token,
            self.function_end_token,
            self.tool_call_end_token,
            self.parameter_prefix,
        )
        search = start
        while (position := text.find("<", search)) != -1:
            suffix = text[position:]
            if any(marker.startswith(suffix) for marker in markers):
                return position, False
            if suffix.startswith(self.function_end_token):
                return position, self._function_close(text, position) != -1
            if suffix.startswith(self.tool_call_end_token):
                return position, True
            if suffix.startswith(self.parameter_prefix):
                end = text.find(">", position)
                if end == -1:
                    line_start = text.rfind("\n", 0, position) + 1
                    if text[line_start:position].strip() and not text[
                        :position
                    ].rstrip().endswith(self.parameter_end_token):
                        # Mid-line and not after a close tag, so it can never
                        # be a real tag (see _parameter_start_positions).
                        search = position + len(self.parameter_prefix)
                        continue
                    self._string_waiting_header = True
                    return position, False
                # Preserve the existing inline-code and unknown-name rules.
                config = find_tool_properties(
                    self.tools, self.current_function_name or ""
                )
                if position in self._parameter_start_positions(
                    text, config, self.current_function_name or ""
                ):
                    return position, True
                # A literal prefix is ordinary value text. Keep scanning right
                # after it: the next ">" may belong to the real close tag.
                search = position + len(self.parameter_prefix)
                continue
            if suffix.startswith(self.parameter_end_token):
                after = position + len(self.parameter_end_token)
                while after < len(text) and text[after].isspace():
                    after += 1
                rest = text[after:]
                if not rest or any(marker.startswith(rest) for marker in markers):
                    self._string_waiting_space = not rest
                    return position, False
                if rest.startswith(self.parameter_prefix):
                    if ">" not in rest:
                        self._string_waiting_header = True
                        return position, False
                    return position, True
                if rest.startswith(self.function_end_token):
                    return position, self._function_close(text, after) != -1
                if rest.startswith(self.tool_call_end_token):
                    return position, True
            search = position + 1
        # The final parser removes exactly one trailing LF. Keep it until we
        # know whether it is the end of the value.
        return len(text) - int(text.endswith("\n")), False

    def _string_fragment(
        self,
        tool_text: str,
        tool_mask: str,
        value_start: int,
        value_end: int | None,
        name: str,
    ) -> str:
        fragments = []
        if self._string_param_start is None:
            self._has_streamed_string = True
            self._string_param_start = value_start
            self._string_sent_to = value_start
            if (
                self._string_sent_to < len(tool_text)
                and tool_text[self._string_sent_to] == "\n"
            ):
                self._string_sent_to += 1
            separator = ", " if self.accumulated_params else ""
            fragments.append(separator + json.dumps(name, ensure_ascii=False) + ': "')
        # A value can start in a later delta, so defer its leading LF decision.
        if (
            self._string_sent_to == value_start
            and value_start < len(tool_text)
            and tool_text[value_start] == "\n"
        ):
            self._string_sent_to += 1
        if value_end is None:
            safe_end, _ = self._safe_string_end(tool_mask, self._string_sent_to)
            if (
                safe_end < len(tool_text)
                and safe_end > 0
                and tool_text[safe_end - 1] == "\n"
            ):
                safe_end -= 1
        else:
            safe_end = value_end - int(tool_text[value_start:value_end].endswith("\n"))
        safe_end = max(self._string_sent_to, safe_end)
        piece = tool_text[self._string_sent_to : safe_end]
        fragments.append(json.dumps(piece, ensure_ascii=False)[1:-1])
        self._string_sent_to = safe_end
        if value_end is not None:
            fragments.append('"')
            self._string_param_start = None
            self._string_waiting_space = False
            self._string_waiting_header = False
        return "".join(fragments)

    def _record_string_delta(self, fragment: str) -> DeltaMessage | None:
        if not fragment:
            return None
        index = self._current_call_index()
        self.streamed_args_for_tool[index] += fragment
        # During length truncation expected state is the real JSON prefix,
        # never stale {} and never an invented closed/successful call.
        self.prev_tool_call_arr[index]["arguments"] = self.streamed_args_for_tool[index]
        return DeltaMessage(
            tool_calls=[
                DeltaToolCall(
                    index=index,
                    function=DeltaFunctionCall(arguments=fragment),
                )
            ]
        )

    def _mask_streaming_tool_calls(
        self,
        text: str,
        token_ids: Sequence[int],
        request: ChatCompletionRequest,
    ) -> str:
        return self._mask_protected(text, complete=False)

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
        result = DeltaMessage()
        calls: dict[int, DeltaToolCall] = {}
        initial_previous_text = previous_text
        # Tag shaped text in a fence or a JSON argument is not markup. Work
        # out the masked text once for this delta and hand it down.
        masked_text = self._mask_streaming_tool_calls(
            current_text, current_token_ids, request
        )
        tool_starts = self._tool_start_positions(masked_text)
        # Like ParserEngine's feed loop, consume every available transition.
        # A delta may contain the opener, several calls and their closing tags.
        while True:
            before = self._streaming_progress()
            delta = self._extract_tool_calls_streaming(
                previous_text,
                current_text,
                delta_text,
                previous_token_ids,
                current_token_ids,
                delta_token_ids,
                request,
                masked_text,
            )
            if delta is not None:
                if delta.content is not None:
                    result.content = (result.content or "") + delta.content
                for call in delta.tool_calls:
                    if call.index not in calls:
                        calls[call.index] = call
                    elif call.function is not None:
                        function = calls[call.index].function
                        assert function is not None
                        function.arguments = (function.arguments or "") + (
                            call.function.arguments or ""
                        )
                if delta.tool_calls and self.header_sent and not self.json_started:
                    tool_start = tool_starts[self.current_tool_index]
                    function_start = current_text.find(
                        self.tool_call_prefix, tool_start
                    )
                    header_end = current_text.find(">", function_start)
                    if (
                        function_start < len(initial_previous_text)
                        and not current_text[header_end + 1 :].strip()
                    ):
                        # Keep an existing incremental header-only event. A
                        # new opener/body burst still drains in this delta.
                        break
            resume_content = (
                self.current_tool_index > before[0]
                and not self.is_tool_call_started
                and self.current_function_name is not None
                and not self._is_declared_tool(self.current_function_name)
                and self.content_search_start < len(current_text)
            )
            if before == self._streaming_progress() or (
                self.current_tool_index >= len(tool_starts) and not resume_content
            ):
                break
            # Revisit the buffer without replaying its prefix or resetting state.
            if resume_content:
                previous_text = current_text[: self.content_search_start]
                delta_text = current_text[self.content_search_start :]
            else:
                previous_text = current_text
            previous_token_ids = current_token_ids
        result.tool_calls = list(calls.values())
        if self.in_function and self._current_call_index() < len(
            self.prev_tool_call_arr
        ):
            # An unfinished XML call has only the bytes already emitted, not
            # the placeholder {}. Chat must not invent a closing brace on length.
            self.prev_tool_call_arr[self._current_call_index()]["arguments"] = (
                self.streamed_args_for_tool[self._current_call_index()]
            )
        # Track consumed text, including skipped empty blocks, so the literal
        # fallback flushes only the rest, including partial marker suffixes.
        self._fallback_text = current_text
        if result is not None and result.content:
            self._content_chars_sent += len(result.content)
        return result if result.content is not None or result.tool_calls else None

    def _streaming_progress(
        self,
    ) -> tuple[int, bool, bool, bool, bool, bool, int, int, int]:
        return (
            self.current_tool_index,
            self.is_tool_call_started,
            self.header_sent,
            self.in_function,
            self.json_started,
            self.json_closed,
            self.param_count,
            self._string_sent_to,
            self.json_tool_calls_streamed,
        )

    def _finish_held_function(self) -> DeltaMessage | None:
        """Close a streamed XML function whose close tag ended the text.

        While streaming, that close waited for the text after it; now that the
        text is complete it closes. Send the arguments not sent yet.
        """
        masked = self._get_final_stream_mask()
        starts = self._tool_start_positions(masked)
        start = starts[self.current_tool_index]
        end = (
            starts[self.current_tool_index + 1]
            if self.current_tool_index + 1 < len(starts)
            else len(masked)
        )
        tool_text = self._fallback_text[start:end]
        tool_mask = masked[start:end]
        func_start = tool_mask.find(self.tool_call_prefix) + len(self.tool_call_prefix)
        func_end = self._function_end(tool_mask, func_start)
        if func_end == -1:
            return None
        parsed = self._parse_xml_function_call(
            tool_text[func_start:func_end], warn_duplicates=False
        )
        if parsed is None:
            return None
        index = self._current_call_index()
        arguments = parsed.function.arguments
        sent = self.streamed_args_for_tool[index]
        self.json_started = True
        self.json_closed = True
        self.in_function = False
        self._string_param_start = None
        self.streamed_args_for_tool[index] = arguments
        self.prev_tool_call_arr[index]["arguments"] = arguments
        return DeltaMessage(
            tool_calls=[
                DeltaToolCall(
                    index=index,
                    function=DeltaFunctionCall(arguments=arguments[len(sent) :]),
                )
            ]
        )

    def _get_final_stream_mask(self) -> str:
        return self._mask_protected(self._fallback_text)

    def finish_streaming(self) -> DeltaMessage | None:
        # The text is complete: no close waits for more text.
        self._wrapped_calls = False
        if self.in_function:
            held = self._finish_held_function()
            if held is not None:
                return held
        if self.in_function and not self.json_started:
            # The function was never closed. Send the arguments the body
            # carries, the way the non-streaming path parses them.
            masked = self._get_final_stream_mask()
            start = self._tool_start_positions(masked)[self.current_tool_index]
            body_start, body_end = self._function_body_span(masked[start:])
            body = self._fallback_text[start:][body_start:body_end]
            arguments = self._parse_bare_json_body(body)
            if arguments is None and body.lstrip().startswith("{"):
                # A bad object: the non-streaming path sends no arguments.
                arguments = "{}"
            if arguments is not None:
                self.json_closed = True
                self.in_function = False
                index = self._current_call_index()
                self.streamed_args_for_tool[index] = arguments
                self.prev_tool_call_arr[index]["arguments"] = arguments
                return DeltaMessage(
                    tool_calls=[
                        DeltaToolCall(
                            index=index,
                            function=DeltaFunctionCall(arguments=arguments),
                        )
                    ]
                )
        # A header/argument already sent cannot be rolled back into text.
        if self.prev_tool_call_arr:
            return None
        if self.streaming_request is not None:
            parsed = self._extract_tool_calls(
                self._fallback_text,
                self._get_final_stream_mask(),
                self.streaming_request,
            )
            if parsed.tools_called:
                self.streamed_args_for_tool = [
                    call.function.arguments for call in parsed.tool_calls
                ]
                content = (parsed.content or "")[self._content_chars_sent :]
                self._content_chars_sent = len(self._fallback_text)
                return DeltaMessage(
                    content=content or None,
                    tool_calls=[
                        DeltaToolCall(
                            index=index,
                            id=call.id,
                            type="function",
                            function=DeltaFunctionCall(
                                name=call.function.name,
                                arguments=call.function.arguments,
                            ),
                        )
                        for index, call in enumerate(parsed.tool_calls)
                    ],
                )
        pending = self._fallback_text[self._content_chars_sent :]
        self._content_chars_sent = len(self._fallback_text)
        return DeltaMessage(content=pending) if pending else None

    def _extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        request: ChatCompletionRequest,
        masked_text: str,
    ) -> DeltaMessage | None:
        # Store request for type conversion
        if not previous_text:
            self._reset_streaming_state()
            self.streaming_request = request
        self._wrapped_calls = self.tool_call_start_token in masked_text

        # If no delta text, return None unless it's an EOS token after tools
        if not delta_text:
            # Check if this is an EOS token after all tool calls are complete
            # Check for tool calls in text even if is_tool_call_started
            # is False (might have been reset after processing all tools)
            if delta_token_ids and self.tool_call_end_token_id not in delta_token_ids:
                # Count complete tool calls
                complete_calls = len(self.tool_call_complete_regex.findall(masked_text))

                # If we have completed tool calls and populated
                # prev_tool_call_arr
                if complete_calls > 0 and len(self.prev_tool_call_arr) > 0:
                    # Check if all tool calls are closed
                    open_calls = masked_text.count(
                        self.tool_call_start_token
                    ) - masked_text.count(self.tool_call_end_token)
                    if open_calls == 0:
                        # Return empty delta for finish_reason processing
                        return DeltaMessage(content="")
                elif not self.is_tool_call_started and current_text:
                    # This is a regular content response that's now complete
                    return DeltaMessage(content="")
            return None

        if self._string_param_start is not None:
            # For a long ordinary value, scan/escape only its new suffix.
            # Re-enter the existing structural parser only at a possible tag.
            if (
                self._string_waiting_space
                and delta_text.isspace()
                or self._string_waiting_header
                and ">" not in delta_text
            ):
                return None
            self._string_waiting_space = False
            self._string_waiting_header = False
            tool_text = current_text[self._string_tool_start :]
            tool_mask = masked_text[self._string_tool_start :]
            _, structural = self._safe_string_end(tool_mask, self._string_sent_to)
            if not structural:
                return self._record_string_delta(
                    self._string_fragment(
                        tool_text,
                        tool_mask,
                        self._string_param_start,
                        None,
                        self.current_param_name or "",
                    )
                )

        # Update accumulated text
        self.accumulated_text = current_text

        # Qwen/OpenCode may emit a JSON body inside the same unambiguous
        # <tool_call> wrapper used by the XML format. Handle a complete JSON
        # call before the XML state machine consumes the wrapper and waits for
        # a <function= header that will never arrive.
        json_delta = self._extract_json_tool_calls_streaming(
            previous_text,
            current_text,
            masked_text,
        )
        if json_delta is not None:
            return json_delta

        # Check if we need to advance to next tool
        if self.json_closed and not self.in_function:
            # This call has ended when the next one starts (a sibling in the
            # same block) or its block closes.
            starts = self._tool_start_positions(masked_text)
            index = self.current_tool_index
            if index + 1 < len(starts) or (
                index < len(starts)
                and masked_text.find(self.tool_call_end_token, starts[index]) != -1
            ):
                # This tool has ended, advance to next
                self.current_tool_index += 1
                self.header_sent = False
                self.param_count = 0
                self.json_started = False
                self.json_closed = False
                self.accumulated_params = {}
                self._duplicate_params_warned.clear()
                self._has_streamed_string = False

                # Check if there are more tool calls
                if self.current_tool_index >= len(starts):
                    # No more tool calls
                    self.is_tool_call_started = False
                # Continue processing next tool
                return None

        # Handle normal content before tool calls
        if not self.is_tool_call_started:
            # Check if tool call is starting
            tool_start_candidates = [
                pos
                for pos in self._tool_start_positions(masked_text)
                if pos >= self.content_search_start
            ]
            tool_start = min(tool_start_candidates) if tool_start_candidates else -1
            last_start = current_text.rfind(self.tool_call_start_token)
            # A subclass that masks literal delimiters by token ID finds every
            # real opener through tool_start; current_text may spell another.
            start_token_arrived = (
                self._allow_bare_function
                and self.tool_call_start_token_id in delta_token_ids
                and masked_text[last_start : last_start + 1] != " "
            )
            if start_token_arrived or tool_start != -1:
                self.is_tool_call_started = True
                # Return any content before the tool call
                if tool_start > len(previous_text):
                    content_before = (
                        self._trailing_tool_marker_prefix(previous_text)
                        + delta_text[: tool_start - len(previous_text)]
                    )
                    if content_before:
                        return DeltaMessage(content=content_before)
                return None
            else:
                pending_prefix = self._pending_tool_marker_delta_prefix(
                    previous_text, current_text, delta_text
                )
                if pending_prefix is not None:
                    if pending_prefix:
                        return DeltaMessage(content=pending_prefix)
                    return None
                # Check if we're between tool calls - skip whitespace
                if (
                    (
                        self.current_function_name is None
                        or self._is_declared_tool(self.current_function_name)
                    )
                    and masked_text.rstrip().endswith(self.tool_call_end_token)
                    and delta_text.strip() == ""
                ):
                    # We just ended a tool call, skip whitespace
                    self._content_chars_sent += len(delta_text)
                    return None
                # Normal content, no tool call
                return DeltaMessage(content=delta_text)

        # Check if we're between tool calls (waiting for next one)
        # Count tool calls we've seen vs processed
        tool_start_positions = self._tool_start_positions(masked_text)
        tool_starts_count = len(tool_start_positions)
        if self.current_tool_index >= tool_starts_count:
            # We're past all tool calls, shouldn't be here
            return None

        # We're in a tool call, find the current tool call portion
        # Need to find the correct tool call based on current_tool_index
        tool_start_idx = tool_start_positions[self.current_tool_index]
        # Find where this tool call ends (or current position if not ended yet)
        tool_end_idx = masked_text.find(self.tool_call_end_token, tool_start_idx)
        next_start = (
            tool_start_positions[self.current_tool_index + 1]
            if self.current_tool_index + 1 < tool_starts_count
            else -1
        )
        if next_start != -1 and (tool_end_idx == -1 or next_start < tool_end_idx):
            # The next call starts inside this block: a sibling function.
            tool_text = current_text[tool_start_idx:next_start]
        elif tool_end_idx == -1:
            tool_text = current_text[tool_start_idx:]
        else:
            tool_text = current_text[
                tool_start_idx : tool_end_idx + len(self.tool_call_end_token)
            ]
        # The same text with the JSON arguments blanked, for the tags. Before a
        # sibling it keeps the sibling's opening tag, which shows that this
        # function's </function> closes.
        mask_end = tool_start_idx + len(tool_text)
        if mask_end == next_start:
            mask_end += len(self.tool_call_prefix)
        tool_mask = masked_text[tool_start_idx:mask_end]

        # Bare functions must close before committing a tool header; otherwise
        # finish_streaming can still return the buffered markup as content.
        if (
            not self._wrapped_calls
            and not tool_text.startswith(self.tool_call_start_token)
            and self.function_end_token not in tool_mask
        ):
            return None

        # Looking for function header
        if not self.header_sent:
            if self.tool_call_prefix in tool_mask:
                func_start = tool_mask.find(self.tool_call_prefix) + len(
                    self.tool_call_prefix
                )
                func_end = tool_mask.find(">", func_start)

                if func_end != -1:
                    # Found complete function name
                    self.current_function_name = tool_text[func_start:func_end]
                    if not self._is_declared_tool(self.current_function_name):
                        if tool_start_idx + len(tool_text) == next_start:
                            # Only this function is skipped, not its siblings.
                            self.content_search_start = next_start
                        elif tool_end_idx != -1:
                            self.content_search_start = tool_end_idx + len(
                                self.tool_call_end_token
                            )
                        else:
                            self.content_search_start = len(current_text)
                        next_tool_index = sum(
                            pos < self.content_search_start
                            for pos in tool_start_positions
                        )
                        self.skipped_tool_blocks += (
                            next_tool_index - self.current_tool_index
                        )
                        self.current_tool_index = next_tool_index
                        self.is_tool_call_started = False
                        pending = self._trailing_tool_marker_prefix(
                            current_text[: self.content_search_start]
                        )
                        content_end = self.content_search_start - len(pending)
                        # Rescan the held prefix: it may open the next sibling.
                        self.content_search_start = content_end
                        return DeltaMessage(
                            content=current_text[
                                max(
                                    self._content_chars_sent, tool_start_idx
                                ) : content_end
                            ]
                        )
                    self.current_tool_id = self._generate_tool_call_id()
                    self.header_sent = True
                    self.in_function = True

                    # A speculative burst can finish the entire function
                    # before the parser has emitted its header. Do not rely on
                    # a later delta to revisit the already-buffered body: the
                    # next delta may only contain </tool_call> plus EOS. Parse
                    # the complete body now and emit its arguments together
                    # with the header.
                    complete_arguments: str | None = None
                    func_content_end = self._function_end(tool_mask, func_start)
                    if func_content_end != -1:
                        parsed_tool = self._parse_xml_function_call(
                            tool_text[func_start:func_content_end]
                        )
                        if parsed_tool is not None:
                            complete_arguments = parsed_tool.function.arguments

                    # Always append — each tool call is a separate
                    # invocation even if the function name is the same
                    # (e.g. two consecutive "read" calls).
                    self.prev_tool_call_arr.append(
                        {
                            "name": self.current_function_name,
                            "arguments": complete_arguments or "{}",
                        }
                    )

                    # Initialize streamed args tracking for this tool.
                    # The serving layer reads streamed_args_for_tool to
                    # compute remaining arguments at stream end. Without
                    # this, IndexError occurs when the serving layer
                    # accesses streamed_args_for_tool[index].
                    self.streamed_args_for_tool.append(complete_arguments or "")

                    if complete_arguments is not None:
                        self.json_started = True
                        self.json_closed = True
                        self.in_function = False

                    # Send header with function info
                    return DeltaMessage(
                        tool_calls=[
                            DeltaToolCall(
                                index=self._current_call_index(),
                                id=self.current_tool_id,
                                function=DeltaFunctionCall(
                                    name=self.current_function_name,
                                    arguments=complete_arguments or "",
                                ),
                                type="function",
                            )
                        ]
                    )
            elif (
                tool_end_idx != -1
                and not current_text[
                    tool_start_idx + len(self.tool_call_start_token) : tool_end_idx
                ].strip()
            ):
                return self._skip_empty_tool_block(
                    current_text, tool_start_idx, tool_end_idx
                )
            return None

        # We've sent header, now handle function body
        if self.in_function:
            # Always send opening brace first, regardless of whether
            # parameter_prefix is in the current delta. With speculative
            # decoding, a single delta may contain both the opening brace
            # and parameter data; skipping "{" here would desync
            # json_started from what was actually streamed.
            if not self.json_started:
                complete_arguments = self._complete_unstreamed_arguments(
                    tool_text, tool_mask
                )
                if complete_arguments is not None:
                    # A burst completed the function after its header was sent.
                    # Emit the whole body with the brace: the stream may end
                    # before another delta brings the parser back here.
                    self.json_started = True
                    self.json_closed = True
                    self.in_function = False
                    self.accumulated_params = {}
                    self.prev_tool_call_arr[self._current_call_index()]["arguments"] = (
                        complete_arguments
                    )
                    self.streamed_args_for_tool[self._current_call_index()] = (
                        complete_arguments
                    )
                    return DeltaMessage(
                        tool_calls=[
                            DeltaToolCall(
                                index=self._current_call_index(),
                                function=DeltaFunctionCall(
                                    arguments=complete_arguments
                                ),
                            )
                        ]
                    )
                body_start, body_end = self._function_body_span(tool_mask)
                body = tool_text[body_start:body_end]
                if not body.strip():
                    # The body has not arrived yet. Wait for its first
                    # non-blank character, so the dialect is known before the
                    # opening brace is sent.
                    return None
                if (
                    body.lstrip().startswith("{")
                    and self.parameter_prefix not in tool_mask[body_start:body_end]
                ):
                    # The arguments are one JSON object. They are sent whole
                    # when the function closes, so nothing is emitted yet.
                    return None
                self.json_started = True
                self.streamed_args_for_tool[self._current_call_index()] += "{"
                return DeltaMessage(
                    tool_calls=[
                        DeltaToolCall(
                            index=self._current_call_index(),
                            function=DeltaFunctionCall(arguments="{"),
                        )
                    ]
                )

            param_config = find_tool_properties(
                self.tools, self.current_function_name or ""
            )
            param_starts = self._parameter_start_positions(
                tool_mask, param_config, self.current_function_name or ""
            )

            # Process ALL complete params in a loop (spec decode fix).
            # With speculative decoding a single delta can deliver
            # multiple complete parameters at once. The old single-pass
            # code would process one and ``return None`` if the next was
            # incomplete — skipping any already-complete params that
            # preceded it. Using a loop with ``break`` instead ensures
            # we emit every complete parameter before yielding control.
            json_fragments = []
            while not self.in_param and self.param_count < len(param_starts):
                param_idx = param_starts[self.param_count]
                param_start = param_idx + len(self.parameter_prefix)
                remaining = tool_text[param_start:]

                if ">" not in remaining:
                    break

                name_end = remaining.find(">")
                current_param_name = remaining[:name_end]
                duplicate = current_param_name in self.accumulated_params
                if duplicate and param_idx not in self._duplicate_params_warned:
                    logger.warning(
                        "Ignoring duplicate tool parameter %r (first value wins)",
                        current_param_name,
                    )
                    self._duplicate_params_warned.add(param_idx)

                value_start = param_start + name_end + 1
                next_param_idx = (
                    param_starts[self.param_count + 1]
                    if self.param_count + 1 < len(param_starts)
                    else None
                )
                function_end_idx = self._function_close(tool_mask, value_start)
                tool_end_idx = tool_mask.find(self.tool_call_end_token, value_start)
                boundaries = [
                    boundary
                    for boundary in (function_end_idx, tool_end_idx)
                    if boundary != -1
                ]
                container_end = min(boundaries) if boundaries else None
                value_end = self._find_structural_parameter_end(
                    tool_mask,
                    value_start=value_start,
                    next_parameter_start=next_param_idx,
                    container_end=container_end,
                    allow_text_end=False,
                )
                if value_end is None:
                    if next_param_idx is not None:
                        # Recover a missing </parameter> before a real next tag.
                        value_end = next_param_idx
                    elif container_end is not None:
                        # Recover a missing final close before function/tool end.
                        value_end = container_end
                    else:
                        if not duplicate and self._is_string_param(
                            current_param_name,
                            param_config,
                            self.current_function_name or "",
                        ):
                            self.current_param_name = current_param_name
                            self._string_tool_start = tool_start_idx
                            json_fragments.append(
                                self._string_fragment(
                                    tool_text,
                                    tool_mask,
                                    value_start,
                                    None,
                                    current_param_name,
                                )
                            )
                        break

                if duplicate:
                    self.param_count += 1
                    continue

                param_value = tool_text[value_start:value_end]
                if param_value.startswith("\n"):
                    param_value = param_value[1:]
                if param_value.endswith("\n"):
                    param_value = param_value[:-1]

                self.current_param_name = current_param_name
                self.accumulated_params[current_param_name] = param_value

                converted_value = self._convert_param_value(
                    param_value,
                    current_param_name,
                    param_config,
                    self.current_function_name or "",
                )

                serialized_value = json.dumps(converted_value, ensure_ascii=False)

                if self._string_param_start == value_start:
                    json_fragment = self._string_fragment(
                        tool_text,
                        tool_mask,
                        value_start,
                        value_end,
                        current_param_name,
                    )
                else:
                    separator = ", " if len(self.accumulated_params) > 1 else ""
                    key = json.dumps(current_param_name, ensure_ascii=False)
                    json_fragment = f"{separator}{key}: {serialized_value}"

                self.param_count += 1
                json_fragments.append(json_fragment)

            if json_fragments:
                combined = "".join(json_fragments)

                if self._current_call_index() < len(self.streamed_args_for_tool):
                    self.streamed_args_for_tool[self._current_call_index()] += combined
                    if self._has_streamed_string:
                        self.prev_tool_call_arr[self._current_call_index()][
                            "arguments"
                        ] = self.streamed_args_for_tool[self._current_call_index()]
                else:
                    logger.warning(
                        "streamed_args_for_tool out of sync: index=%d len=%d",
                        self._current_call_index(),
                        len(self.streamed_args_for_tool),
                    )

                # A speculative burst (or stream_interval > 1) can complete
                # the final parameter and close the function in one parser
                # call. Returning only the parameter fragment loses the final
                # JSON brace because the next delta may be EOS/empty.
                if not self.json_closed and self._function_end(tool_mask, 0) != -1:
                    self._finish_streaming_function(tool_text, tool_mask)
                    combined += "}"

                return DeltaMessage(
                    tool_calls=[
                        DeltaToolCall(
                            index=self._current_call_index(),
                            function=DeltaFunctionCall(arguments=combined),
                        )
                    ]
                )

            # Check for function end AFTER processing parameters.
            # This ordering is critical: with speculative decoding a
            # burst can deliver the final parameter value together with
            # </function>. If the close check ran first it would emit
            # "}" and set in_function=False before the parameter loop
            # ever ran, causing the parameter to be silently dropped.
            if not self.json_closed and self._function_end(tool_mask, 0) != -1:
                self._finish_streaming_function(tool_text, tool_mask)

                result = DeltaMessage(
                    tool_calls=[
                        DeltaToolCall(
                            index=self._current_call_index(),
                            function=DeltaFunctionCall(arguments="}"),
                        )
                    ]
                )

                return result

        return None

    _uses_qwen_xml_tool_grammar = True

    def adjust_request(
        self,
        request: ChatCompletionRequest | ResponsesRequest,
    ) -> ChatCompletionRequest | ResponsesRequest:
        if adjust_qwen_xml_tool_request(request, logger):
            return request
        return super().adjust_request(request)

    def get_structural_tag(self, request: ChatCompletionRequest):
        return get_model_structural_tag(
            model="qwen_3_5",
            tools=request.tools,
            tool_choice=request.tool_choice,
            reasoning=get_enable_structured_outputs_in_reasoning(),
        )
