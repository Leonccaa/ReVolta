# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Sequence

import regex as re

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.engine.protocol import ExtractedToolCallInformation
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.reasoning.qwen3_reasoning_parser import _json_constrained
from vllm.reasoning.qwen4_reasoning_parser import adjust_qwen4_detokenization
from vllm.tokenizers import TokenizerLike
from vllm.tokenizers.detokenizer_utils import decode_spaced_prefix
from vllm.tool_parsers.abstract_tool_parser import Tool
from vllm.tool_parsers.qwen3coder_tool_parser import Qwen3CoderToolParser
from vllm.tool_parsers.qwen_xml_tool_grammar import has_qwen_xml_tool_json_union

_TOOL_BOUNDARY = re.compile(r"</?tool_call>")


class Qwen4ToolParser(Qwen3CoderToolParser):
    _allow_bare_function = False
    _stream_literal_masked = ""

    def __init__(self, tokenizer: TokenizerLike, tools: list[Tool] | None = None):
        super().__init__(tokenizer, tools)
        # Text offsets of the delimiters that are real control tokens. Output
        # already streamed never changes, so each one is located only once.
        # A parser instance serves one response.
        self._boundaries: dict[int, str] = {}
        self._boundary_ids_seen = 0

    def extract_tool_calls_with_token_ids(
        self,
        model_output: str,
        token_ids: Sequence[int],
        request: ChatCompletionRequest,
    ) -> ExtractedToolCallInformation:
        # A JSON string can contain even real tool delimiter tokens. In the
        # union, only the XML branch starts its body with the tool opener.
        if (
            request.tool_choice == "auto"
            and not getattr(request, "use_beam_search", False)
            and (
                _json_constrained(request)
                or (
                    has_qwen_xml_tool_json_union(request)
                    and not model_output.lstrip().startswith(self.tool_call_start_token)
                )
            )
        ):
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )
        literal_masked = self._mask_literal_boundaries(model_output, token_ids, request)
        if any(
            model_output[offset : offset + len(marker)] != marker
            for offset, marker in self._boundaries.items()
        ):
            # These token IDs do not decode to this text around the
            # delimiters, so their offsets would move calls silently.
            return self.extract_tool_calls(model_output, request)
        return self._extract_tool_calls(
            model_output, self._mask_protected(literal_masked), request
        )

    def _mask_streaming_tool_calls(
        self,
        text: str,
        token_ids: Sequence[int],
        request: ChatCompletionRequest,
    ) -> str:
        self._stream_literal_masked = self._mask_literal_boundaries(
            text, token_ids, request
        )
        return self._mask_protected(self._stream_literal_masked, complete=False)

    def _get_final_stream_mask(self) -> str:
        return self._mask_protected(self._stream_literal_masked)

    def _observe_boundaries(
        self,
        text: str,
        token_ids: Sequence[int],
        request: ChatCompletionRequest,
    ) -> None:
        """Record where the control tokens among the new token IDs sit in text."""
        spaced = getattr(request, "spaces_between_special_tokens", True)
        tokenizer = self.model_tokenizer
        for i in range(self._boundary_ids_seen, len(token_ids)):
            token_id = token_ids[i]
            if token_id == self.tool_call_start_token_id:
                marker = self.tool_call_start_token
            elif token_id == self.tool_call_end_token_id:
                marker = self.tool_call_end_token
            else:
                continue
            # Decode through the control token so spacing before it is included.
            prefix_ids = list(token_ids[: i + 1])
            if spaced:
                prefix = decode_spaced_prefix(tokenizer, prefix_ids, text)
            else:
                prefix = tokenizer.decode(prefix_ids)
            if len(prefix) > len(text):
                # Stop-string lookback holds text behind the token IDs. Place
                # this delimiter once its text has arrived.
                self._boundary_ids_seen = i
                return
            self._boundaries[len(prefix) - len(marker)] = marker
        self._boundary_ids_seen = len(token_ids)

    def _mask_literal_boundaries(
        self,
        text: str,
        token_ids: Sequence[int],
        request: ChatCompletionRequest,
    ) -> str:
        self._observe_boundaries(text, token_ids, request)
        if not _TOOL_BOUNDARY.search(text):
            return text

        # Inside a real call, a literal example call is argument text: keep its
        # delimiters so that it is masked as one example, not as loose tags.
        boundaries = self._boundaries
        keep: set[int] = set()
        in_call = in_example = False
        for match in _TOOL_BOUNDARY.finditer(text):
            if boundaries.get(match.start()) == match[0]:
                in_call = match[0] == self.tool_call_start_token
                in_example = False
            elif not in_call:
                continue
            elif match[0] == self.tool_call_start_token:
                in_example = bool(self._nested_call_re.match(text, match.end()))
                if in_example:
                    keep.add(match.start())
            elif in_example:
                keep.add(match.start())
                in_example = False

        # Blanking literal delimiters preserves offsets in the original text.
        return _TOOL_BOUNDARY.sub(
            lambda m: (
                m[0]
                if boundaries.get(m.start()) == m[0] or m.start() in keep
                else " " * len(m[0])
            ),
            text,
        )

    def adjust_request(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> ChatCompletionRequest | ResponsesRequest:
        request = super().adjust_request(request)
        adjust_qwen4_detokenization(request)
        return request
