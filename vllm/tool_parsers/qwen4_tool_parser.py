# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Sequence

import regex as re

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.engine.protocol import (
    DeltaMessage,
    ExtractedToolCallInformation,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.reasoning.qwen4_reasoning_parser import adjust_qwen4_detokenization
from vllm.tokenizers import TokenizerLike
from vllm.tokenizers.detokenizer_utils import decode_spaced_prefix
from vllm.tool_parsers.abstract_tool_parser import Tool
from vllm.tool_parsers.qwen3coder_tool_parser import Qwen3CoderToolParser

_TOOL_BOUNDARY = re.compile(r"</?tool_call>")


class Qwen4ToolParser(Qwen3CoderToolParser):
    _allow_bare_function = False
    _stream_mask = ""

    def __init__(self, tokenizer: TokenizerLike, tools: list[Tool] | None = None):
        super().__init__(tokenizer, tools)
        # Text offsets of the delimiters that are real control tokens. Output
        # already streamed never changes, so each one is located only once.
        self._boundaries: dict[int, str] = {}
        self._boundary_ids_seen = 0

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
        if not previous_token_ids:
            self._boundaries = {}
            self._boundary_ids_seen = 0
        return super().extract_tool_calls_streaming(
            previous_text,
            current_text,
            delta_text,
            previous_token_ids,
            current_token_ids,
            delta_token_ids,
            request,
        )

    def extract_tool_calls_with_token_ids(
        self,
        model_output: str,
        token_ids: Sequence[int],
        request: ChatCompletionRequest,
    ) -> ExtractedToolCallInformation:
        self._boundaries = {}
        self._boundary_ids_seen = 0
        literal_masked = self._mask_literal_boundaries(model_output, token_ids, request)
        if self._boundary_ids_seen != len(token_ids) or any(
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
        self._stream_mask = self._mask_protected(
            self._mask_literal_boundaries(text, token_ids, request)
        )
        return self._stream_mask

    def _get_final_stream_mask(self) -> str:
        return self._stream_mask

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

        # Blanking literal delimiters preserves offsets in the original text.
        boundaries = self._boundaries
        return _TOOL_BOUNDARY.sub(
            lambda m: m[0] if boundaries.get(m.start()) == m[0] else " " * len(m[0]),
            text,
        )

    def adjust_request(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> ChatCompletionRequest | ResponsesRequest:
        request = super().adjust_request(request)
        adjust_qwen4_detokenization(request)
        return request
