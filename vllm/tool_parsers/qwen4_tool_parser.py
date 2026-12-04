# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Sequence

import regex as re

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.reasoning.qwen4_reasoning_parser import adjust_qwen4_detokenization
from vllm.tokenizers.detokenizer_utils import decode_spaced_prefix
from vllm.tool_parsers.qwen3coder_tool_parser import Qwen3CoderToolParser

_TOOL_BOUNDARY = re.compile(r"</?tool_call>")


class Qwen4ToolParser(Qwen3CoderToolParser):
    _allow_bare_function = False
    _stream_mask = ""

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

    def _mask_literal_boundaries(
        self,
        text: str,
        token_ids: Sequence[int],
        request: ChatCompletionRequest,
    ) -> str:
        if not _TOOL_BOUNDARY.search(text):
            return text

        # Blanking literal delimiters preserves offsets in the original text.
        # Decode through each control token so spacing before it is included.
        boundaries = {}
        tokenizer = self.model_tokenizer
        for i, token_id in enumerate(token_ids):
            if token_id == self.tool_call_start_token_id:
                marker = self.tool_call_start_token
            elif token_id == self.tool_call_end_token_id:
                marker = self.tool_call_end_token
            else:
                continue
            prefix_ids = list(token_ids[: i + 1])
            if getattr(request, "spaces_between_special_tokens", True):
                prefix = decode_spaced_prefix(tokenizer, prefix_ids, text)
            else:
                prefix = tokenizer.decode(prefix_ids)
            boundaries[len(prefix) - len(marker)] = marker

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
