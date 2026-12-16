# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Sequence

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.engine.protocol import DeltaMessage
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.reasoning.qwen3_reasoning_parser import Qwen3ReasoningParser
from vllm.tokenizers import TokenizerLike
from vllm.tokenizers.detokenizer_utils import decode_spaced_prefix
from vllm.tool_parsers.qwen_xml_tool_grammar import has_qwen_xml_tool_json_union


def adjust_qwen4_detokenization(
    request: ChatCompletionRequest | ResponsesRequest,
) -> None:
    # The native tokenizer registers reasoning and tool delimiters as special.
    request.skip_special_tokens = False
    if (
        isinstance(request, ChatCompletionRequest)
        and "spaces_between_special_tokens" not in request.model_fields_set
    ):
        request.spaces_between_special_tokens = False


class Qwen4ReasoningParser(Qwen3ReasoningParser):
    _spaced_stream = False
    _pending_end: str | None = None

    def __init__(self, tokenizer: TokenizerLike, *args, **kwargs) -> None:
        chat_kwargs = dict(kwargs.get("chat_template_kwargs") or {})
        toggle = chat_kwargs.get("thinking", chat_kwargs.get("enable_thinking"))
        effort = chat_kwargs.get("reasoning_effort")
        chat_kwargs["enable_thinking"] = toggle is not False and effort not in (
            "off",
            "none",
        )
        kwargs["chat_template_kwargs"] = chat_kwargs
        super().__init__(tokenizer, *args, **kwargs)

    def _has_redundant_end(self, ids: Sequence[int]) -> bool:
        return (
            not self.thinking_enabled
            and len(ids) > 0
            and ids[0] == self.end_token_id
            and self.end_token_id in self.model_tokenizer.all_special_ids
        )

    def prepare_content_delta(
        self, text: str, token_ids: list[int], previous_token_ids: Sequence[int]
    ) -> tuple[str, list[int]]:
        # Keep tool-parser offsets aligned without changing the sampled IDs.
        if (
            self._pending_end is None
            and not previous_token_ids
            and self._has_redundant_end(token_ids)
        ):
            self._pending_end = self.end_token
            token_ids = token_ids[1:]
        # Stop-string lookback may release the marker across multiple deltas.
        if self._pending_end and text:
            if self._pending_end == self.end_token and self._spaced_stream:
                text = text.removeprefix(" ")
            prefix = self._pending_end[: len(text)]
            self._pending_end = self._pending_end[len(text) :]
            text = text.removeprefix(prefix)
        return text, token_ids

    def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        return not self.thinking_enabled or super().is_reasoning_end(input_ids)

    def prepare_streaming(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> None:
        super().prepare_streaming(request)
        self._spaced_stream = getattr(request, "spaces_between_special_tokens", True)

    def _keep_implicit_tool_opener(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> bool:
        # The union starts after the reasoning boundary, even when a tool
        # opener rather than the thinking closer ended reasoning.
        return super()._keep_implicit_tool_opener(
            request
        ) and not has_qwen_xml_tool_json_union(request)

    def extract_reasoning_with_token_ids(
        self,
        model_output: str,
        token_ids: Sequence[int],
        request: ChatCompletionRequest | ResponsesRequest,
        prompt_token_ids: Sequence[int] | None = None,
    ) -> tuple[str | None, str | None]:
        self._spaced_stream = getattr(request, "spaces_between_special_tokens", True)
        if self._has_redundant_end(token_ids):
            _, end = self._boundary_offsets(token_ids, 0, model_output)
            model_output = model_output[end:]
        return super().extract_reasoning_with_token_ids(
            model_output, token_ids, request, prompt_token_ids
        )

    def _boundary_offsets(
        self, ids: Sequence[int], index: int, text: str
    ) -> tuple[int, int]:
        if not self._spaced_stream:
            return super()._boundary_offsets(ids, index, text)
        prefix = decode_spaced_prefix(
            self.model_tokenizer, list(ids[: index + 1]), text
        )
        marker = self.model_tokenizer.decode([ids[index]])
        return len(prefix) - len(marker), len(prefix)

    def extract_reasoning_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
    ) -> DeltaMessage | None:
        if not self.thinking_enabled:
            return DeltaMessage(content=delta_text) if delta_text else None
        return super().extract_reasoning_streaming(
            previous_text,
            current_text,
            delta_text,
            previous_token_ids,
            current_token_ids,
            delta_token_ids,
        )

    def adjust_request(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> ChatCompletionRequest | ResponsesRequest:
        request = super().adjust_request(request)
        adjust_qwen4_detokenization(request)
        return request
