# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from vllm.entrypoints.openai.engine.protocol import DeltaMessage
from vllm.reasoning.basic_parsers import BaseThinkingReasoningParser
from vllm.reasoning.qwen3_boundary import Qwen3ReasoningBoundary

if TYPE_CHECKING:
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.tokenizers import TokenizerLike


def _json_constrained(request: object) -> bool:
    """Whether a JSON grammar constrains the output after reasoning.

    tool_choice="required" and named tool choice install one with qwen3_xml, as
    do JSON response formats. The structured-output manager ends reasoning at an
    implicit <tool_call> and applies the grammar only to the tokens after it,
    so under a JSON grammar the opener delimits reasoning and is not content.
    """
    params = getattr(request, "structured_outputs", None)
    if params is not None and (params.json is not None or bool(params.json_object)):
        return True
    # The Responses API keeps the grammar on ``text.format`` (that is where
    # tool_choice="required" and named tools put theirs) and builds the
    # structured-output params from it only when sampling.
    text_format = getattr(getattr(request, "text", None), "format", None)
    return (
        getattr(text_format, "type", None) == "json_schema"
        and getattr(text_format, "schema_", None) is not None
    )


def _grammar_follows_opener(request: object) -> bool:
    """Whether the text after an implicit <tool_call> is complete by itself.

    The grammar of a forced native call starts with an opener of its own, so
    the one that ended the reasoning is only a delimiter, as with JSON.
    """
    params = getattr(request, "structured_outputs", None)
    choice = getattr(request, "tool_choice", None)
    return _json_constrained(request) or (
        getattr(params, "structural_tag", None) is not None
        and choice not in (None, "auto", "none")
    )


class Qwen3ReasoningParser(BaseThinkingReasoningParser):
    """
    Reasoning parser for the Qwen3/Qwen3.5 model family.

    The Qwen3 model family uses <think>...</think> tokens to denote reasoning
    text. Starting with Qwen3.5, the chat template places <think> in the
    prompt so only </think> appears in the generated output. The model
    provides a strict switch to disable reasoning output via the
    'enable_thinking=False' parameter.

    When thinking is disabled, the template places <think>\\n\\n</think>\\n\\n
    in the prompt. The serving layer detects this via prompt_is_reasoning_end
    and routes deltas as content without calling the streaming parser.

    NOTE: Models up to the 2507 release (e.g., Qwen/Qwen3-235B-A22B-Instruct-2507)
    use an older chat template where the model generates <think> itself.
    This parser handles both styles: if <think> appears in the generated output
    it is stripped before extraction (non-streaming) or skipped (streaming).

    NOTE: Qwen3.5 models may emit <tool_call> inside the thinking block
    without closing </think> first. <tool_call> is treated as an implicit
    end of reasoning, matching the approach in KimiK2ReasoningParser. It
    starts the content, except under a JSON grammar (tool_choice="required",
    a named tool, JSON response formats), whose output begins after it.
    """

    def __init__(self, tokenizer: "TokenizerLike", *args, **kwargs):
        super().__init__(tokenizer, *args, **kwargs)

        chat_kwargs = kwargs.get("chat_template_kwargs", {}) or {}
        # Qwen3 defaults to thinking enabled; only treat output as
        # pure content when the user explicitly disables it.
        self.thinking_enabled = chat_kwargs.get("enable_thinking", True)

        self._tool_call_tag = "<tool_call>"
        self._tool_call_token_id = self.vocab.get(self._tool_call_tag)
        self._tool_call_end_tag = "</tool_call>"
        self._tool_call_end_token_id = self.vocab.get(self._tool_call_end_tag)
        self._tool_opener_in_content = True
        self._stream_boundary = self._new_boundary()
        self._boundary_tokens_seen = 0

    @property
    def start_token(self) -> str:
        """The token that starts reasoning content."""
        return "<think>"

    @property
    def end_token(self) -> str:
        """The token that ends reasoning content."""
        return "</think>"

    def reasoning_eos_mask(
        self, prompt_ids: Sequence[int]
    ) -> tuple[tuple[int, ...], int, int] | None:
        if not self.thinking_enabled or self.is_reasoning_end(prompt_ids):
            return None
        eos = tuple(
            self.vocab[tag]
            for tag in ("<|im_end|>", "<|endoftext|>")
            if tag in self.vocab
        )
        if not eos:
            return None
        for token_id in reversed(prompt_ids):
            if token_id in eos:
                break
            if token_id == self.start_token_id:
                tool = self._tool_call_token_id
                return (
                    eos,
                    self.end_token_id,
                    self.end_token_id if tool is None else tool,
                )
        return None

    def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        if not self.thinking_enabled:
            # The template may write no marker, or an old message may hold one.
            return True
        start_token_id = self.start_token_id
        end_token_id = self.end_token_id
        tool_call_token_id = self._tool_call_token_id
        tool_call_end_token_id = self._tool_call_end_token_id

        for i in range(len(input_ids) - 1, -1, -1):
            token_id = input_ids[i]
            if token_id == start_token_id:
                # Found <think> before </think> or <tool_call>
                return False
            if token_id == end_token_id:
                return True
            if tool_call_token_id is not None and token_id == tool_call_token_id:
                # Only treat as implicit reasoning end if this <tool_call>
                # is NOT followed by </tool_call>.  Paired occurrences are
                # template examples in the prompt, not model output.
                if tool_call_end_token_id is not None and any(
                    input_ids[j] == tool_call_end_token_id
                    for j in range(i + 1, len(input_ids))
                ):
                    continue
                return True
        return False

    def is_reasoning_end_streaming(
        self, input_ids: Sequence[int], delta_ids: Iterable[int]
    ) -> bool:
        if super().is_reasoning_end_streaming(input_ids, delta_ids):
            return True
        if self._tool_call_token_id is not None:
            return self._tool_call_token_id in delta_ids
        return False

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        """
        Extract content token ids from the input_ids: after the end token, or
        from the <tool_call> that ended reasoning implicitly, whichever comes
        first, as Qwen3ReasoningBoundary splits the text.
        """
        tool_call_token_id = self._tool_call_token_id
        if tool_call_token_id is not None and tool_call_token_id in input_ids:
            tool_call_index = input_ids.index(tool_call_token_id)
            if self.end_token_id not in input_ids[:tool_call_index]:
                # Later calls and a </think> inside an argument are content.
                if not self._tool_opener_in_content:
                    tool_call_index += 1
                return input_ids[tool_call_index:]
        return super().extract_content_ids(input_ids)

    def extract_reasoning(
        self, model_output: str, request: "ChatCompletionRequest | ResponsesRequest"
    ) -> tuple[str | None, str | None]:
        """
        Extract reasoning content from the model output.

        The <think> token is placed in the prompt by the chat template,
        so typically only </think> appears in the generated output.
        A leading <think> (e.g. from a different template) is stripped
        before extraction.

        When thinking is explicitly disabled,
        returns (None, model_output) — all output is content.
        Otherwise (thinking enabled, default), a missing </think> means
        the output was truncated and everything is reasoning:
        returns (model_output, None).

        Returns:
            tuple[Optional[str], Optional[str]]: reasoning content and content
        """

        if not self.thinking_enabled:
            # Match the token-ID and template-closed streaming paths: tags in
            # an answer are literal text when reasoning was already disabled.
            return None, model_output

        # Strip only a leading <think>, preserving openers inside reasoning.
        model_output_parts = model_output.partition(self.start_token)
        if model_output_parts[1] and not model_output_parts[0]:
            model_output = model_output_parts[2]

        if self.end_token in model_output:
            reasoning, _, content = model_output.partition(self.end_token)
            return reasoning, content or None

        # No </think> — check for implicit reasoning end via <tool_call>.
        tool_call_index = model_output.find(self._tool_call_tag)
        if tool_call_index != -1:
            reasoning = model_output[:tool_call_index]
            if not self._keep_implicit_tool_opener(request):
                tool_call_index += len(self._tool_call_tag)
            content = model_output[tool_call_index:]
            return reasoning or None, content or None
        # Thinking enabled but no </think>: output was truncated.
        # Everything generated so far is reasoning.
        return model_output, None

    def _keep_implicit_tool_opener(
        self, request: "ChatCompletionRequest | ResponsesRequest"
    ) -> bool:
        return not _grammar_follows_opener(request)

    def _new_boundary(self) -> Qwen3ReasoningBoundary:
        return Qwen3ReasoningBoundary(
            self.start_token_id,
            self.end_token_id,
            self._tool_call_token_id,
            tool_opener_in_content=self._tool_opener_in_content,
        )

    def prepare_streaming(
        self, request: "ChatCompletionRequest | ResponsesRequest"
    ) -> None:
        self._tool_opener_in_content = not _grammar_follows_opener(request)
        self._stream_boundary = self._new_boundary()

    def adjust_request(
        self, request: "ChatCompletionRequest | ResponsesRequest"
    ) -> "ChatCompletionRequest | ResponsesRequest":
        request = super().adjust_request(request)
        if self.end_token_id in self.model_tokenizer.all_special_ids:
            request.skip_special_tokens = False
        return request

    def _boundary_offsets(
        self, ids: Sequence[int], index: int, text: str
    ) -> tuple[int, int]:
        before_ids, after_ids = list(ids[:index]), list(ids[: index + 1])
        before = self.model_tokenizer.decode(before_ids, skip_special_tokens=False)
        after = self.model_tokenizer.decode(after_ids, skip_special_tokens=False)
        # Some tokenizers classify the markers as special and remove them.
        # Choose the decode mode matching the actual detokenized prefix.
        if not after.startswith(text) and not text.startswith(after):
            before = self.model_tokenizer.decode(before_ids, skip_special_tokens=True)
            after = self.model_tokenizer.decode(after_ids, skip_special_tokens=True)
        return len(before), len(after)

    def _observe_boundary(
        self,
        boundary: Qwen3ReasoningBoundary,
        ids: Sequence[int],
        start: int,
        text: str,
    ) -> None:
        # Decode only marker prefixes, once per boundary, rather than searching
        # for their spelling. Ordinary BPE tokens can spell the same literal.
        for i in range(start, len(ids)):
            if boundary.ended:
                break
            token_id = ids[i]
            if token_id not in (
                self.start_token_id,
                self.end_token_id,
                self._tool_call_token_id,
            ):
                continue
            before, after = self._boundary_offsets(ids, i, text)
            boundary.observe(token_id, before, after)

    def _boundary_matches_text(
        self, boundary: Qwen3ReasoningBoundary, text: str
    ) -> bool:
        """Check that token-derived offsets bracket the markers in text."""
        start = boundary.reasoning_start
        if start > len(text) or (start and not text[:start].endswith(self.start_token)):
            return False
        if boundary.content_start is None:
            return True
        end, content_start = boundary.reasoning_end, boundary.content_start
        if end is None or not start <= end <= content_start <= len(text):
            return False
        if boundary.implicit_end and boundary.tool_opener_in_content:
            return end == content_start and text.startswith(
                self._tool_call_tag, content_start
            )
        marker = self._tool_call_tag if boundary.implicit_end else self.end_token
        return text[end:content_start] == marker

    def extract_reasoning_with_token_ids(
        self,
        model_output: str,
        token_ids: Sequence[int],
        request: "ChatCompletionRequest | ResponsesRequest",
        prompt_token_ids: Sequence[int] | None = None,
    ) -> tuple[str | None, str | None]:
        if not self.thinking_enabled or (
            prompt_token_ids is not None and self.is_reasoning_end(prompt_token_ids)
        ):
            # The chat template already closed reasoning in the prompt, and
            # streaming routes every delta to content. A literal </think> in
            # the answer must not split it here either. The template may
            # close it on a switch this parser does not read (Qwen4:
            # reasoning_effort="off"), so the prompt decides when it is known.
            return None, model_output
        self._tool_opener_in_content = self._keep_implicit_tool_opener(request)
        boundary = self._new_boundary()
        self._observe_boundary(boundary, token_ids, 0, model_output)
        if not self._boundary_matches_text(boundary, model_output):
            # Offsets come from decoding token prefixes. If that decode does
            # not reproduce model_output around the markers, they would move
            # the split silently; use the text-based split instead.
            return self.extract_reasoning(model_output, request)
        reasoning = model_output[boundary.reasoning_start : boundary.reasoning_end]
        content = (
            model_output[boundary.content_start :]
            if boundary.content_start is not None
            else None
        )
        # Preserve the legacy empty-string result for an explicit end (or
        # truncated empty output); only implicit tool entry uses None.
        return (
            reasoning or None
        ) if boundary.implicit_end else reasoning, content or None

    def is_reasoning_output_end(
        self, input_ids: Sequence[int], delta_ids: Sequence[int], text: str
    ) -> bool:
        boundary = self._stream_boundary
        return (
            boundary.content_start is not None and len(text) >= boundary.content_start
        )

    def extract_reasoning_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
    ) -> DeltaMessage | None:
        if not previous_token_ids:
            self._stream_boundary = self._new_boundary()
            self._boundary_tokens_seen = 0
        boundary = self._stream_boundary
        self._observe_boundary(
            boundary, current_token_ids, self._boundary_tokens_seen, current_text
        )
        self._boundary_tokens_seen = len(current_token_ids)
        # Token ids may be ahead of text because stop lookback holds a suffix.
        # Keep assigning delayed text to reasoning until its true offset, and
        # suppress only the actual marker span (possibly across many deltas).
        lo, hi = len(previous_text), len(current_text)
        reasoning_end = boundary.reasoning_end
        reasoning = current_text[
            max(lo, boundary.reasoning_start) : min(hi, reasoning_end)
            if reasoning_end is not None
            else hi
        ]
        content = (
            current_text[max(lo, boundary.content_start) : hi]
            if boundary.content_start is not None
            else ""
        )
        if not reasoning and not content:
            return None
        # Preserve unset fields on ordinary deltas. Serving serializes unset
        # and explicitly-null fields differently, even if their values agree.
        if boundary.content_start is None or (
            boundary.reasoning_end is not None and hi <= boundary.reasoning_end
        ):
            return DeltaMessage(reasoning=reasoning)
        if lo >= boundary.content_start:
            return DeltaMessage(content=content)
        return DeltaMessage(reasoning=reasoning or None, content=content or None)
