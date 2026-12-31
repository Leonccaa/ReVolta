# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reasoning parser for the channel format of Muse Glimmer.

The chat template ends the prompt with ``<|start|>assistant`` and the model
answers with messages addressed to a recipient::

     to=self<|message|>...reasoning...<|eom|>
    <|start|>assistant to=commentary<|message|>...progress update...<|eom|>
    <|start|>assistant to=get_weather<|message|>...tool call...<|eom|>
    <|start|>assistant to=user<|message|>...answer...<|eot|>

The channel semantics follow the Muse Glimmer parsers of upstream vLLM. Those
classify the whole output again on every delta; the splitter below keeps its
state instead, so the cost of a long reasoning stream stays linear.
"""

from collections.abc import Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, NamedTuple

import regex as re

from vllm.entrypoints.openai.engine.protocol import DeltaMessage
from vllm.reasoning.abs_reasoning_parsers import ReasoningParser
from vllm.tool_parsers.utils import partial_tag_overlap

if TYPE_CHECKING:
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.tokenizers import TokenizerLike

START = "<|start|>"
MESSAGE = "<|message|>"
EOM = "<|eom|>"
EOT = "<|eot|>"

REASONING_RECIPIENT = "self"
TOOL_CALL_END = "</atem:invoke>"
CONTENT_RECIPIENTS = ("user", "commentary")

_RECIPIENT_RE = re.compile(r"to=([^\s<]+)\s*$")
# The model sometimes leaves a channel without <|eom|> and writes the next
# header directly, so a header closes the previous body as well.
_BODY_END_RE = re.compile(r"<\|(?:eom|eot|start)\|>|to=[^\s<]+<\|message\|>")
# A tail that can still grow into such a header.
_OPEN_HEADER_RE = re.compile(r"t(?:o(?:=[^\s<]*)?)?$")
_MAX_HEADER_TOKENS = 64


class ChannelText(NamedTuple):
    recipient: str
    text: str
    # True on the first piece of a message; its text can be empty.
    opens: bool


class MuseGlimmerChannelSplitter:
    """Split generated text into recipient-addressed pieces incrementally."""

    def __init__(self) -> None:
        self._buffer = ""
        self._recipient: str | None = None
        self._framed = False

    def feed(self, text: str) -> Iterator[ChannelText]:
        self._buffer += text
        while True:
            if self._recipient is None:
                header, marker, rest = self._buffer.partition(MESSAGE)
                if not marker:
                    return
                match = _RECIPIENT_RE.search(header)
                self._recipient = match.group(1) if match else CONTENT_RECIPIENTS[0]
                self._framed = True
                self._buffer = rest
                yield ChannelText(self._recipient, "", True)
                continue

            recipient = self._recipient
            if end := _BODY_END_RE.search(self._buffer):
                body = self._buffer[: end.start()]
                is_header = end.group().endswith(MESSAGE)
                self._buffer = self._buffer[end.start() if is_header else end.end() :]
                self._recipient = None
            else:
                body = self._buffer[: self._stable_length()]
                self._buffer = self._buffer[len(body) :]
            if body:
                yield ChannelText(recipient, body, False)
            if self._recipient is not None:
                return

    def finish(self) -> ChannelText | None:
        """Release the text withheld as a possible marker or header."""
        text, self._buffer = self._buffer, ""
        if text and self._recipient is not None:
            return ChannelText(self._recipient, text, False)
        if text and not self._framed:
            # Output without any framing is a plain answer.
            return ChannelText(CONTENT_RECIPIENTS[0], text, True)
        return None

    def take_rest(self) -> str:
        """Hand the unprocessed text to another consumer."""
        text, self._buffer = self._buffer, ""
        return text

    def _stable_length(self) -> int:
        overlap = max(
            partial_tag_overlap(self._buffer, tag) for tag in (START, MESSAGE, EOM, EOT)
        )
        length = len(self._buffer) - overlap
        header = _OPEN_HEADER_RE.search(self._buffer[:length])
        return header.start() if header else length


def _tools_enabled(request: "ChatCompletionRequest | ResponsesRequest") -> bool:
    return bool(request.tools) and request.tool_choice != "none"


def _frame(recipient: str, body: str) -> str:
    return f"to={recipient}{MESSAGE}{body}{EOM}"


class MuseGlimmerReasoningParser(ReasoningParser):
    """Separate the ``self`` channel from the user-visible channels.

    Streaming hands over to the tool parser at the first message addressed to
    a tool. Without usable tools such a message is ordinary content.
    """

    def __init__(self, tokenizer: "TokenizerLike", *args, **kwargs):
        super().__init__(tokenizer, *args, **kwargs)
        self._splitter = MuseGlimmerChannelSplitter()
        self._hand_over_tools = False
        self._handed_over = False
        self._has_reasoning = False

    def adjust_request(
        self, request: "ChatCompletionRequest | ResponsesRequest"
    ) -> "ChatCompletionRequest | ResponsesRequest":
        # The channel markers are special tokens and must reach the parsers.
        request.skip_special_tokens = False
        return request

    def prepare_streaming(
        self, request: "ChatCompletionRequest | ResponsesRequest"
    ) -> None:
        self._hand_over_tools = _tools_enabled(request)

    # Token-level view, used by structured outputs: the grammar constrains the
    # body of the answer, which starts after ``to=user<|message|>``.

    def _opens_answer(self, input_ids: Sequence[int], message_index: int) -> bool:
        header = input_ids[max(0, message_index - _MAX_HEADER_TOKENS) : message_index]
        text = self.model_tokenizer.decode(list(header))
        match = _RECIPIENT_RE.search(text)
        return match is not None and match.group(1) == CONTENT_RECIPIENTS[0]

    def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        message_id, start_id = self.vocab[MESSAGE], self.vocab[START]
        for index in range(len(input_ids) - 1, -1, -1):
            if input_ids[index] == start_id:
                return False
            if input_ids[index] == message_id:
                return self._opens_answer(input_ids, index)
        return False

    def is_reasoning_end_streaming(
        self, input_ids: Sequence[int], delta_ids: Iterable[int]
    ) -> bool:
        message_id = self.vocab[MESSAGE]
        delta_ids = list(delta_ids)
        offset = len(input_ids) - len(delta_ids)
        return any(
            token == message_id and self._opens_answer(input_ids, offset + index)
            for index, token in enumerate(delta_ids)
        )

    def is_reasoning_output_end(
        self, input_ids: Sequence[int], delta_ids: Sequence[int], text: str
    ) -> bool:
        return self._handed_over

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        # The tool parser works on text.
        return []

    def count_reasoning_tokens(self, token_ids: Sequence[int]) -> int:
        message_id = self.vocab[MESSAGE]
        boundary_ids = {self.vocab[tag] for tag in (START, EOM, EOT)}
        count = 0
        header_start = 0
        in_reasoning = False
        for index, token in enumerate(token_ids):
            if token == message_id:
                start = max(header_start, index - _MAX_HEADER_TOKENS)
                header = self.model_tokenizer.decode(list(token_ids[start:index]))
                match = _RECIPIENT_RE.search(header)
                in_reasoning = (
                    match is not None and match.group(1) == REASONING_RECIPIENT
                )
                header_start = index + 1
            elif token in boundary_ids:
                in_reasoning = False
                header_start = index + 1
            elif in_reasoning:
                count += 1
        return count

    def extract_reasoning(
        self,
        model_output: str,
        request: "ChatCompletionRequest | ResponsesRequest",
    ) -> tuple[str | None, str | None]:
        splitter = MuseGlimmerChannelSplitter()
        pieces = list(splitter.feed(model_output))
        if tail := splitter.finish():
            pieces.append(tail)
        messages: list[list[str]] = []
        for piece in pieces:
            if piece.opens:
                messages.append([piece.recipient, piece.text])
            else:
                messages[-1][1] += piece.text

        reasoning = "\n".join(
            body for recipient, body in messages if recipient == REASONING_RECIPIENT
        )
        visible = [m for m in messages if m[0] != REASONING_RECIPIENT]
        if _tools_enabled(request):
            if any(
                recipient not in CONTENT_RECIPIENTS and TOOL_CALL_END in body
                for recipient, body in visible
            ):
                # The tool parser needs the framing to find its messages.
                content = "".join(_frame(*message) for message in visible)
                return reasoning or None, content
            # Without a complete call the server returns this text as it is.
            visible = [m for m in visible if m[0] in CONTENT_RECIPIENTS]
        content = "".join(body for _, body in visible)
        return reasoning or None, content or None

    def _delta(self, pieces: Iterable[ChannelText]) -> DeltaMessage | None:
        reasoning = content = ""
        for piece in pieces:
            if piece.recipient == REASONING_RECIPIENT:
                if piece.opens and self._has_reasoning:
                    reasoning += "\n"
                self._has_reasoning = True
                reasoning += piece.text
            elif piece.recipient in CONTENT_RECIPIENTS or not self._hand_over_tools:
                content += piece.text
            else:
                self._handed_over = True
                # The tool parser alone produces the output of this delta.
                pending = _frame(REASONING_RECIPIENT, reasoning) if reasoning else ""
                pending += _frame("commentary", content) if content else ""
                rest = self._splitter.take_rest()
                return DeltaMessage(
                    content=f"{pending}to={piece.recipient}{MESSAGE}{rest}"
                )
        if not reasoning and not content:
            return None
        return DeltaMessage(reasoning=reasoning or None, content=content or None)

    def extract_reasoning_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
    ) -> DeltaMessage | None:
        return self._delta(self._splitter.feed(delta_text))

    def finish_streaming(self) -> DeltaMessage | None:
        tail = self._splitter.finish()
        return self._delta([tail]) if tail else None
