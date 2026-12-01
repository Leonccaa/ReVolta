# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the HYV4 reasoning parser, using the real Hy4-flash tokenizer."""

import pytest

from tests.tool_parsers.hy_v4_utils import (
    SUFFIX,
    THINK_BEGIN,
    THINK_END,
    encode,
    load_tokenizer,
    make_request,
    stream_deltas,
)
from vllm.entrypoints.openai.engine.protocol import DeltaMessage
from vllm.reasoning import ReasoningParserManager
from vllm.reasoning.hy_v4_reasoning_parser import HYV4ReasoningParser

pytestmark = pytest.mark.skip_global_cleanup


@pytest.fixture(scope="module")
def tokenizer():
    return load_tokenizer()[0]


def _stream(parser, tokenizer, output, chunk=1):
    """Feed an output the way the serving layer does; return (reasoning, content)."""
    ids = encode(tokenizer, output)
    reasoning, content = "", ""
    prev_text = ""
    prev_ids: list[int] = []
    for text, delta_ids in stream_deltas(tokenizer, [], ids, chunk):
        cur_text, cur_ids = prev_text + text, prev_ids + delta_ids
        msg = parser.extract_reasoning_streaming(
            prev_text, cur_text, text, prev_ids, cur_ids, delta_ids
        )
        prev_text, prev_ids = cur_text, cur_ids
        if msg is None:
            continue
        assert isinstance(msg, DeltaMessage)
        reasoning += msg.reasoning or ""
        content += msg.content or ""
    return reasoning or None, content or None


def test_registered():
    assert ReasoningParserManager.get_reasoning_parser("hy_v4") is HYV4ReasoningParser


# (kwargs given to the parser, expected thinking?)
MODES = [
    ({}, True),  # template default is "high"
    ({"chat_template_kwargs": None}, True),
    ({"chat_template_kwargs": {}}, True),
    ({"chat_template_kwargs": {"reasoning_effort": "high"}}, True),
    ({"chat_template_kwargs": {"reasoning_effort": "max"}}, True),
    ({"chat_template_kwargs": {"reasoning_effort": "no_think"}}, False),
    ({"reasoning_effort": "no_think"}, False),
    (
        {
            "chat_template_kwargs": {"reasoning_effort": "high"},
            "reasoning_effort": "no_think",
        },
        True,
    ),
]


@pytest.mark.parametrize("kwargs,thinking", MODES)
def test_mode_selection(tokenizer, kwargs, thinking):
    parser = HYV4ReasoningParser(tokenizer, **kwargs)
    reasoning, content = parser.extract_reasoning(
        f"why{THINK_END}answer", make_request([], tools=False)
    )
    if thinking:
        assert (reasoning, content) == ("why", "answer")
    else:
        assert (reasoning, content) == (None, f"why{THINK_END}answer")
    assert parser.is_reasoning_end([]) is (not thinking)


THINK = {"chat_template_kwargs": {"reasoning_effort": "high"}}
NO_THINK = {"chat_template_kwargs": {"reasoning_effort": "no_think"}}

THINKING_CASES = [
    # (output, reasoning, content)
    (f"step one{THINK_END}the answer", "step one", "the answer"),
    (f"{THINK_BEGIN}step one{THINK_END}the answer", "step one", "the answer"),
    (f"step one{THINK_END}", "step one", None),
    ("truncated reasoning", "truncated reasoning", None),
    (f"{THINK_END}answer only", "", "answer only"),
    ("先想一想\n再想想" + THINK_END + "答案：42", "先想一想\n再想想", "答案：42"),
]


@pytest.mark.parametrize("output,reasoning,content", THINKING_CASES)
def test_thinking_nonstreaming(tokenizer, output, reasoning, content):
    parser = HYV4ReasoningParser(tokenizer, **THINK)
    assert parser.extract_reasoning(output, make_request([], tools=False)) == (
        reasoning,
        content,
    )


@pytest.mark.parametrize("chunk", [1, 4])
@pytest.mark.parametrize("output,reasoning,content", THINKING_CASES)
def test_thinking_streaming(tokenizer, output, reasoning, content, chunk):
    parser = HYV4ReasoningParser(tokenizer, **THINK)
    got_reasoning, got_content = _stream(parser, tokenizer, output, chunk)
    assert got_reasoning == (reasoning or None)
    assert got_content == content


@pytest.mark.parametrize("chunk", [1, 4])
def test_no_think(tokenizer, chunk):
    output = "plain answer, no reasoning\nsecond line"
    parser = HYV4ReasoningParser(tokenizer, **NO_THINK)
    assert parser.extract_reasoning(output, make_request([], tools=False)) == (
        None,
        output,
    )
    assert _stream(parser, tokenizer, output, chunk) == (None, output)


def test_token_id_queries(tokenizer):
    vocab = tokenizer.get_vocab()
    begin, end = vocab[THINK_BEGIN], vocab[THINK_END]
    thinking = HYV4ReasoningParser(tokenizer, **THINK)
    no_think = HYV4ReasoningParser(tokenizer, **NO_THINK)

    assert thinking.reasoning_start_str == THINK_BEGIN
    assert thinking.reasoning_end_str == THINK_END
    # The engine-wide config reads the delimiters from a parser built without
    # request kwargs.
    default = HYV4ReasoningParser(tokenizer)
    assert (default.reasoning_start_str, default.reasoning_end_str) == (
        THINK_BEGIN,
        THINK_END,
    )

    # A prompt that ends in the injected start token is still reasoning.
    assert not thinking.is_reasoning_end([5, 6, begin])
    assert not thinking.is_reasoning_end([5, end, 6, begin])  # earlier turn closed
    assert thinking.is_reasoning_end([5, begin, 6, end, 7])
    assert no_think.is_reasoning_end([5, begin])

    assert thinking.is_reasoning_end_streaming([1, 2], [2, end])
    assert not thinking.is_reasoning_end_streaming([1, 2], [2])

    assert thinking.extract_content_ids([1, 2, end, 3, 4]) == [3, 4]
    assert thinking.extract_content_ids([1, 2, end]) == []
    assert thinking.extract_content_ids([1, 2]) == []
    assert no_think.extract_content_ids([1, 2]) == [1, 2]

    assert thinking.count_reasoning_tokens([1, 2, end, 3]) == 2
    assert thinking.count_reasoning_tokens([begin, 1, 2, end, 3]) == 2
    assert thinking.count_reasoning_tokens([1, 2, 3]) == 3  # truncated
    assert no_think.count_reasoning_tokens([1, 2, end, 3]) == 0


# ---------------------------------------------------------------------------
# Streaming boundary confirmation (upstream vllm-project/vllm#68689).
#
# The boundary is confirmed in decoded text, not in the token ids, because the
# detokenizer can split the delimiter across deltas or withhold it until a
# later engine step. These tests therefore drive text and ids separately.
# ---------------------------------------------------------------------------


def _feed(parser, steps, *, finish=True):
    """Feed hand-made ``(delta_text, delta_token_ids)`` steps to ``parser``.

    Returns ``(reasoning, content, flush, ended_at)``: the accumulated deltas,
    the message ``finish_streaming()`` released at the end of the stream (if
    any), and the index of the step that confirmed the reasoning end.
    """
    reasoning, content = "", ""
    flush = None
    ended_at = None
    prev_text: str = ""
    prev_ids: list[int] = []
    for i, (text, ids) in enumerate(steps):
        cur_text, cur_ids = prev_text + text, prev_ids + list(ids)
        msg = parser.extract_reasoning_streaming(
            prev_text, cur_text, text, prev_ids, cur_ids, list(ids)
        )
        if ended_at is None and parser.is_reasoning_output_end(
            cur_ids, list(ids), cur_text
        ):
            ended_at = i
        if msg is not None:
            reasoning += msg.reasoning or ""
            content += msg.content or ""
        prev_text, prev_ids = cur_text, cur_ids
    if finish:
        flush = parser.finish_streaming()
        if flush is not None:
            reasoning += flush.reasoning or ""
            content += flush.content or ""
    return reasoning or None, content or None, flush, ended_at


def _split_offsets(text):
    return [(text[:i], text[i:]) for i in range(1, len(text))]


def test_delimiter_split_across_two_deltas(tokenizer):
    end_id = tokenizer.get_vocab()[THINK_END]
    parser = HYV4ReasoningParser(tokenizer, **THINK)
    reasoning, content, flush, ended_at = _feed(
        parser,
        [
            ("thinking", [1]),
            ("</think", [end_id]),  # the step cuts the delimiter in half
            (f"{SUFFIX}> done", [2]),
        ],
    )
    assert (reasoning, content) == ("thinking", " done")
    assert (flush, ended_at) == (None, 2)


def test_any_split_of_the_delimiter_is_buffered(tokenizer):
    """No cut point may leak a delimiter fragment into either channel."""
    ids = encode(tokenizer, f"thinking{THINK_END}")
    for head, tail in _split_offsets(f"thinking{THINK_END}"):
        parser = HYV4ReasoningParser(tokenizer, **THINK)
        reasoning, content, _, ended_at = _feed(parser, [(head, ids), (tail, [])])
        assert content is None, (head, tail)
        assert reasoning == "thinking", (head, tail)
        assert ended_at == 1, (head, tail)


def test_delimiter_text_withheld_by_stop_buffer(tokenizer):
    """The end token arrives one engine step before its text does."""
    end_id = tokenizer.get_vocab()[THINK_END]
    parser = HYV4ReasoningParser(tokenizer, **THINK)
    reasoning, content, _, ended_at = _feed(
        parser,
        [
            ("thinking", encode(tokenizer, "thinking")),
            ("", [end_id]),  # token seen, text held back by the stop-string buffer
            (f"{THINK_END} done", [3]),
        ],
    )
    assert (reasoning, content) == ("thinking", " done")
    assert ended_at == 2


def test_truncated_delimiter_released_at_stream_end(tokenizer):
    end_id = tokenizer.get_vocab()[THINK_END]
    parser = HYV4ReasoningParser(tokenizer, **THINK)
    withheld = f"</think{SUFFIX}"
    reasoning, content, flush, ended_at = _feed(
        parser, [("thinking", [1]), (withheld, [end_id])]
    )
    assert content is None
    assert ended_at is None
    assert flush is not None and flush.reasoning == withheld
    assert reasoning == f"thinking{withheld}"
    # Idempotent: once released, the buffer is empty.
    assert parser.finish_streaming() is None


def test_truncated_reasoning_flushed_by_parse_delta(tokenizer):
    """The serving layer reaches the flush through ``Parser.parse_delta``."""
    from tests.tool_parsers.hy_v4_utils import new_parser

    begin_id = tokenizer.get_vocab()[THINK_BEGIN]
    end_id = tokenizer.get_vocab()[THINK_END]
    request = make_request([{"role": "user", "content": "hi"}])
    parser = new_parser(tokenizer, request, {"reasoning_effort": "high"})
    steps = [("thinking", encode(tokenizer, "thinking")), ("</think", [end_id])]

    reasoning, content = "", ""
    for i, (text, ids) in enumerate(steps):
        msg = parser.parse_delta(
            delta_text=text,
            delta_token_ids=list(ids),
            request=request,
            prompt_token_ids=[1, begin_id],
            finished=i == len(steps) - 1,
        )
        if msg is not None:
            reasoning += msg.reasoning or ""
            content += msg.content or ""
    assert content == ""
    assert reasoning == "thinking</think"


def test_no_think_passes_delimiter_text_through(tokenizer):
    parser = HYV4ReasoningParser(tokenizer, **NO_THINK)
    reasoning, content, flush, ended_at = _feed(
        parser, [("answer", [1]), (f"{THINK_END}more", [2])]
    )
    assert reasoning is None
    assert content == f"answer{THINK_END}more"
    assert (flush, ended_at) == (None, 0)


class _SpecialDelimiterTokenizer:
    """The real tokenizer with the think end delimiter registered as special."""

    def __init__(self, inner):
        self._inner = inner
        self.all_special_ids = list(inner.all_special_ids) + [
            inner.get_vocab()[THINK_END]
        ]

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _plain_request():
    return make_request([{"role": "user", "content": "hi"}], tools=False)


def test_adjust_request_keeps_delimiter_visible(tokenizer):
    # This checkpoint does not register `</think:SUF>` as a special token, so
    # its text survives `skip_special_tokens=True` and must not be disturbed.
    assert (
        HYV4ReasoningParser(tokenizer, **THINK)
        .adjust_request(_plain_request())
        .skip_special_tokens
        is True
    )

    special = HYV4ReasoningParser(_SpecialDelimiterTokenizer(tokenizer), **THINK)
    assert special.adjust_request(_plain_request()).skip_special_tokens is False, (
        "a special delimiter is stripped from the text the boundary is read from"
    )

    # no_think emits no delimiter, so it keeps the default.
    no_think = HYV4ReasoningParser(_SpecialDelimiterTokenizer(tokenizer), **NO_THINK)
    assert no_think.adjust_request(_plain_request()).skip_special_tokens is True


def _plain_end_ids(tokenizer):
    """The end delimiter spelled with ordinary tokens (same decoded text)."""
    ids = encode(tokenizer, "<") + encode(tokenizer, THINK_END[1:])
    assert tokenizer.decode(ids) == THINK_END
    assert tokenizer.get_vocab()[THINK_END] not in ids
    return ids


def _lagged(deltas, lag):
    """Text arrives ``lag`` deltas after its ids, as under stop-string buffering."""
    texts = [""] * lag + [t for t, _ in deltas]
    out = [(texts[i], ids) for i, (_, ids) in enumerate(deltas)]
    out[-1] = ("".join(texts[len(deltas) - 1 :]), out[-1][1])
    return out


@pytest.mark.parametrize("chunk,lag", [(1, 0), (1, 3), (8, 0), (64, 0)])
def test_tool_call_survives_a_text_only_end_delimiter(tokenizer, chunk, lag):
    """The model can spell the end delimiter with ordinary tokens; the tool
    call that follows must still reach the tool parser."""
    from tests.tool_parsers.hy_v4_utils import (
        ARG_KEY_BEGIN,
        ARG_KEY_END,
        ARG_VALUE_BEGIN,
        ARG_VALUE_END,
        TOOL_CALL_BEGIN,
        TOOL_CALL_END,
        TOOL_CALLS_BEGIN,
        TOOL_CALLS_END,
        TOOLS,
        new_parser,
        stream_deltas,
    )

    name, arg = TOOLS[0].function.name, "city"
    begin_id = tokenizer.get_vocab()[THINK_BEGIN]
    request = make_request([{"role": "user", "content": "hi"}])
    parser = new_parser(tokenizer, request, {"reasoning_effort": "high"})
    call = (
        f"{TOOL_CALLS_BEGIN}{TOOL_CALL_BEGIN}{name}{ARG_KEY_BEGIN}{arg}"
        f"{ARG_KEY_END}{ARG_VALUE_BEGIN}Paris{ARG_VALUE_END}{TOOL_CALL_END}"
        f"{TOOL_CALLS_END}"
    )
    ids = (
        encode(tokenizer, "I should call the tool.")
        + _plain_end_ids(tokenizer)
        + encode(tokenizer, call)
    )
    prompt = [1, begin_id]
    deltas = _lagged(stream_deltas(tokenizer, prompt, ids, chunk), lag)

    reasoning, content, names = "", "", []
    for i, (text, delta_ids) in enumerate(deltas):
        msg = parser.parse_delta(
            delta_text=text,
            delta_token_ids=list(delta_ids),
            request=request,
            prompt_token_ids=prompt,
            finished=i == len(deltas) - 1,
        )
        if msg is None:
            continue
        reasoning += msg.reasoning or ""
        content += msg.content or ""
        names += [tc.function.name for tc in msg.tool_calls if tc.function.name]
    assert reasoning == "I should call the tool."
    assert TOOL_CALLS_BEGIN not in content and TOOL_CALL_BEGIN not in content
    assert names == [name]


def _grouped_deltas(tokenizer, prompt_ids, ids, sizes, hold_text):
    """Engine-style detokenization, then ``sizes`` ids per delta; with
    ``hold_text`` all text is released on the last delta (stop buffering)."""
    from tests.tool_parsers.hy_v4_utils import stream_deltas

    pieces = stream_deltas(tokenizer, prompt_ids, ids, 1)
    out, i = [], 0
    for size in sizes:
        part = pieces[i : i + size]
        out.append(("".join(t for t, _ in part), [x for _, d in part for x in d]))
        i += size
    assert i == len(pieces)
    if hold_text:
        text = "".join(t for t, _ in out)
        out = [("", d) for _, d in out[:-1]] + [(text, out[-1][1])]
    return out


@pytest.mark.parametrize(
    "query,schedule,hold_text",
    [
        # A long argument flushed as first token + the rest (stream interval).
        ("word " * 400, "first_then_rest", False),
        # The argument quotes the delimiter, which the template encodes as the
        # atomic id; the real boundary is spelled with ordinary ids.
        (f"why did {THINK_END} leak", "batches_of_64", False),
        # A stop string holds all text back until the final delta.
        ("weather in Paris", "per_token", True),
    ],
)
def test_text_boundary_cuts_ids_at_the_first_delimiter(
    tokenizer, query, schedule, hold_text
):
    import json

    from tests.tool_parsers.hy_v4_utils import (
        TOOL_CALLS_BEGIN,
        assistant_turn,
        load_tokenizer,
        model_output_via_template,
        new_parser,
    )

    template = load_tokenizer()[1]
    request = make_request([{"role": "user", "content": "find it"}])
    prompt, output = model_output_via_template(
        tokenizer,
        template,
        [{"role": "user", "content": "find it"}],
        assistant_turn(
            reasoning="I should search.", tool_calls=[("search", {"query": query})]
        ),
        reasoning_effort="high",
    )
    end_id = tokenizer.get_vocab()[THINK_END]
    ids = encode(tokenizer, output)
    first = ids.index(end_id)
    ids = ids[:first] + _plain_end_ids(tokenizer) + ids[first + 1 :]
    prompt_ids = encode(tokenizer, prompt)
    n = len(ids)
    sizes = {
        "first_then_rest": [1, n - 1],
        "batches_of_64": [min(64, n - i) for i in range(0, n, 64)],
        "per_token": [1] * n,
    }[schedule]
    deltas = _grouped_deltas(tokenizer, prompt_ids, ids, sizes, hold_text)

    parser = new_parser(tokenizer, request, {"reasoning_effort": "high"})
    content, name, args = "", None, ""
    for i, (text, delta_ids) in enumerate(deltas):
        msg = parser.parse_delta(
            delta_text=text,
            delta_token_ids=delta_ids,
            request=request,
            prompt_token_ids=prompt_ids,
            finished=i == len(deltas) - 1,
        )
        if msg is None:
            continue
        content += msg.content or ""
        for tc in msg.tool_calls:
            if tc.function and tc.function.name:
                name = tc.function.name
            if tc.function and tc.function.arguments:
                args += tc.function.arguments
    assert TOOL_CALLS_BEGIN not in content
    assert name == "search"
    assert json.loads(args) == {"query": query}
