# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact decode Top-K: row isolation, strides, ties and dynamic graph lengths."""

import os

import pytest
import torch

from vllm import _custom_ops as _ops  # noqa: F401


@pytest.fixture(scope="module", autouse=True)
def require_sm70():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("SM70 required")


@pytest.mark.parametrize("rows", (1, 2, 3, 4, 8, 16, 17))
@pytest.mark.parametrize("padding", (0, 19))
def test_exact_batch_topk_dynamic_graph(rows, padding):
    torch.manual_seed(20927)
    columns = 65600  # Padded compressed-key capacity for a 256K context.
    storage = torch.empty(rows, columns + padding, device="cuda")
    logits = storage[:, :columns]
    lengths = torch.full((rows,), 2048, dtype=torch.int32, device="cuda")
    output_storage = torch.full(
        (rows * 512 + 16,), -77, dtype=torch.int32, device="cuda"
    )
    candidate = output_storage[8:-8].view(rows, 512)
    control = torch.empty_like(candidate)
    op = torch.ops._C.qsa_lexicographic_topk
    logits.normal_()
    op(logits, lengths, candidate, 512, True)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op(logits, lengths, candidate, 512, True)

    for case, length in enumerate((-1, 0, 511, 512, 513, 2048, 2304, 2305, 65536)):
        logits.normal_()
        if case % 3 == 1:
            logits.copy_(torch.arange(columns, device="cuda") % 7 - 3)
        elif case % 3 == 2:
            logits.zero_()
            logits[:, ::2] = -0.0
        logits[:, 5::31] = -float("inf")
        logits[:, 7::43] = float("inf")
        # Neighbouring rows deliberately use different lengths/score order.
        row_lengths = [length + row * 17 for row in range(rows)]
        lengths.copy_(torch.tensor(row_lengths, dtype=torch.int32, device="cuda"))
        odd = torch.arange(rows, device="cuda") % 2 == 1
        logits.mul_(torch.where(odd, -1, 1)[:, None])
        candidate.fill_(-77)
        graph.replay()
        op(logits, lengths, control, 512)
        assert torch.equal(candidate, control)
        assert torch.all(output_storage[:8] == -77)
        assert torch.all(output_storage[-8:] == -77)
        # Stable score sort supplies an independent lower-index tie oracle;
        # the kernel emits the selected set in increasing index order.
        for row, raw_length in enumerate(row_lengths):
            n = min(max(raw_length, 0), columns)
            selected = torch.argsort(logits[row, :n], descending=True, stable=True)
            selected = selected[:512].sort().values.to(torch.int32)
            expected = torch.full((512,), -1, dtype=torch.int32, device="cuda")
            expected[: selected.numel()] = selected
            assert torch.equal(candidate[row], expected)


def test_empty_batch_topk():
    logits = torch.empty(0, 2048, device="cuda")
    lengths = torch.empty(0, dtype=torch.int32, device="cuda")
    output = torch.empty(0, 512, dtype=torch.int32, device="cuda")
    torch.ops._C.qsa_lexicographic_topk(logits, lengths, output, 512, True)


@pytest.mark.parametrize("rows", (4, 16))
def test_qwen4_compact_topk_with_expansion_is_exact(rows):
    from vllm.models.qwen4_exp.nvidia.ops.qsa import expand_qsa_block_indices_cuda
    from vllm.models.qwen4_exp.nvidia.ops.qsa_shared_key import load_operator

    assert load_operator()
    device = "cuda"
    columns = 4096
    scores = (torch.arange(columns + 3, device=device) % 17).float()
    logits = scores.repeat(rows, 1)[:, :columns]
    # Exercise a short unranked prefix, decode-ranked prefix, and a long
    # compact prefix. Include equal cutoff scores and all open-block widths.
    requests = torch.arange(rows, device=device, dtype=torch.int32) % 3
    lengths = torch.tensor([448, 8216, 15832], device=device, dtype=torch.int32)
    positions = lengths[requests].long() - 8 + (torch.arange(rows, device=device) % 4)
    visible = (
        torch.minimum(positions + 1, lengths[requests])
        .div(4, rounding_mode="floor")
        .int()
    )
    blocks = torch.empty(rows, 512, device=device, dtype=torch.int32)
    actual = torch.empty(rows, 2051, device=device, dtype=torch.int32)
    torch.ops._C.qsa_lexicographic_topk_v154(logits, visible, blocks, 512, True)
    expected = expand_qsa_block_indices_cuda(
        blocks, positions, lengths, requests, 4, 2048
    )
    torch.ops.vllm_sm70_qsa_indexer.run_compact_topk_expand(
        logits,
        visible,
        blocks,
        positions,
        lengths,
        requests,
        actual,
        True,
    )
    assert torch.equal(actual, expected)


def test_qwen4_short_history_selection_matches_full_scoring_in_graph():
    from vllm.models.qwen4_exp.nvidia.ops.qsa import (
        expand_qsa_block_indices_cuda,
        qsa_store_cache_rows,
    )
    from vllm.models.qwen4_exp.nvidia.ops.qsa_shared_key import load_operator

    assert load_operator()
    torch.manual_seed(348)
    device, rows, columns = "cuda", 4, 2048
    q = torch.randn(rows, 4, 128, device=device, dtype=torch.float16)
    keys = torch.randn(columns, 128, device=device, dtype=torch.float16)
    cache = torch.empty(64, 32, 1, 132, device=device, dtype=torch.int8)
    qsa_store_cache_rows(cache, torch.arange(columns, device=device), keys)
    table = torch.arange(64, device=device, dtype=torch.int32)[None]
    requests = torch.zeros(rows, device=device, dtype=torch.int32)
    positions = torch.arange(rows, device=device)
    lengths = torch.tensor([rows], device=device, dtype=torch.int32)
    scores = torch.empty(rows, columns, device=device)
    visible = torch.empty_like(requests)
    blocks = torch.empty(rows, 512, device=device, dtype=torch.int32)
    old_scores = torch.empty_like(scores)
    old_visible = torch.empty_like(visible)
    old_blocks = torch.empty_like(blocks)
    out = torch.empty(rows, 2051, device=device, dtype=torch.int32)
    indexer = torch.ops.vllm_sm70_qsa_indexer
    metadata = (q, cache, table, requests, positions, lengths, 128**0.5, 4)

    def run():
        indexer.run_batch_for_topk(scores, visible, *metadata)
        indexer.run_compact_topk_expand(
            scores, visible, blocks, positions, lengths, requests, out, True
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for length in (63, 2048, 2051, 2052, 4096, 63):
        lengths.fill_(length)
        positions.copy_(torch.arange(length - rows, length, device=device))
        indexer.run_batch(old_scores, old_visible, *metadata)
        torch.ops._C.qsa_lexicographic_topk_v154(
            old_scores, old_visible, old_blocks, 512, True
        )
        expected = expand_qsa_block_indices_cuda(
            old_blocks, positions, lengths, requests, 4, 2048
        )
        graph.replay()
        assert torch.equal(out, expected)


@pytest.mark.parametrize(
    "rows,columns",
    [(1, 32767), (4, 32768), (5, 8364), (20, 32844), (32, 65600), (33, 32844)],
)
def test_long_score_selection_keeps_exact_cutoff_and_order(rows, columns):
    """Narrow score bands and FP16 overflow cannot discard FP32 candidates."""
    torch.manual_seed(20261011)
    logits = torch.empty(rows, columns + 7, device="cuda")[:, :columns]
    lengths = torch.full((rows,), columns, device="cuda", dtype=torch.int32)
    output = torch.empty(rows, 512, device="cuda", dtype=torch.int32)
    op = torch.ops._C.qsa_lexicographic_topk
    logits.normal_()
    op(logits, lengths, output, 512)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op(logits, lengths, output, 512)
    for distribution in (
        "random",
        "narrow",
        "overflow",
        "cutoff",
        "short",
        "uniform_prefix",
        "uniform_tail",
        "uniform_middle",
    ):
        logits.normal_()
        lengths.fill_(columns)
        if distribution == "narrow":
            logits.copy_(1 + torch.rand_like(logits) / 10000)
        elif distribution == "overflow":
            logits.copy_(70000 + torch.rand_like(logits) * 10000)
        elif distribution == "cutoff":
            logits.fill_(1)
            logits[:, 100:500] = float("inf")
        elif distribution == "short":
            lengths.copy_(torch.arange(rows, device="cuda", dtype=torch.int32) + 500)
        elif distribution == "uniform_prefix":
            logits[:, :1024] = 0
        elif distribution == "uniform_tail":
            logits[:, 1024:] = 10
        elif distribution == "uniform_middle":
            logits[:, 1024:-1024] = 10
        graph.replay()
        for row, length in enumerate(lengths.tolist()):
            chosen = (
                torch.argsort(logits[row, :length], descending=True, stable=True)[:512]
                .sort()
                .values.to(torch.int32)
            )
            expected = torch.full((512,), -1, device="cuda", dtype=torch.int32)
            expected[: chosen.numel()] = chosen
            assert torch.equal(output[row], expected), (distribution, row)


def test_independent_selection_graphs_keep_their_own_addresses():
    """A later, larger capture cannot redirect an earlier graph's buffers."""
    op = torch.ops._C.qsa_lexicographic_topk
    captures = []
    for rows, columns in ((1, 32844), (4, 65688)):
        logits = torch.arange(columns, device="cuda", dtype=torch.float32)
        logits = logits.repeat(rows, 1)
        lengths = torch.full((rows,), columns, device="cuda", dtype=torch.int32)
        output = torch.empty(rows, 512, device="cuda", dtype=torch.int32)
        op(logits, lengths, output, 512)
        torch.accelerator.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            op(logits, lengths, output, 512)
        captures.append((graph, logits, lengths, output))
    for step in range(3):
        for graph, logits, lengths, output in reversed(captures):
            lengths.fill_(logits.shape[1] - step * 1000)
            graph.replay()
            expected = torch.arange(
                logits.shape[1] - step * 1000 - 512,
                logits.shape[1] - step * 1000,
                device="cuda",
                dtype=torch.int32,
            )
            assert torch.equal(output, expected.expand_as(output))


# The release configuration keeps 1CatAI #1171 opt-in; the native launcher reads
# VLLM_SM70_QSA_COMPACT_TOPK once per process, so set it at collection
# time (before any test runs).
os.environ.setdefault("VLLM_SM70_QSA_COMPACT_TOPK", "1")
