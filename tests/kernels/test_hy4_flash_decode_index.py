# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

import pytest
import torch

from vllm.models.hy_v4_flash.sm70.dcp import (
    TOPK,
    pack_dcp_topk_candidates,
    stable_topk_from_gathered_candidates_triton,
)
from vllm.models.hy_v4_flash.sm70.kernels import index_scores
from vllm.platforms import current_platform

PAGE, PAGES_PER_BLOCK, RATIO = 8, 4, 4
VOLTA = pytest.mark.skipif(
    not current_platform.is_device_capability(70), reason="Volta Tensor Cores required"
)


@pytest.fixture
def should_do_global_cleanup_after_test() -> bool:
    return False


def score_inputs(device, rows, groups, int8, world, rank=0):
    width = min(rows, 6)
    reqs = rows // width
    rng = torch.Generator(device=device).manual_seed(87 + rank)
    q = torch.randn(rows, 16, 128, generator=rng, device=device).half() / 4
    weights = torch.randn(rows, 16, generator=rng, device=device) / 32
    blocks = (groups + PAGE * PAGES_PER_BLOCK - 1) // (PAGE * PAGES_PER_BLOCK)
    table = torch.stack(
        [
            torch.randperm(blocks, dtype=torch.int32, generator=rng, device=device)
            + req * blocks
            for req in range(reqs)
        ]
    ).repeat_interleave(width, dim=0)
    shape = (reqs * blocks * PAGES_PER_BLOCK, PAGE)
    if int8:
        codes = torch.randint(
            -127, 128, (*shape, 128), generator=rng, device=device, dtype=torch.int8
        )
        scale = torch.rand((*shape, 1), generator=rng, device=device) / 128 + 1 / 128
        pool = torch.cat((codes, scale.view(torch.int8)), dim=-1)
    else:
        pool = torch.randn((*shape, 128), generator=rng, device=device).half()
    # Different request lengths, with per-row causality at a group boundary.
    ends = (groups - torch.arange(reqs, device=device) % 7) * world * RATIO - 1
    lengths = (
        (ends[:, None] + torch.arange(1 - width, 1, device=device)).flatten().int()
    )
    slots = torch.zeros(rows, device=device, dtype=torch.int64)
    return q, weights, pool, table, lengths, slots


def old_scores(inputs, out, group_topk, world, rank):
    q, w, pool, table, lengths, slots = inputs
    return index_scores(
        q,
        w,
        pool,
        table,
        0,
        out.shape[1],
        RATIO,
        PAGES_PER_BLOCK,
        logits=out,
        lengths=lengths,
        slots=slots,
        group_topk=group_topk,
        world=world,
        rank=rank,
    )


def new_scores(inputs, out, group_topk, world, rank):
    from vllm.models.hy_v4_flash.sm70.index_scores_tc import index_scores_tc

    q, w, pool, table, lengths, slots = inputs
    return index_scores_tc(
        q,
        w,
        pool,
        table,
        out,
        lengths,
        slots,
        RATIO,
        PAGES_PER_BLOCK,
        group_topk,
        world,
        rank,
        min(q.shape[0], 6),
    )


def reference_scores(inputs, groups, group_topk, world, rank):
    q, weights, pool, table, lengths, slots = inputs
    groups_ids = torch.arange(groups, device=q.device)
    upper = torch.where(
        (slots >= 0) & (lengths > group_topk * RATIO), (lengths - 1) // RATIO, 0
    )
    local = (upper + world - 1 - rank) // world
    live = groups_ids < local[:, None]
    results = []
    width = min(q.shape[0], 6)
    for start in range(0, q.shape[0], width):
        pages = groups_ids // PAGE
        physical = table[start, pages // PAGES_PER_BLOCK] * PAGES_PER_BLOCK
        keys = pool[physical + pages % PAGES_PER_BLOCK, groups_ids % PAGE]
        scale = (
            keys[:, 128:].contiguous().view(torch.float32).flatten()
            if (pool.dtype == torch.int8)
            else 1
        )
        stop = start + width
        dot = q[start:stop].double() @ keys[:, :128].double().T
        sums = (dot.relu() * weights[start:stop, :, None]).sum(1) * scale
        results.append(sums)
    return torch.cat(results).masked_fill(~live, -torch.inf), live, local


def compare_scores(actual, reference, live, world):
    torch.testing.assert_close(
        actual[live].double(), reference[live], atol=2e-5, rtol=2e-5
    )
    if world == 1:
        assert actual[~live].isneginf().all()


def check_winners(ids, scores, reference, k):
    # A changed set is valid only within the measured row-wise error of
    # the FP64 cutoff. Also check cardinality and that IDs are not repeated.
    count = reference.isfinite().sum(-1).clamp(max=k)
    valid = ids >= 0
    assert torch.equal(valid.sum(-1), count)
    chosen = torch.zeros_like(scores, dtype=torch.bool)
    row, col = valid.nonzero(as_tuple=True)
    chosen[row, ids[row, col].long()] = True
    assert torch.equal(chosen.sum(-1), count)
    assert reference[chosen].isfinite().all()
    err = (scores - reference).abs().masked_fill(~reference.isfinite(), 0).amax(1)
    cutoff = reference.topk(k, dim=1).values[:, -1:]
    assert (reference >= cutoff - 2 * err[:, None])[chosen].all()
    assert not ((reference > cutoff + 2 * err[:, None]) & ~chosen).any()


@VOLTA
@pytest.mark.parametrize("int8", [False, True])
@pytest.mark.parametrize(
    "rows,groups,world", [(1, 41, 1), (6, 2053, 1), (48, 8193, 4), (6, 131073, 1)]
)
def test_volta_decode_scores(rows, groups, world, int8):
    k = 12 if groups < 64 else TOPK
    refs = []
    old_parts: list[torch.Tensor] = []
    new_parts: list[torch.Tensor] = []
    old_packed: list[torch.Tensor] = []
    new_packed: list[torch.Tensor] = []
    for rank in range(world):
        inputs = score_inputs("cuda", rows, groups, int8, world, rank)
        if rows == 48:
            # One graph padding request, plus one short but live request.
            inputs[-1][-6:] = -1
            inputs[-2][6:12] = 128
        ref, live, local = reference_scores(inputs, groups, k, world, rank)
        refs.append(ref)
        for scorer, parts, packed in (
            (old_scores, old_parts, old_packed),
            (new_scores, new_parts, new_packed),
        ):
            out = torch.full((rows, groups), torch.nan, device="cuda")
            scorer(inputs, out, k, world, rank)
            compare_scores(out, ref, live, world)
            if world > 1:
                # Native rank-local selection and the same candidate packing
                # as select_history; concatenation stands in for all_gather.
                ids = torch.empty((rows, k), device="cuda", dtype=torch.int32)
                torch.ops._C.qsa_lexicographic_topk(out, local, ids, k)
                check_winners(ids, out, ref, k)
                pairs = out.new_empty((rows, k, 2))
                pack_dcp_topk_candidates[(rows,)](
                    out, ids, pairs, groups, world, rank, k, num_warps=8
                )
                packed.append(pairs)
            parts.append(out.masked_fill(~live, -torch.inf))
    ref = torch.stack(refs, dim=-1).flatten(1)
    results = []
    for parts, packed in ((old_parts, old_packed), (new_parts, new_packed)):
        scores = torch.stack(parts, dim=-1).flatten(1)
        if world > 1:
            ids = torch.empty((rows, k), device="cuda", dtype=torch.int32)
            stable_topk_from_gathered_candidates_triton[(rows,)](
                torch.cat(packed, dim=1), ids, world, k, num_warps=8
            )
            ids = ids[:, : k - 1]
        else:
            vals, ids = scores.topk(k - 1)
            ids = ids.masked_fill(vals.isneginf(), -1)
        check_winners(ids, scores, ref, k - 1)
        results.append((scores, ids.sort().values))
    (old, old_ids), (new, new_ids) = results
    max_diff = (new - old).abs().masked_fill(~ref.isfinite(), 0).max()
    print(
        f"max |new-old|={max_diff:.3g}; "
        f"rows with top-k differences={(old_ids != new_ids).any(1).sum()}"
    )


@pytest.mark.parametrize("run_on_cpu", [True, False])
def test_decode_score_negative_controls(run_on_cpu):
    if run_on_cpu:
        if os.environ.get("TRITON_INTERPRET") != "1":
            pytest.skip("Triton CPU interpreter required")
        device, scorer = "cpu", old_scores
    else:
        if not current_platform.is_device_capability(70):
            pytest.skip("Volta Tensor Cores required")
        device, scorer = "cuda", new_scores
    inputs = score_inputs(device, 1, 41, True, 1)
    q, w, pool, table, _, _ = inputs
    q.zero_()
    w.zero_()
    q[0, 0, 0] = w[0, 0] = 1
    page = table[0, 0].item() * PAGES_PER_BLOCK
    pool[page, 0, 0] = 1
    ref, live, _ = reference_scores(inputs, 41, 12, 1, 0)
    out = torch.full((1, 41), torch.nan, device=device)
    scorer(inputs, out, 12, 1, 0)
    compare_scores(out, ref, live, 1)
    out[0, 0] = torch.nan  # A live score that the kernel did not write.
    with pytest.raises(AssertionError):
        compare_scores(out, ref, live, 1)
    pool[page, 0, 0] ^= 1  # Change one consumed byte: +1 becomes 0.
    scorer(inputs, out, 12, 1, 0)
    with pytest.raises(AssertionError):
        compare_scores(out, ref, live, 1)
