# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""INT8 index rows score exactly like their FP16 dequantization.

Each row is [128 x int8 code][FP32 scale at byte 128] (132 B, 4 B aligned).
The native readers restore FP16(code * scale) inside the key tile loader, so
their scores must equal the FP16 kernels run on the dequantized FP16 cache.
"""

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.models.qwen4_exp.nvidia.ops.qsa_shared_key import (
    maybe_batched_decode_scores,
    shared_key_reason,
)

INT8_ROW_BYTES = 132

sm70 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
    reason="requires SM70",
)


def quantize_rows(keys: torch.Tensor, page_bytes: int | None = None):
    """Encode [pages, rows, 1, 128] keys; return (int8 cache, FP16 reference)."""
    pages, rows = keys.shape[:2]
    k = keys.float()
    scale = k.abs().amax(-1, keepdim=True) / 127
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    codes = torch.round(k / scale).clamp(-127, 127).to(torch.int8)
    reference = (codes.float() * scale).to(torch.float16)
    page_bytes = page_bytes or rows * INT8_ROW_BYTES
    storage = torch.zeros(pages * page_bytes, dtype=torch.int8, device=keys.device)
    cache = storage.as_strided(
        (pages, rows, 1, INT8_ROW_BYTES), (page_bytes, INT8_ROW_BYTES, 0, 1)
    )
    cache[..., :128] = codes
    cache[..., 128:] = scale.contiguous().view(torch.int8)
    return cache, reference


@sm70
@pytest.mark.parametrize("rows", [2, 8, 40])
@pytest.mark.parametrize("position_dtype", [torch.int32, torch.int64])
def test_run_batch_and_topk_int8_match_dequantized_fp16(rows, position_dtype):
    torch.manual_seed(1301 + rows)
    # Rows=40 scores past 400 CTAs x 32 columns, so each CTA prefetches its
    # next INT8 key tile.
    dev, width, page = "cuda", 16384 if rows == 40 else 4096, 204
    pages = (width + page - 1) // page
    q = torch.randn(rows, 4, 128, device=dev).half()
    keys = torch.randn(pages, page, 1, 128, device=dev)
    keys[1, 3].zero_()  # All-zero rows restore to zero.
    # A Host KV-style padded page stride: a multiple of 4 B, not of 8 B.
    cache, reference = quantize_rows(keys, page_bytes=page * 132 + 4)
    table = torch.randperm(pages, device=dev, dtype=torch.int32)[None, :]
    table[0, 5] = -1
    requests = torch.zeros(rows, device=dev, dtype=torch.int32)
    positions = width * 4 - rows + torch.arange(rows, device=dev, dtype=position_dtype)
    lengths = torch.full((1,), width * 4, device=dev, dtype=torch.int32)
    if rows <= 8:
        assert shared_key_reason(q, cache, table, requests, positions, lengths) is None
    meta = (table, requests, positions, lengths, 4.0, 4)

    def score(key_cache):
        scores = torch.full((rows, width), float("nan"), device=dev)
        visible = torch.empty(rows, device=dev, dtype=torch.int32)
        ops.sm70_qsa_indexer_run_batch(scores, visible, q, key_cache, *meta)
        return scores, visible

    def topk(key_cache):
        out = torch.empty(rows, 512, device=dev, dtype=torch.int32)
        scores = torch.empty(rows, width, device=dev)
        visible = torch.empty(rows, device=dev, dtype=torch.int32)
        ws = [
            torch.zeros(rows, n, device=dev, dtype=torch.int32)
            for n in (512, 512, 8192, 8192, 8)
        ]
        ops.sm70_qsa_indexer_run_topk(out, scores, visible, *ws, q, key_cache, *meta)
        return out, scores, visible

    def assert_same(got, want):
        # Scores are only written in each row's visible prefix.
        (got_scores, got_visible), (want_scores, want_visible) = got, want
        assert torch.equal(got_visible, want_visible)
        for row in range(rows):
            n = int(want_visible[row])
            assert torch.equal(got_scores[row, :n], want_scores[row, :n])

    assert_same(score(cache), score(reference))
    got, want = topk(cache), topk(reference)
    assert torch.equal(got[0], want[0])
    assert_same(got[1:], want[1:])


@sm70
@pytest.mark.parametrize("nreq", [2, 4, 8])
@pytest.mark.parametrize("position_dtype", [torch.int32, torch.int64])
def test_batched_decode_int8_matches_dequantized_fp16(nreq, position_dtype):
    torch.manual_seed(1777 + nreq)
    dev, page, per_req = "cuda", 204, 8
    rows = 8 * nreq
    pages = nreq * per_req
    q = torch.randn(rows, 4, 128, device=dev).half()
    keys = torch.randn(pages, page, 1, 128, device=dev)
    cache, reference = quantize_rows(keys, page_bytes=page * 132 + 4)
    table = torch.randperm(pages, device=dev, dtype=torch.int32).view(nreq, per_req)
    table[1, 2] = -1
    counts = torch.randint(1, 9, (nreq,))
    starts = torch.zeros(nreq + 1, dtype=torch.int32)
    starts[1:] = counts.cumsum(0)
    starts = starts.to(dev)
    total = int(starts[-1])
    lengths = torch.randint(64, per_req * page * 4, (nreq,), dtype=torch.int32)
    owner = torch.repeat_interleave(torch.arange(nreq), counts)
    offset = torch.cat([torch.arange(int(c)) for c in counts])
    positions = torch.zeros(rows, dtype=position_dtype)
    positions[:total] = (lengths[owner] - counts[owner] + offset).to(position_dtype)
    lengths, positions = lengths.to(dev), positions.to(dev)
    q = q[:total]

    actual = maybe_batched_decode_scores(q, cache, table, starts, positions, lengths, 4)
    expected = maybe_batched_decode_scores(
        q, reference, table, starts, positions, lengths, 4
    )
    assert actual is not None and expected is not None
    assert torch.equal(actual[1], expected[1])
    columns = torch.arange(actual[0].shape[1], device=dev)[None, :]
    mask = columns < expected[1][:, None]
    assert torch.equal(actual[0][mask], expected[0][mask])


@sm70
def test_folded8_prefill_scores_match_full_height():
    from vllm.models.qwen4_exp.nvidia.ops import qsa

    torch.manual_seed(109)
    rows, columns, page = 4096, 1024, 64
    queries = torch.randn(rows, 4, 128, device="cuda", dtype=torch.float16)
    keys = torch.randn(columns // page, page, 1, 128, device="cuda")
    cache, _ = quantize_rows(keys)
    table = torch.randperm(columns // page, device="cuda", dtype=torch.int32)[None]
    positions = torch.arange(rows, device="cuda")
    visible = qsa._qsa_visible_blocks(
        torch.zeros(rows, device="cuda", dtype=torch.int32),
        positions,
        torch.tensor([rows], device="cuda", dtype=torch.int32),
        4,
    )
    owned = torch.cat((positions[512:1024], positions[3072:3584]))

    def load_tile(start, stop):
        return qsa._qsa_gather_single_request_keys(
            cache, table, stop - start, column_start=start
        )

    expected, _ = qsa._qsa_mqa_cublas_tiles(queries, visible, columns, load_tile)
    actual, actual_visible = qsa._qsa_mqa_cublas_tiles(
        queries[owned], visible[owned], columns, load_tile
    )
    assert torch.equal(actual_visible, visible[owned])
    # Different cuBLAS M shapes may use different reduction orders.
    torch.testing.assert_close(actual, expected[owned], rtol=2e-6, atol=2e-6)
