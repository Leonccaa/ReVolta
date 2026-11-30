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
    INT8_ROW_BYTES,
    _int8_cache_aligned,
    maybe_batched_decode_scores,
    shared_key_reason,
)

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


def test_int8_row_alignment_admission():
    cache, _ = quantize_rows(torch.randn(3, 16, 1, 128), page_bytes=16 * 132 + 4)
    assert _int8_cache_aligned(cache)
    shifted = cache.as_strided(cache.shape, cache.stride(), 2)
    assert not _int8_cache_aligned(shifted)


@sm70
@pytest.mark.parametrize("rows", [2, 8, 40])
@pytest.mark.parametrize("strided_q", [False, True])
@pytest.mark.parametrize("position_dtype", [torch.int32, torch.int64])
def test_run_batch_and_topk_int8_match_dequantized_fp16(
    rows, strided_q, position_dtype
):
    torch.manual_seed(1301 + rows)
    dev, width, page = "cuda", 4096, 204
    pages = (width + page - 1) // page
    q = torch.randn(rows, 4, 256 if strided_q else 128, device=dev).half()
    if strided_q:
        q = q[..., ::2]  # Strided query keeps the INT8 key tile path.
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

    actual, actual_visible = score(cache)
    expected, expected_visible = score(reference)
    assert torch.equal(actual_visible, expected_visible)
    for row in range(rows):
        n = int(expected_visible[row])
        assert torch.equal(actual[row, :n], expected[row, :n])
    for got, want in zip(topk(cache), topk(reference)):
        assert torch.equal(got, want)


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
