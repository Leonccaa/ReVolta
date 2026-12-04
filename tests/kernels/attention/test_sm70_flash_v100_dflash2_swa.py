# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Correctness tests for the DFlash2 draft sliding-window attention shape."""

from __future__ import annotations

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("seq_len", [4096, 4111])
@torch.inference_mode()
def test_sm70_dflash2_noncausal_swa_matches_reference(seq_len: int) -> None:
    if torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("FlashAttention-V100 regression is SM70/V100 only")

    flash_attn_v100 = pytest.importorskip("flash_attn_v100")
    torch.manual_seed(0)

    q_len = 8
    num_query_heads = 8
    num_kv_heads = 2
    head_dim = 128
    block_size = 16
    window = 2048
    num_blocks = (seq_len + block_size - 1) // block_size
    query = torch.randn(
        1,
        q_len,
        num_query_heads,
        head_dim,
        device="cuda",
        dtype=torch.float16,
    )
    key_cache = torch.randn(
        num_blocks,
        block_size,
        num_kv_heads,
        head_dim,
        device="cuda",
        dtype=torch.float16,
    )
    value_cache = torch.randn_like(key_cache)
    block_table = torch.arange(num_blocks, device="cuda", dtype=torch.int32).unsqueeze(
        0
    )
    seq_lens = torch.tensor([seq_len], device="cuda", dtype=torch.int32)

    actual = flash_attn_v100.flash_attn_prefill_paged(
        query,
        key_cache,
        value_cache,
        block_table,
        seq_lens,
        causal=False,
        window_size=(window, window),
    )

    key = key_cache.reshape(-1, num_kv_heads, head_dim)[:seq_len]
    value = value_cache.reshape(-1, num_kv_heads, head_dim)[:seq_len]
    key = key.repeat_interleave(num_query_heads // num_kv_heads, dim=1)
    value = value.repeat_interleave(num_query_heads // num_kv_heads, dim=1)
    query_positions = torch.arange(seq_len - q_len, seq_len, device="cuda")
    key_positions = torch.arange(seq_len, device="cuda")
    mask = (key_positions[None, :] >= query_positions[:, None] - window) & (
        key_positions[None, :] <= query_positions[:, None] + window
    )
    scores = torch.einsum("qhd,khd->hqk", query[0].float(), key.float())
    scores *= head_dim**-0.5
    scores.masked_fill_(~mask.unsqueeze(0), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    reference = torch.einsum("hqk,khd->qhd", probs, value.float())

    torch.testing.assert_close(actual[0].float(), reference, atol=2e-2, rtol=2e-2)


def _causal_draft_case(num_reqs: int, context: int, *, seed: int = 0):
    """Per-row small-query metadata for causal draft blocks of eight rows."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    rows_per_req = 8
    num_kv_heads = 1
    head_dim = 128
    block_size = 16
    blocks_per_req = (context + block_size - 1) // block_size
    num_blocks = num_reqs * blocks_per_req + 3
    perm = torch.randperm(num_blocks, generator=gen)[: num_reqs * blocks_per_req]
    req_tables = perm.view(num_reqs, blocks_per_req).to(torch.int32)
    rows = num_reqs * rows_per_req
    query = torch.randn(rows, 4 * num_kv_heads, head_dim, generator=gen).half()
    key_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_dim, generator=gen
    ).half()
    value_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_dim, generator=gen
    ).half()
    row_tables = req_tables.repeat_interleave(rows_per_req, dim=0)
    row_seq_lens = (
        torch.arange(1, rows_per_req + 1, dtype=torch.int32).repeat(num_reqs)
        + context
        - rows_per_req
    )
    return (
        query.cuda(),
        key_cache.cuda(),
        value_cache.cuda(),
        row_tables.contiguous().cuda(),
        row_seq_lens.cuda(),
    )


def _causal_draft_reference(
    query, key_cache, value_cache, row_tables, row_seq_lens, window_left
):
    block_size = key_cache.shape[1]
    q_per_kv = query.shape[1] // key_cache.shape[2]
    out = torch.empty(query.shape, dtype=torch.float32, device=query.device)
    for row in range(query.shape[0]):
        seq_len = int(row_seq_lens[row])
        tokens = torch.arange(seq_len, device=query.device)
        blocks = row_tables[row, tokens // block_size].long()
        offsets = tokens % block_size
        key = key_cache[blocks, offsets].float()
        value = value_cache[blocks, offsets].float()
        key = key.repeat_interleave(q_per_kv, dim=1)
        value = value.repeat_interleave(q_per_kv, dim=1)
        scores = torch.einsum("hd,khd->hk", query[row].float(), key)
        scores *= query.shape[2] ** -0.5
        visible = tokens >= seq_len - 1 - window_left
        scores.masked_fill_(~visible.unsqueeze(0), float("-inf"))
        out[row] = torch.einsum("hk,khd->hd", torch.softmax(scores, dim=-1), value)
    return out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("num_reqs", [1, 2, 4, 8])
@pytest.mark.parametrize("context", [64, 2048, 2049, 8192])
@torch.inference_mode()
def test_sm70_dflash_draft_gqa4_causal_swa_matches_reference(
    num_reqs: int, context: int
) -> None:
    if torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("FlashAttention-V100 regression is SM70/V100 only")
    flash_attn_v100 = pytest.importorskip("flash_attn_v100")
    if not flash_attn_v100.flash_attn_dflash_draft_gqa4_available():
        pytest.skip("Flash-V100 build lacks the DFlash draft GQA4 decoder")

    window_left = 2047
    query, key_cache, value_cache, row_tables, row_seq_lens = _causal_draft_case(
        num_reqs, context
    )
    out = torch.empty_like(query)
    flash_attn_v100.flash_attn_dflash_draft_gqa4_decode(
        query,
        key_cache,
        value_cache,
        row_tables,
        row_seq_lens,
        softmax_scale=query.shape[2] ** -0.5,
        out=out,
        window_size_left=window_left,
    )
    reference = _causal_draft_reference(
        query, key_cache, value_cache, row_tables, row_seq_lens, window_left
    )
    torch.testing.assert_close(out.float(), reference, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("num_reqs", [1, 8])
@torch.inference_mode()
def test_sm70_dflash_draft_gqa4_graph_replay(num_reqs: int) -> None:
    if torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("FlashAttention-V100 regression is SM70/V100 only")
    flash_attn_v100 = pytest.importorskip("flash_attn_v100")
    if not flash_attn_v100.flash_attn_dflash_draft_gqa4_available():
        pytest.skip("Flash-V100 build lacks the DFlash draft GQA4 decoder")

    window_left = 2047
    long_case = _causal_draft_case(num_reqs, 8192, seed=1)
    query, key_cache, value_cache, row_tables, row_seq_lens = long_case
    short_seq_lens = row_seq_lens - (8192 - 2048)
    seq_lens = short_seq_lens.clone()
    out = torch.empty_like(query)

    def run() -> None:
        flash_attn_v100.flash_attn_dflash_draft_gqa4_decode(
            query,
            key_cache,
            value_cache,
            row_tables,
            seq_lens,
            softmax_scale=query.shape[2] ** -0.5,
            out=out,
            window_size_left=window_left,
        )

    run()  # warm up and allocate the persistent workspace before capture
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()

    for lens in (short_seq_lens, row_seq_lens):
        seq_lens.copy_(lens)
        query.copy_(torch.randn_like(query))
        graph.replay()
        torch.accelerator.synchronize()
        reference = _causal_draft_reference(
            query, key_cache, value_cache, row_tables, seq_lens, window_left
        )
        torch.testing.assert_close(out.float(), reference, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "rows,case,max_query_len,expected",
    [
        (8, "ok", 8, True),
        (64, "ok", 8, True),
        (17, "ok", 8, False),
        (72, "ok", 8, False),
        (16, "ok", 16, False),
        (8, "no_window", 8, False),
        (8, "noncausal", 8, False),
        (8, "q_per_kv6", 8, False),
        (8, "d256", 8, False),
        (8, "fp8", 8, False),
    ],
)
def test_dflash_draft_gqa4_admission(
    monkeypatch, rows: int, case: str, max_query_len: int, expected: bool
) -> None:
    from types import SimpleNamespace

    from vllm.v1.attention.backends import flash_attn_v100 as backend

    monkeypatch.setattr(
        backend, "_get_flash_dflash_draft_gqa4_op", lambda: (lambda *a, **k: None)
    )
    head_dim = 256 if case == "d256" else 128
    q_heads = 6 if case == "q_per_kv6" else 4
    query = torch.empty(rows, q_heads, head_dim, dtype=torch.float16)
    kv_dtype = torch.uint8 if case == "fp8" else torch.float16
    key_cache = torch.empty(4, 16, 1, head_dim, dtype=kv_dtype)
    window = {"no_window": (-1, -1), "noncausal": (2047, 2047)}.get(case, (2047, 0))
    draft_op = backend._dflash_draft_gqa4_allowed(
        SimpleNamespace(is_dflash_draft_attn=True),
        query,
        key_cache,
        key_cache,
        SimpleNamespace(max_query_len=max_query_len),
        window_size=window,
    )
    assert (draft_op is not None) is expected
