# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Causal prefill at head size 128 on the 1CatRT kernel, from interleaved KV pages."""

from itertools import accumulate, pairwise
from types import SimpleNamespace

import pytest
import torch

from vllm._sm70_ops import onecat_sm70
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.kv_cache_view import KVCacheView, bind_planar_kv_cache
from vllm.v1.attention.kv_codecs import INT8
from vllm.v1.attention.ops import int8_dense
from vllm.v1.attention.ops.native_d128 import prefill_d128

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or onecat_sm70(0) is None,
    reason="needs a V100 and the optional _onecat_sm70 module",
)
BLOCK, HEADS = 16, 8


def _batch(requests):
    """Shuffled pages and metadata for (cached tokens, new tokens) requests."""
    totals = [cached + new for cached, new in requests]
    counts = [-(-total // BLOCK) for total in totals]
    pages = torch.randperm(sum(counts) + 1, device="cuda").int()
    table = torch.zeros(len(requests), max(counts), dtype=torch.int32, device="cuda")
    for row, (first, last) in enumerate(pairwise(accumulate(counts, initial=0))):
        table[row, : last - first] = pages[first:last]
    starts = torch.tensor(
        list(accumulate((new for _, new in requests), initial=0)), dtype=torch.int32
    )
    lens = torch.tensor(totals, dtype=torch.int32)
    return len(pages), SimpleNamespace(
        block_table=table,
        query_start_loc=starts.cuda(),
        query_start_loc_cpu=starts,
        seq_lens=lens.cuda(),
        seq_lens_cpu=lens,
        num_actual_tokens=int(starts[-1]),
        max_query_len=max(new for _, new in requests),
        max_seq_len=max(totals),
        causal=True,
    )


def _reference(query, key, value, metadata, scale, window):
    out = []
    for i, (first, last) in enumerate(pairwise(metadata.query_start_loc_cpu.tolist())):
        total = int(metadata.seq_lens_cpu[i])
        rows = torch.arange(total, device="cuda")
        slots = metadata.block_table[i, rows // BLOCK].long(), rows % BLOCK
        k, v = (
            x[slots].float().repeat_interleave(HEADS // x.size(2), 1)
            for x in (key, value)
        )
        score = torch.einsum("qhd,khd->hqk", query[first:last].float(), k) * scale
        age = rows[total - (last - first) :, None] - rows
        hidden = age < 0 if window < 0 else (age < 0) | (age > window)
        out.append(
            torch.einsum(
                "hqk,khd->qhd", score.masked_fill(hidden, -torch.inf).softmax(-1), v
            )
        )
    return torch.cat(out)


@pytest.mark.parametrize("window", [-1, 2047])
@pytest.mark.parametrize("kv_heads", [1, 2])
@pytest.mark.parametrize("request_", [(0, 9), (0, 2048), (6001, 55), (9000, 2048)])
def test_fp16_matches_reference(request_, kv_heads, window):
    torch.manual_seed(0)
    pages, metadata = _batch([request_])
    cache = torch.randn(pages, 2, BLOCK, kv_heads, 128, device="cuda").half()
    qkv = torch.randn(request_[1], HEADS + 2 * kv_heads, 128, device="cuda").half()
    query = qkv[:, :HEADS]
    key, value = cache.unbind(1)
    scale = 128**-0.5
    actual = prefill_d128(
        query, key, value, metadata, 0, window=(window, 0), scale=scale
    )
    expected = _reference(query, key, value, metadata, scale, window)
    assert (actual.float() - expected).abs().max() < 4e-3


def test_hnd_pages_are_left_to_the_other_kernel():
    pages, metadata = _batch([(57, 55)])
    cache = torch.zeros(pages, 2, 2, BLOCK, 128, device="cuda").half()
    key, value = cache.transpose(2, 3).unbind(1)
    query = torch.zeros(55, HEADS, 128, device="cuda").half()
    assert (
        prefill_d128(query, key, value, metadata, 0, window=(-1, -1), scale=1) is None
    )


@pytest.mark.parametrize("window", [-1, 2047])
def test_int8_batch_mixes_native_and_short_requests(window, monkeypatch):
    torch.manual_seed(0)
    pages, metadata = _batch([(700, 1), (5000, 2048), (3000, 4), (90, 1), (0, 300)])
    page_bytes = BLOCK * 2 * (128 + 4)
    raw = torch.zeros(pages * page_bytes, dtype=torch.int8, device="cuda")
    cache = bind_planar_kv_cache(
        raw,
        num_blocks=pages,
        scheduler_block_size=BLOCK,
        kernel_block_size=BLOCK,
        num_heads=1,
        head_size=128,
        page_size_bytes=page_bytes,
    )
    view = KVCacheView.bind(cache, INT8, 128)
    for data, scales in ((view.key, view.key_scale), (view.value, view.value_scale)):
        data.random_(-127, 128)
        scales.uniform_(0.01, 0.03)
    query = torch.randn(metadata.num_actual_tokens, HEADS, 128, device="cuda").half()
    impl = SimpleNamespace(
        attn_type=AttentionType.DECODER,
        alibi_slopes=None,
        logits_soft_cap=None,
        sinks=None,
        head_size=128,
        scale=128**-0.5,
        _flash_v100_window_size=lambda causal: (window, -1 if window < 0 else 0),
    )
    rows = []
    reference_kernel = int8_dense.triton_attention

    def triton_attention(query, *args, **kwargs):
        rows.append(len(query))
        return reference_kernel(query, *args, **kwargs)

    monkeypatch.setattr(int8_dense, "triton_attention", triton_attention)
    actual = int8_dense.forward_int8_dense(impl, query, cache, metadata, None)
    expected = _reference(
        query,
        view.key * view.key_scale[..., None],
        view.value * view.value_scale[..., None],
        metadata,
        impl.scale,
        window,
    )
    assert rows == [1, 5]
    assert (actual.float() - expected).abs().max() < 4e-3
