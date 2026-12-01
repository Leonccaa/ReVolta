# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from tests.kernels.test_hy4_flash_host_kv_cuda import FORMATS, host_store
from vllm.models.hy_v4_flash.sm70.attention import HYV4FlashAttention
from vllm.models.hy_v4_flash.sm70.cache import QuerySpan
from vllm.models.hy_v4_flash.sm70.kernels import cache_ds_mla, paged_attention
from vllm.models.qwen4_exp.nvidia.host_kv.history import for_each_slot_pass
from vllm.platforms import current_platform

SCALE = 1 / 16
VOLTA = pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform.is_device_capability(70),
    reason="Requires SM70 CUDA",
)


def make_cache(cache_dtype, pages, page):
    full = torch.randn(pages, page, 576, device="cuda", dtype=torch.float16)
    if cache_dtype == "auto":
        return full
    dtype = torch.uint8 if cache_dtype == "fp8_ds_mla" else torch.int8
    # A nontrivial physical row stride exercises both the writer and reader.
    packed = torch.empty((pages, page, 672), device="cuda", dtype=dtype)[..., :656]
    flat = full.flatten(0, 1)
    cache_ds_mla(
        flat[:, :512], flat[:, 512:], packed, torch.arange(len(flat), device="cuda")
    )
    return packed


def test_block_union():
    from vllm.models.hy_v4_flash.sm70.dsa_prefill import _block_union

    slots = torch.tensor([[9, 4, 7, 8], [2, 9, 2, 1], [4, 8, 1, 9], [9, 2, 3, 8]])
    counts = torch.tensor([3, 3, 0, 1], dtype=torch.int32)
    blocks = torch.tensor([[0, 2], [2, 3], [3, 4]], dtype=torch.int32)
    union, masks, sizes = _block_union(slots, counts, blocks, 2)
    assert sizes.tolist() == [4, 0, 1]
    assert union[0, :4].tolist() == [2, 4, 7, 9]
    assert masks[0, :4].tolist() == [2, 1, 1, 3]
    assert union[2, 0].item() == 9 and masks[2, 0].item() == 1


def _selections(width):
    page = 32
    lengths = [
        width,
        1,
        0,
        width,
        width - 19,
        width // 2,
        0,
        width // 2,
        width,
        width - 1,
        width,
        0,
        width - 53,
    ]
    slots = torch.full((len(lengths), width), -1, dtype=torch.int64)
    for start, end, p0 in ((0, 7, 1), (7, 13, 101)):
        # The two requests occupy different sets of non-contiguous pages.
        pages = 2 * torch.arange(50) + p0
        # 50 x 32 rows is too small for the full DCP1 selection.
        pages = torch.cat((pages, pages + 200))
        pool = (pages[:, None] * page + torch.arange(page)).flatten()
        pool = pool[torch.randperm(len(pool))]
        for i in range(start, end):
            n = lengths[i]
            common = min(n, width // 2)
            tail = width // 2 + torch.randperm(len(pool) - width // 2)[: n - common]
            picked = torch.cat((pool[:common], pool[tail]))
            # A singleton in the last occupied tile tests leading empty tiles.
            if n == 1:
                picked = torch.tensor([pool.max()])
            slots[i, :n] = picked[torch.randperm(n)]
    return slots.cuda(), torch.tensor(lengths, device="cuda", dtype=torch.int32)


def _compare(got, want, lse, ref_lse):
    # The existing Hy4 output gate (test_hy4_flash_paged.py).
    torch.testing.assert_close(got.float(), want.float(), atol=6e-3, rtol=5e-3)
    err = (got.float() - want.float()).abs().max().item()
    print(f"max output abs error {err:.6g}", end="")
    if lse is not None:
        torch.testing.assert_close(lse, ref_lse, atol=2e-3, rtol=0)
        live = ref_lse.isfinite()
        assert torch.count_nonzero(got[~live]) == 0
        lse_err = (lse[live] - ref_lse[live]).abs().max().item()
        print(f", max natural-log LSE abs error {lse_err:.6g}", end="")
    print()


@VOLTA
@pytest.mark.parametrize("cache_dtype", FORMATS)
@pytest.mark.parametrize("heads,width,partial", [(16, 2048, False), (32, 512, True)])
@torch.inference_mode()
def test_dsa_prefill_paged_and_hot_passes(
    cache_dtype, heads, width, partial, monkeypatch
):
    from vllm.models.hy_v4_flash.sm70 import attention

    torch.manual_seed(209)
    cache = make_cache(cache_dtype, 400, 32)
    slots, counts = _selections(width)
    q = torch.randn((len(counts), heads, 576), device="cuda", dtype=torch.float16)
    sinks = None if partial else torch.randn(heads, device="cuda")
    ref_lse = q.new_empty(q.shape[:2], dtype=torch.float32) if partial else None
    lse = torch.empty_like(ref_lse) if ref_lse is not None else None
    want = paged_attention(q, cache, slots, counts, sinks, SCALE, 512, lse=ref_lse)

    def unexpected_fallback(*args, **kwargs):
        pytest.fail("Volta sparse prefill did not run")

    monkeypatch.setattr(attention, "paged_attention", unexpected_fallback)
    layer = SimpleNamespace(indexer=True, kv_lora_rank=512, scaling=SCALE)
    spans = (QuerySpan(0, 7, 2048, 2055), QuerySpan(7, 13, 2048, 2054))

    def attend(start, end, cache, ids):
        return HYV4FlashAttention._prefill_aggregate(
            layer,
            q[start:end],
            cache,
            ids,
            counts[start:end],
            sinks,
            None if lse is None else lse[start:end],
            spans,
            start,
        )

    got = attend(0, len(q), cache, slots)
    assert got.dtype == (torch.float32 if partial else torch.float16)
    print(f"{cache_dtype}, {heads} heads, GPU: ", end="")
    _compare(got, want, lse, ref_lse)

    rig = SimpleNamespace(gpu_cache=cache, initial=[cache], width=width, prefix="main")
    g = 1 if partial else 4
    # Cross a request boundary in the middle pass and cut query blocks at both ends.
    with host_store(rig, g, 5 * width // g + 32, read_rows=5) as (store, host):
        store.step_passes = [(0, 5), (5, 9), (9, 13)]
        hot = host.hot_rows.view(cache.dtype)
        got = torch.empty_like(want)
        if lse is not None:
            lse.fill_(torch.nan)

        def consume(start, end, ids):
            got[start:end] = attend(start, end, hot, ids)

        for_each_slot_pass(host, slots, consume, single_pass=False)
        print(f"{cache_dtype}, {heads} heads, hot passes: ", end="")
        _compare(got, want, lse, ref_lse)


@VOLTA
@torch.inference_mode()
def test_dsa_prefill_rejects_wrong_row_mask():
    from vllm.models.hy_v4_flash.sm70.dsa_prefill import _block_union, _launch_prefill

    # Zero logits isolate row membership; distinct values expose slot swaps.
    q = torch.zeros((2, 32, 576), device="cuda", dtype=torch.float16)
    cache = torch.ones((1, 32, 576), device="cuda", dtype=q.dtype)
    cache[0, 1, :512] = 2
    slots = torch.tensor([[0, 1], [1, -1]], device="cuda")
    counts = torch.tensor([2, 1], device="cuda", dtype=torch.int32)
    blocks = torch.tensor([[0, 2]], device="cuda", dtype=torch.int32)
    union, masks, sizes = _block_union(slots, counts, blocks, 2)
    ref_lse = q.new_empty(q.shape[:2], dtype=torch.float32)
    want = paged_attention(q, cache, slots, counts, None, SCALE, 512, lse=ref_lse)
    lse = torch.empty_like(ref_lse)

    def run():
        return _launch_prefill(q, cache, blocks, union, masks, sizes, None, SCALE, lse)

    good = run()
    _compare(good, want, lse, ref_lse)
    good_lse = lse.clone()
    masks[0, 1] ^= 2  # Remove only the second row's sole selected token.
    bad = run()
    with pytest.raises(AssertionError):
        _compare(bad, want, lse, ref_lse)
    torch.testing.assert_close(bad[0], good[0], atol=0, rtol=0)
    torch.testing.assert_close(lse[0], good_lse[0], atol=0, rtol=0)
    assert torch.count_nonzero(bad[1]) == 0
    assert torch.isneginf(lse[1]).all()
