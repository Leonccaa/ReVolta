# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM70 paged H12 QSA reader against the Python reference, up to 64 rows.

Covers FP16 and INT8 main K/V, read either through a GPU-style block table or
a host hot-pool table with unmapped pages. SM70-only; skips elsewhere.
"""

import importlib
import math

import pytest
import torch

from .test_qsa_paged_fp16_h12_cpu import h12_late_scale

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
    reason="SM70 paged H12 QSA reader",
)

D, HEADS, PAGE, BLOCKS = 256, 12, 832, 6


def _ops():
    importlib.import_module("vllm._sm70_qsa_indexer_C")
    return torch.ops.vllm_sm70_qsa_indexer


def _case(rows, width, dtype, pool, seed=0):
    gen = torch.Generator().manual_seed(seed)
    requests = 4
    # Second layer interleaved between pages, as in the shared KV carrier.
    if dtype == "int8":
        kv = torch.randint(-127, 128, (BLOCKS, 2, 2, PAGE, D), generator=gen)
        kv = kv.to(torch.int8)
        scales = torch.rand(BLOCKS, 2, 2, PAGE, generator=gen) * 0.02 + 0.005
    else:
        kv = torch.randn(BLOCKS, 2, 2, PAGE, D, generator=gen).half()
        scales = torch.ones(BLOCKS, 2, 2, PAGE)
    if pool == "gpu":
        table = torch.stack([torch.randperm(BLOCKS, generator=gen) for _ in range(4)])
    else:
        # Hot-pool table: compact hot pages with unmapped holes.
        table = torch.randint(0, BLOCKS, (requests, 3), generator=gen)
        table[:, 1] = -1
    table = table.int()
    span = table.shape[1] * PAGE
    ids = torch.randint(0, span, (rows, width), generator=gen)
    ids[torch.rand(rows, width, generator=gen) < 0.1] = -1
    ids = ids.int()
    req = (torch.arange(rows) % requests).int()
    q = (torch.randn(rows, HEADS, D, generator=gen) * 0.5).half()
    return q, kv, scales, ids, table, req


def _reference(q, kv, scales, ids, table, req):
    k, v = kv[:, 1, 0].float(), kv[:, 1, 1].float()
    sk, sv = scales[:, 1, 0], scales[:, 1, 1]
    pos = ids.long()
    page = table[req.long()[:, None], (pos.clamp_min(0) // PAGE)].long()
    valid = (pos >= 0) & (page >= 0)
    page, offset = page.clamp_min(0), pos.clamp_min(0) % PAGE
    return h12_late_scale(
        q.float(),
        k[page, offset],
        v[page, offset],
        sk[page, offset],
        sv[page, offset],
        valid,
    )


def _run(case, dtype):
    q, kv, scales, ids, table, req = case
    rows, width = ids.shape
    splits = -(-width // 64)
    dev = torch.device("cuda")
    kv, scales = kv.to(dev), scales.to(dev)
    k, v = kv[:, 1, 0], kv[:, 1, 1]
    out = torch.empty(rows, HEADS, D, device=dev)
    lse = torch.empty(rows, HEADS, device=dev)
    partial = torch.empty(rows, HEADS, splits, D, device=dev)
    state = torch.empty(rows, HEADS, splits, 2, device=dev)
    args = (q.to(dev), k, v)
    tail = (ids.to(dev), table.to(dev), req.to(dev), out, lse, partial, state)
    if dtype == "int8":
        _ops().paged_int8_h12(*args, scales[:, 1, 0], scales[:, 1, 1], *tail)
    else:
        _ops().paged_fp16_h12(*args, *tail)
    torch.accelerator.synchronize()
    return out.cpu(), lse.cpu()


@pytest.mark.parametrize("pool", ["gpu", "host"])
@pytest.mark.parametrize("dtype", ["float16", "int8"])
@pytest.mark.parametrize("rows", [1, 48, 49, 56, 64])
def test_h12_reader_matches_reference(rows, dtype, pool):
    case = _case(rows, 1026, dtype, pool, seed=rows)
    out, lse = _run(case, dtype)
    ref_out, ref_lse = _reference(*case)
    # FP16 rounds the PV probabilities; INT8 keeps them in FP32.
    tol = 2e-3 if dtype == "float16" else 1e-4
    torch.testing.assert_close(out, ref_out, atol=tol, rtol=1e-2)
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-4)


@pytest.mark.parametrize("dtype", ["float16", "int8"])
def test_h12_64_rows_match_split_launches(dtype):
    # Rows are independent blocks: 64 rows equal a 48-row and a 16-row launch.
    q, kv, scales, ids, table, req = case = _case(64, 1026, dtype, "gpu")
    out, lse = _run(case, dtype)
    head = _run((q[:48], kv, scales, ids[:48], table, req[:48]), dtype)
    tail = _run((q[48:], kv, scales, ids[48:], table, req[48:]), dtype)
    assert torch.equal(out, torch.cat((head[0], tail[0])))
    assert torch.equal(lse, torch.cat((head[1], tail[1])))


def test_h12_rejects_65_rows():
    with pytest.raises(RuntimeError):
        _run(_case(65, 1026, "float16", "gpu"), "float16")


@pytest.mark.parametrize("dtype", ["float16", "int8"])
@pytest.mark.parametrize("rows", [1, 4, 16])
def test_h4_hot_pool_matches_triton(dtype, rows):
    from vllm.models.qwen4_exp.nvidia.ops.qsa import (
        qsa_gpu_history,
        qsa_gpu_history_workspace,
        qsa_sparse_paged_attention,
    )
    from vllm.v1.attention.kv_cache_view import KVCacheView, bind_planar_kv_cache
    from vllm.v1.attention.kv_codecs import INT8
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    importlib.import_module("vllm._sm70_qsa_device_C")
    dev = torch.device("cuda")
    rng = torch.Generator(device=dev).manual_seed(705)
    pages, page_tokens, width = 576, 4, 2051
    capacity = pages * page_tokens
    scale_kwargs = {}
    if dtype == "int8":
        page_bytes = page_tokens * 2 * (D + 4)
        raw = torch.empty(pages * page_bytes, dtype=torch.int8, device=dev)
        carrier = bind_planar_kv_cache(
            raw,
            num_blocks=pages,
            scheduler_block_size=page_tokens,
            kernel_block_size=page_tokens,
            num_heads=1,
            head_size=D,
            page_size_bytes=page_bytes,
            dtype=torch.int8,
        )
        view = KVCacheView.bind(carrier, INT8, D)
        k, v = view.key, view.value
        k.random_(-127, 128, generator=rng)
        v.random_(-127, 128, generator=rng)
        view.key_scale.uniform_(0.005, 0.02, generator=rng)
        view.value_scale.uniform_(0.005, 0.02, generator=rng)
        scale_kwargs = view.scale_kwargs
    else:
        hot = torch.randn(
            (pages, 2, page_tokens, 1, D),
            generator=rng,
            device=dev,
            dtype=torch.float16,
        )
        k, v = hot.unbind(1)

    q = torch.randn((rows, 4, D), generator=rng, device=dev, dtype=torch.float16)
    table = torch.arange(pages, device=dev, dtype=torch.int32).repeat(rows, 1)
    req = torch.arange(rows, device=dev, dtype=torch.int32)
    indices = torch.stack(
        [
            torch.randperm(capacity, device=dev, generator=rng)[:width]
            for _ in range(rows)
        ]
    ).int()
    indices[1::2, 1537:] = -1
    pos = torch.full((rows,), capacity - 1, device=dev, dtype=torch.int64)
    lengths = torch.full((rows,), capacity, device=dev, dtype=torch.int32)
    out = torch.empty_like(q)
    ref_out = torch.empty_like(q)
    ref_lse = torch.empty((rows, 4), dtype=torch.float32, device=dev)

    init_workspace_manager(dev)
    try:
        _, state = qsa_gpu_history_workspace(rows, width)
        qsa_gpu_history(
            q, k, v, indices, table, req, pos, lengths, out, None, **scale_kwargs
        )
        # H4 exposes its split maxima (base 2) and sums through the workspace.
        maxima, sums = state.view(rows, 4, -1, 2).unbind(-1)
        split_lse = (maxima + sums.log2()).masked_fill(sums == 0, -torch.inf)
        log2 = math.log(2)
        lse = torch.logsumexp(split_lse * log2, dim=-1) / log2
        qsa_sparse_paged_attention(
            q, k, v, indices, table, req, ref_out,
            kv_cache_dtype=dtype, lse=ref_lse, **scale_kwargs,
        )  # fmt: skip
        torch.testing.assert_close(out, ref_out, rtol=1e-2, atol=2e-3)
        torch.testing.assert_close(lse, ref_lse, rtol=1e-4, atol=1e-3)
    finally:
        reset_workspace_manager()
