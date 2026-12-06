# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM70 paged QSA readers against the Python and Triton references.

Covers FP16 and INT8 main K/V, read either through a GPU-style block table or
a host hot-pool table with unmapped pages. SM70-only; skips elsewhere.
"""

import importlib
import math

import pytest
import torch

from vllm.models.qwen4_exp.nvidia.ops import qsa_int8
from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention

from .test_qsa_paged_fp16_h12_cpu import h12_late_scale

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
    reason="SM70 paged QSA reader",
)

D, PAGE, BLOCKS = 256, 832, 6


def _ops():
    importlib.import_module("vllm._sm70_qsa_indexer_C")
    return torch.ops.vllm_sm70_qsa_indexer


def _case(rows, width, dtype, pool, seed=0, heads=12, page=PAGE):
    gen = torch.Generator().manual_seed(seed)
    requests = 4
    # Second layer interleaved between pages, as in the shared KV carrier.
    if dtype == "int8":
        kv = torch.randint(-127, 128, (BLOCKS, 2, 2, page, D), generator=gen)
        kv = kv.to(torch.int8)
        scales = torch.rand(BLOCKS, 2, 2, page, generator=gen) * 0.02 + 0.005
    else:
        kv = torch.randn(BLOCKS, 2, 2, page, D, generator=gen).half()
        scales = torch.ones(BLOCKS, 2, 2, page)
    if pool == "gpu":
        table = torch.stack([torch.randperm(BLOCKS, generator=gen) for _ in range(4)])
    else:
        # Hot-pool table: compact hot pages with unmapped holes.
        table = torch.randint(0, BLOCKS, (requests, 3), generator=gen)
        table[:, 1] = -1
    table = table.int()
    span = table.shape[1] * page
    ids = torch.randint(0, span, (rows, width), generator=gen)
    ids[torch.rand(rows, width, generator=gen) < 0.1] = -1
    ids = ids.int()
    req = (torch.arange(rows) % requests).int()
    q = (torch.randn(rows, heads, D, generator=gen) * 0.5).half()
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
    heads = q.shape[1]
    rows, width = ids.shape
    splits = -(-width // 64)
    dev = torch.device("cuda")
    kv, scales = kv.to(dev), scales.to(dev)
    k, v = kv[:, 1, 0], kv[:, 1, 1]
    out = torch.empty(rows, heads, D, device=dev)
    lse = torch.empty(rows, heads, device=dev)
    partial = torch.empty(rows, heads, splits, D, device=dev)
    state = torch.empty(rows, heads, splits, 2, device=dev)
    args = (q.to(dev), k, v)
    tail = (ids.to(dev), table.to(dev), req.to(dev), out, lse, partial, state)
    if dtype == "int8":
        getattr(_ops(), f"paged_int8_h{heads}")(
            *args, scales[:, 1, 0], scales[:, 1, 1], *tail
        )
    else:
        getattr(_ops(), f"paged_fp16_h{heads}")(*args, *tail)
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
@pytest.mark.parametrize("rows", [1, 4, 8, 64, 96])
@pytest.mark.parametrize("width", [1024, 2048, 2051, 4096])
@pytest.mark.parametrize("gated", [False, True])
def test_h6_paged_matches_triton(dtype, rows, width, gated):
    from vllm.models.qwen4_exp.nvidia.ops.qsa_device_history import (
        load_qsa_paged_h6,
        try_qsa_paged_h6,
    )
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    case = _case(rows, width, dtype, "host", seed=rows, heads=6)
    q, kv, scales, indices, table, requests = (t.cuda() for t in case)
    k, v = kv[:, 1, 0, :, None], kv[:, 1, 1, :, None]
    scale_kwargs = {}
    if dtype == "int8":
        scale_kwargs = {
            "k_scale_cache": scales[:, 1, 0, :, None],
            "v_scale_cache": scales[:, 1, 1, :, None],
        }
    gate = q.flatten(1).mul(2) if gated else None
    out = torch.empty_like(q)
    # Hot IDs already encode causal visibility. Omitting logical positions
    # selects the Triton reference for both dtypes, including width 2051.
    ref = qsa_sparse_paged_attention(
        q,
        k,
        v,
        indices,
        table,
        requests,
        output_gate=gate,
        kv_cache_dtype=dtype,
        **scale_kwargs,
    )
    load_qsa_paged_h6(dtype)
    init_workspace_manager(q.device)
    try:
        assert try_qsa_paged_h6(
            q,
            k,
            v,
            indices,
            table,
            requests,
            None,
            None,
            out,
            gate,
            **scale_kwargs,
        )
        torch.testing.assert_close(
            out, ref, atol=2e-3 if dtype == "float16" else 1e-4, rtol=1e-2
        )
    finally:
        reset_workspace_manager()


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


@pytest.mark.parametrize(
    "reader,dtype,width,page",
    [("paged", "float16", 1026, PAGE), ("paged", "int8", 1026, PAGE)]
    # DCP1 (e.g. Qwen4 TP2) gives each rank the full 2051-wide selection;
    # hot pages follow the kernel block, a divisor of the attention block.
    + [
        ("paged", dtype, 2051, page)
        for dtype in ("float16", "int8")
        for page in (536, 832, 1072, 2144)
    ]
    + [("rows", "int8", 1026, PAGE), ("rows", "int8", 2051, 2144)],
)
def test_h8_reader_matches_triton(reader, dtype, width, page):
    # Exercise a partial last tile and a row with no valid hot IDs.
    # 257 rows: the rows reader must also write a partial last CTA.
    rows = 257 if reader == "rows" else 64
    case = tuple(
        tensor.cuda()
        for tensor in _case(rows, width, dtype, "host", heads=8, page=page)
    )
    q, kv, scales, ids, table, req = case
    ids[0].fill_(-1)
    k, v = kv[:, 1, 0, :, None], kv[:, 1, 1, :, None]
    sk, sv = scales[:, 1, 0, :, None], scales[:, 1, 1, :, None]
    ref_out = torch.empty_like(q, dtype=torch.float32)
    ref_lse = ref_out.new_empty(q.shape[:2])
    if dtype == "int8":
        qsa_int8.triton_attention(q, k, v, ids, table, req, ref_out, sk, sv, ref_lse)
    else:
        qsa_sparse_paged_attention(q, k, v, ids, table, req, ref_out, lse=ref_lse)
    if reader == "rows":
        out, lse = torch.empty_like(ref_out), torch.empty_like(ref_lse)
        qsa_int8.native_rows(q, k, v, sk, sv, ids, table, req, out, lse)
        out, lse = out.cpu(), lse.cpu()
    else:
        out, lse = _run(case, dtype)
    tol = 2e-3 if dtype == "float16" else 1e-4
    torch.testing.assert_close(out, ref_out.cpu(), atol=tol, rtol=1e-2)
    torch.testing.assert_close(lse, ref_lse.cpu(), atol=1e-3, rtol=1e-4)
