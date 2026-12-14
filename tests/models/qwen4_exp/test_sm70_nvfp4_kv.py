# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 NVFP4 row layout, page unions and SM70 QSA results."""

import importlib

import pytest
import torch

from vllm.v1.attention.kv_cache_view import KVCacheView, bind_nvfp4_kv_cache
from vllm.v1.attention.kv_codecs import NVFP4_ROW

SM70 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
    reason="requires an SM70 CUDA device",
)
E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])


def _encode(x):
    x = x.float()
    amax = x.unflatten(-1, (-1, 16)).abs().amax(-1)
    scales = (amax / 6).clamp(2**-9, 448).to(torch.float8_e4m3fn)
    # Independent nearest-level search. Prefer an even code on ties.
    distances = (
        x.abs().unsqueeze(-1)
        - scales.float().repeat_interleave(16, -1).unsqueeze(-1) * E2M1
    ).abs()
    best = distances == distances.amin(-1, keepdim=True)
    indices = torch.arange(8)
    code = torch.where(best, indices + (indices % 2) * 8, 99).argmin(-1)
    code |= torch.signbit(x).long() << 3
    packed = (code[..., ::2] | (code[..., 1::2] << 4)).byte()
    return torch.cat((packed, scales.view(torch.uint8)), -1)


def _decode(rows):
    data = rows[..., :128]
    scales = rows[..., 128:].view(torch.float8_e4m3fn).float()
    codes = torch.stack((data & 15, data >> 4), -1).flatten(-2).long()
    values = E2M1[codes & 7] * torch.where((codes & 8) != 0, -1, 1)
    return values * scales.repeat_interleave(16, -1)


def test_qat_row_rne_and_offset():
    x = torch.tensor(
        [
            6.0,
            0.25,
            0.75,
            1.25,
            1.75,
            2.5,
            3.5,
            5.0,
            -0.0,
            -0.25,
            -0.75,
            -1.25,
            -1.75,
            -2.5,
            -3.5,
            -5.0,
        ]
    ).repeat(16)
    assert _encode(x)[:8].tolist() == [7, 34, 68, 102, 136, 170, 204, 238]
    assert _encode(torch.zeros(256))[128:].tolist() == [1] * 16
    raw = torch.full((16 + 2 * 2 * 12 * 144,), 0x55, dtype=torch.uint8)
    cache = bind_nvfp4_kv_cache(
        raw[16:],
        num_blocks=1,
        scheduler_block_size=12,
        kernel_block_size=4,
        num_heads=1,
        head_size=256,
        page_size_bytes=2 * 12 * 144,
        member_index=1,
        member_count=2,
    )
    view = KVCacheView.bind(cache, NVFP4_ROW, 256)
    view.value[2, 3, 0].copy_(_encode(x)[:128])
    view.value_scale[2, 3, 0].copy_(_encode(x)[128:])
    assert torch.equal(raw[-144:], _encode(x))
    assert (raw[:-144] == 0x55).all()
    with pytest.raises(ValueError, match="packed QSA reader"):
        NVFP4_ROW.dequantize(view.value, 1.0, torch.float16)


@SM70
@pytest.mark.parametrize("block_size", [4, 12])
def test_nvfp4_write_and_read(block_size):
    importlib.import_module("vllm._sm70_qsa_indexer_C")
    importlib.import_module("vllm._sm70_flashnext_prefill_C")
    gen = torch.Generator().manual_seed(736)
    cache = torch.full(
        (2, 2, block_size, 1, 144), 0x55, dtype=torch.uint8, device="cuda"
    )
    view = KVCacheView.bind(cache, NVFP4_ROW, 256)
    planes = (view.key, view.value, view.key_scale, view.value_scale)
    n = 2 * block_size
    rows = torch.randint(-64, 64, (n + 1, 2, 1, 256), generator=gen).half() / 32
    rows[0, 0] = torch.tensor([6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]).repeat(32)
    rows[1, 0].zero_()
    rows[2, 1].fill_(0.0002)
    rows[3, 1].fill_(500)
    slots = torch.arange(n + 1, device="cuda")
    slots[-1] = -1
    k, v = rows.cuda().unbind(1)
    torch.ops.vllm_sm70_qsa_indexer.quantize_cache_planar_nvfp4_sm70(
        k, v, *planes, slots
    )
    encoded = _encode(rows[:-1])
    assert torch.equal(cache.cpu().transpose(1, 2).flatten(0, 1), encoded)
    # The planner encodes a padded stride, not a dense page index.
    stride = 1 << (block_size // 4 - 1).bit_length()
    pages = torch.tensor([[0, stride]], dtype=torch.int32, device="cuda")
    ref_k, ref_v = _decode(encoded).unbind(1)
    for heads in (4, 8):
        nr = 64 // heads
        masks = torch.tensor(
            [[sum(m << (4 * i) for i in range(nr)) for m in (5, 7)]],
            dtype=torch.int64 if nr == 16 else torch.uint32,
            device="cuda",
        )
        q = torch.randn(nr, heads, 256, generator=gen).half()
        selected = [0, 2, block_size, block_size + 1, block_size + 2]
        weights = torch.softmax(q.float() @ ref_k[selected, 0].T / 16, dim=-1)
        expected = weights @ ref_v[selected, 0]
        out = torch.empty_like(q, device="cuda")
        torch.ops.vllm_sm70_fn_prefill.qsa_sparse_page4_fwd_d256_nvfp4_sm70(
            out,
            q.cuda(),
            *planes,
            pages,
            masks,
            torch.tensor([8], dtype=torch.int32, device="cuda"),
            1 / 16,
        )
        torch.testing.assert_close(out.cpu().float(), expected, atol=0.03, rtol=0.03)


@pytest.mark.parametrize(
    "length,nreq,shared,total",
    [(8191, 8, True, 4104), (32767, 8, False, 8200), (32767, 16, True, 8208)],
)
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=SM70)])
def test_page_union_capacity(length, nreq, shared, total, monkeypatch, device):
    from vllm.models.qwen4_exp.nvidia.ops.qsa import nvfp4_plan_workspace
    from vllm.v1.worker import workspace

    class Scratch:
        def get_simultaneous(self, *specs):
            return [torch.empty(size, dtype=dtype) for size, dtype in specs]

    monkeypatch.setattr(workspace, "current_workspace_manager", Scratch)
    pages, masks, lens = nvfp4_plan_workspace(16, 4)
    blocks = (length + 1919) // 1920
    table = torch.arange(nreq * blocks, dtype=torch.int32).view(nreq, blocks)
    requests = torch.arange(nreq, dtype=torch.int32).repeat_interleave(16 // nreq)
    positions = torch.arange(length - 16 // nreq, length).repeat(nreq)
    indices = torch.full((16, 2051), -1, dtype=torch.int32)
    expected: dict[int, int] = {}
    for row, (req, pos) in enumerate(zip(requests.tolist(), positions.tolist())):
        start = 0 if shared else (row % 2) * 2048
        tail = (pos + 1) % 4
        indices[row, :2048] = torch.arange(start, start + 2048)
        indices[row, 2048 : 2048 + tail] = torch.arange(pos + 1 - tail, pos + 1)
        for t in indices[row, : 2048 + tail].tolist():
            page = (req * blocks + t // 1920) * 512 + t % 1920 // 4
            expected[page] = expected.get(page, 0) | (1 << (4 * row + t % 4))
    assert len(expected) == total <= pages.shape[1]
    if device == "cpu":
        return
    importlib.import_module("vllm._sm70_flashnext_prefill_C")
    pages, masks, lens = pages.cuda(), masks.cuda(), lens.cuda()
    torch.ops.vllm_sm70_fn_prefill.qsa_sparse_page4_plan_sm70(
        indices.cuda(),
        table.cuda(),
        requests.cuda(),
        positions.cuda(),
        torch.full((nreq,), length, dtype=torch.int32, device="cuda"),
        pages,
        masks,
        lens,
        1920,
        table.numel(),
        16,
        False,
    )
    actual: dict[int, int] = {}
    for page, mask in zip(
        pages[0, : lens.item() // 4].tolist(), masks[0, : lens.item() // 4].tolist()
    ):
        bits = mask & ((1 << 64) - 1)
        assert not (actual.get(page, 0) & bits)
        actual[page] = actual.get(page, 0) | bits
    assert actual == expected


@pytest.mark.parametrize(
    ("rows", "prefill", "lane", "expected"),
    [
        (1, False, False, "split"),
        (16, False, False, "split"),
        (64, False, False, "split"),
        (65, False, False, "page4"),
        (4, True, False, "page4"),
        (4, False, True, "page4"),
    ],
)
def test_gpu_reader_dispatch(rows, prefill, lane, expected, monkeypatch):
    from types import SimpleNamespace

    from vllm.config import VllmConfig
    from vllm.forward_context import get_forward_context, set_forward_context
    from vllm.models.qwen4_exp.nvidia import qsa
    from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops

    impl = qsa.Qwen4ExpQSAFlashAttentionImpl.__new__(qsa.Qwen4ExpQSAFlashAttentionImpl)
    impl.kv_cache_dtype, impl.head_size = "nvfp4", 256
    impl.alibi_slopes = impl.sinks = None
    impl.sliding_window = (-1, -1)
    layer = SimpleNamespace(
        topk_indices_buffer=torch.zeros((rows, 2051), dtype=torch.int32),
        qsa_draft_native_scales=None,
        sm70_qsa_paged_int8_h6=False,
        sm70_qsa_prefill_page4=False,
        _k_scale_float=1.0,
        _v_scale_float=1.0,
    )
    metadata = SimpleNamespace(
        num_actual_tokens=rows,
        block_table=torch.zeros((rows, 1), dtype=torch.int32),
        max_query_len=1,
    )
    cache = torch.zeros((1, 2, 4, 1, 144), dtype=torch.uint8)
    query = torch.zeros((rows, 4, 256), dtype=torch.float16)
    out = torch.empty_like(query)
    calls = []

    def record(route):
        def run(*args, **kwargs):
            assert args[1].shape[-1] == 128
            assert kwargs["k_scale_cache"].shape[-1] == 16
            assert kwargs["v_scale_cache"].shape[-1] == 16
            calls.append(route)

        return run

    monkeypatch.setattr(qsa, "in_lane", lambda: lane)
    monkeypatch.setattr(qsa, "qsa_gpu_history", record("split"))
    monkeypatch.setattr(qsa_ops, "qsa_sparse_paged_attention", record("page4"))
    with set_forward_context({}, VllmConfig()):
        get_forward_context().additional_kwargs["qsa_has_prefill"] = prefill
        impl.forward_qsa(
            layer,
            query,
            query,
            query,
            cache,
            metadata,
            out,
            torch.arange(rows, dtype=torch.int32),
            query_positions=torch.zeros(rows, dtype=torch.int64),
            sequence_lengths=torch.ones(rows, dtype=torch.int32),
        )
    assert calls == [expected]
