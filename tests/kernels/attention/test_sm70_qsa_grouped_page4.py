# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import math

import pytest
import torch


def _require_grouped_page4():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    if torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("grouped QSA page4 is SM70-only")
    interface = pytest.importorskip("flash_attn_v100.flash_attn_interface")
    extension = interface.flash_attn_v100_cuda
    if not hasattr(extension, "grouped_sparse_page4_fwd"):
        pytest.skip("Flash-V100 extension lacks grouped sparse page4")
    return extension


def _grouped_page4_abi_version(extension) -> int:
    capability = getattr(extension, "grouped_sparse_page4_abi_version", None)
    if callable(capability):
        return int(capability())
    doc = getattr(extension.grouped_sparse_page4_fwd, "__doc__", "") or ""
    return 2 if "arg11:" in doc else 1 if "arg8:" in doc else 0


@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8_e4m3"])
@torch.inference_mode()
def test_sm70_qsa_grouped_page4_calibrated_kv(kv_cache_dtype: str) -> None:
    extension = _require_grouped_page4()
    abi_version = _grouped_page4_abi_version(extension)
    if kv_cache_dtype == "fp8_e4m3" and abi_version < 2:
        pytest.skip("installed grouped page4 ABI does not support quantized K/V")
    torch.manual_seed(7)
    query = torch.randn((8, 6, 256), dtype=torch.float16, device="cuda") * 0.2
    key = torch.randn((1, 4, 1, 256), dtype=torch.float16, device="cuda") * 0.35
    value = torch.randn_like(key) * 0.3
    k_scale = float(key.abs().max().item()) / 448.0
    v_scale = float(value.abs().max().item()) / 448.0
    if kv_cache_dtype == "fp8_e4m3":
        key_cache = (key / k_scale).to(torch.float8_e4m3fn).view(torch.uint8)
        value_cache = (value / v_scale).to(torch.float8_e4m3fn).view(torch.uint8)
        reference_key = key_cache.view(torch.float8_e4m3fn).float() * k_scale
        reference_value = value_cache.view(torch.float8_e4m3fn).float() * v_scale
    else:
        key_cache = key
        value_cache = value
        reference_key = key.float()
        reference_value = value.float()
        k_scale = v_scale = 1.0

    block_table = torch.tensor([[0]], dtype=torch.int32, device="cuda")
    token_masks = torch.full((1, 1), 0xFFFFFFFF, dtype=torch.uint32, device="cuda")
    seq_lens = torch.tensor([4], dtype=torch.int32, device="cuda")
    output = torch.empty_like(query)
    lse = torch.empty((8, 6), dtype=torch.float32, device="cuda")
    args = (
        query,
        key_cache,
        value_cache,
        output,
        block_table,
        token_masks,
        seq_lens,
        lse,
        256**-0.5,
    )
    if abi_version >= 2:
        extension.grouped_sparse_page4_fwd(
            *args,
            kv_cache_dtype,
            k_scale,
            v_scale,
        )
    else:
        extension.grouped_sparse_page4_fwd(*args)

    reference_key = reference_key.view(4, 256)
    reference_value = reference_value.view(4, 256)
    scores = torch.matmul(query.float(), reference_key.transpose(0, 1)) / math.sqrt(256)
    probabilities = torch.softmax(scores, dim=-1)
    reference = torch.matmul(probabilities, reference_value)
    torch.testing.assert_close(output.float(), reference, atol=3e-2, rtol=3e-2)


@pytest.mark.parametrize("tokens", [128, 1024, 1536, 4096, 8192])
@torch.inference_mode()
def test_sm70_qsa_hmma_page4_q16(tokens: int) -> None:
    from vllm._sm70_flashnext_prefill_ops import has_sm70_flashnext_prefill_ops

    if not (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (7, 0)
        and has_sm70_flashnext_prefill_ops()
    ):
        pytest.skip("Requires the SM70 prefill extension")

    page_size = 400
    seq_lengths = (tokens - 1, 1) if tokens == 128 else (tokens,)
    history = 8192 if tokens == 8192 else 0
    req = torch.repeat_interleave(
        torch.arange(len(seq_lengths), device="cuda", dtype=torch.int32),
        torch.tensor(seq_lengths, device="cuda"),
    )
    positions = torch.cat(
        [
            torch.arange(history, history + length, device="cuda")
            for length in seq_lengths
        ]
    )
    lengths = torch.tensor(seq_lengths, device="cuda", dtype=torch.int32) + history
    block_cols = math.ceil((max(seq_lengths) + history) / page_size)
    blocks = len(seq_lengths) * block_cols
    table = (
        torch.arange(blocks, device="cuda", dtype=torch.int32)
        .reshape(-1, block_cols)
        .flip(1)
    )
    kv = (
        torch.randn(blocks, 2, page_size, 1, 256, device="cuda", dtype=torch.float16)
        * 0.3
    )
    key, value = kv[:, 0], kv[:, 1]
    q = torch.randn(tokens, 4, 256, device="cuda", dtype=torch.float16) * 0.2
    out = torch.empty_like(q)
    cols = torch.arange(2051, device="cuda")[None, :]
    visible = positions[:, None] + 1
    complete = (visible // 4 * 4).clamp(max=2048)
    tail = visible % 4
    selected = torch.where(
        cols < complete,
        cols,
        torch.where(cols < complete + tail, visible - tail + cols - complete, -1),
    ).to(torch.int32)
    max_pages = math.ceil((max(seq_lengths) + history) / 4) * len(seq_lengths)
    groups = tokens // 16
    pages = torch.empty((groups, max_pages), device="cuda", dtype=torch.int32)
    masks = torch.empty_like(pages, dtype=torch.int64)
    union_lengths = torch.empty(groups, device="cuda", dtype=torch.int32)
    native = torch.ops.vllm_sm70_fn_prefill

    def launch() -> None:
        native.qsa_sparse_page4_plan_sm70(
            selected,
            table,
            req,
            positions,
            lengths,
            pages,
            masks,
            union_lengths,
            page_size,
            blocks,
            16,
            max_pages <= 3584,
        )
        native.qsa_sparse_page4_fwd_d256_sm70(
            out, q, key, value, pages, masks, union_lengths, 256**-0.5
        )

    launch()
    if tokens == 1024:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch()
        q.mul_(2)
        out.zero_()
        graph.replay()

    # Expand the final group's mask back to physical token slots.
    page_count = union_lengths[-1].item() // 4
    page_ids = pages[-1, :page_count].tolist()
    page_masks = masks[-1, :page_count].tolist()
    physical_table = table.tolist()
    for local_row, (selection, request) in enumerate(
        zip(selected[-16:].tolist(), req[-16:].tolist())
    ):
        expected = {
            physical_table[request][t // page_size] * page_size + t % page_size
            for t in selection
            if t >= 0
        }
        actual = {
            (page // 128) * page_size + (page % 128) * 4 + offset
            for page, mask in zip(page_ids, page_masks)
            for offset in range(4)
            if mask & (1 << (local_row * 4 + offset))
        }
        assert actual == expected

    # Torch reference uses the same selections and physical table.
    for start in range(0, tokens, 64):
        rows = slice(start, start + 64)
        ids = selected[rows].long()
        safe = ids.clamp_min(0)
        phys = table[req[rows, None].long(), safe // page_size].long()
        offsets = safe % page_size
        ks = key[phys, offsets, 0].float()
        vs = value[phys, offsets, 0].float()
        scores = (q[rows].float() @ ks.transpose(-1, -2)) * (256**-0.5)
        scores.masked_fill_(ids[:, None, :] < 0, float("-inf"))
        reference = scores.softmax(dim=-1) @ vs
        torch.testing.assert_close(out[rows].float(), reference, atol=3e-2, rtol=3e-2)


@pytest.mark.parametrize("page_size", [4, 16, 32])
@torch.inference_mode()
def test_qsa_page4_single_request_order_and_aliases(page_size):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("requires SM70")
    pytest.importorskip("vllm._sm70_flashnext_prefill_C")

    op = torch.ops.vllm_sm70_fn_prefill.qsa_sparse_page4_plan_sm70
    req = torch.zeros(16, dtype=torch.int32, device="cuda")
    pitch = page_size // 4
    first = 21 * pitch
    cases = [
        ("distinct", [21, 4], [first, 4 * pitch]),
        ("shared", [21, 21], [first]),
        ("pad", [21, -1], [first]),
        ("out_of_range", [21, 22], [first]),
    ]
    if page_size == 4:
        # Physical pages 21 and 11 hash to the same warp in reverse order.
        # The hole must neither appear in the plan nor force physical order.
        cases.append(("hole", [21, -1, 11], [21, 11]))
    for name, bt, wanted in cases:
        ids = torch.full((16, 2051), -1, dtype=torch.int32, device="cuda")
        for i in range(len(bt)):
            ids[:, 4 * i : 4 * (i + 1)] = torch.arange(4, device="cuda") + i * page_size
        length = len(bt) * page_size
        pos = torch.full((16,), length - 1, device="cuda", dtype=torch.int64)
        seq = torch.tensor([length], dtype=torch.int32, device="cuda")
        table = torch.tensor([bt], device="cuda", dtype=torch.int32)
        p = torch.empty((1, 16), device="cuda", dtype=torch.int32)
        m = torch.empty_like(p, dtype=torch.int64)
        lengths = torch.empty((1,), device="cuda", dtype=torch.int32)
        op(ids, table, req, pos, seq, p, m, lengths, page_size, 22, 16, True)
        pages = p[0, : int(lengths[0]) // 4].tolist()
        assert pages == wanted and (m[0, : len(pages)] == -1).all(), (name, pages)


def _require_sm70_prefill() -> None:
    from vllm._sm70_flashnext_prefill_ops import has_sm70_flashnext_prefill_ops

    if not (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (7, 0)
        and has_sm70_flashnext_prefill_ops()
    ):
        pytest.skip("Requires the SM70 prefill extension")


@pytest.mark.parametrize("block_size", [4, 16, 32])
@torch.inference_mode()
def test_sm70_qsa_page4_q16_int8(block_size: int) -> None:
    _require_sm70_prefill()
    # Two Q16 groups, a masked hole and a partial final tile. Some rows
    # start attending only after the first 64 keys.
    rng = torch.Generator(device="cuda").manual_seed(42)
    blocks = math.ceil(70 * 4 / block_size)
    kv = torch.randint(
        -128,
        128,
        (blocks, 2, block_size, 1, 256),
        dtype=torch.int8,
        device="cuda",
        generator=rng,
    )
    scales = torch.rand(kv.shape[:-1], device="cuda", generator=rng) * 0.005
    q = torch.randn(32, 4, 256, device="cuda", generator=rng).half() * 0.25
    pages = torch.randperm(70, device="cuda", dtype=torch.int32, generator=rng).view(
        2, 35
    )
    lengths = torch.tensor([140, 68], dtype=torch.int32, device="cuda")
    col = torch.arange(140, device="cuda")
    visible = col[None, None, :] < lengths[:, None, None]
    visible = visible & (col >= torch.arange(16, device="cuda")[:, None] * 4 + 4)
    visible[:, :, 8:12] = False
    pages[:, 2] = -1
    bits = visible.view(2, 16, 35, 4).transpose(1, 2).reshape(2, 35, 64)
    masks = (bits.long() << torch.arange(64, device="cuda")).sum(-1)
    out = torch.empty_like(q)

    torch.ops.vllm_sm70_fn_prefill.qsa_sparse_page4_fwd_d256_int8_sm70(
        out,
        q,
        kv[:, 0],
        kv[:, 1],
        scales[:, 0],
        scales[:, 1],
        pages,
        masks,
        lengths,
        256**-0.5,
    )

    tokens = (pages.clamp_min(0).long()[:, :, None] * 4 + col[:4]).flatten(1)
    dense = (kv.float() * scales.unsqueeze(-1)).half().float()
    k, v = (plane.reshape(-1, 256)[tokens] for plane in dense.unbind(1))
    scores = q.float().view(2, 64, 256) @ k.transpose(1, 2) / 16
    scores.view(2, 16, 4, 140).masked_fill_(~visible[:, :, None, :], -torch.inf)
    reference = (scores.softmax(-1) @ v).view_as(q)
    torch.testing.assert_close(out.float(), reference, atol=2e-3, rtol=2e-3)


@torch.inference_mode()
def test_sm70_qsa_page4_q16_int8_partial_masks() -> None:
    _require_sm70_prefill()
    # Zero logits give a uniform average over the selected values. Rows 0
    # and 15 cross the tile boundary, while their warp neighbors are masked.
    q = torch.zeros(16, 4, 256, device="cuda", dtype=torch.float16)
    k = torch.zeros(17, 4, 1, 256, device="cuda", dtype=torch.int8)
    v = torch.zeros_like(k)
    v[15:, :, 0] = torch.tensor(
        [[1, 2, 4, 8], [16, 32, 64, -128]], device="cuda", dtype=torch.int8
    )[:, :, None]
    scales = torch.ones(17, 4, 1, device="cuda")
    pages = torch.arange(17, device="cuda", dtype=torch.int32)[None, :]
    masks = torch.zeros(1, 17, device="cuda", dtype=torch.int64)
    masks[0, 15] = 0x1 | (0x7 << 60)
    masks[0, 16] = 0x3 | (0x5 << 60)
    lengths = torch.tensor([68], device="cuda", dtype=torch.int32)
    out = torch.full_like(q, torch.nan)
    torch.ops.vllm_sm70_fn_prefill.qsa_sparse_page4_fwd_d256_int8_sm70(
        out, q, k, v, scales, scales, pages, masks, lengths, 256**-0.5
    )

    expected = torch.zeros_like(q)
    expected[0] = (1 + 16 + 32) / 3
    expected[15] = (1 + 2 + 4 + 16 + 64) / 5
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
