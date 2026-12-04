# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness tests for the fused QSA pre-indexer."""

import os

import pytest
import torch

from vllm.models.qwen4_exp.common.qsa_cache import (
    canonical_qsa_rope_positions,
    circular_qsa_slot_mapping,
    compressed_qsa_slot_mapping,
)
from vllm.models.qwen4_exp.common.qsa_index_codec import (
    decode_qsa_index_int8,
    encode_qsa_index_int8,
)
from vllm.models.qwen4_exp.nvidia.indexer_qsa import apply_qsa_rope
from vllm.models.qwen4_exp.nvidia.ops.qsa import (
    qsa_compress_groups_with_ratio,
    qsa_store_cache_rows,
)
from vllm.models.qwen4_exp.nvidia.ops.qsa_pre_indexer import (
    QSAMainPrepare,
    qsa_pre_indexer,
    qsa_prepare_main,
)
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.v1.attention.kv_cache_view import KVCacheView, bind_planar_kv_cache
from vllm.v1.attention.kv_codecs import resolve_kv_codec

requires_qsa_kernels = pytest.mark.skipif(
    not current_platform.is_cuda() or not HAS_TRITON,
    reason="QSA kernels require CUDA and Triton",
)

HQ, D = 4, 128
CR = 4
MROPE_SECTION = (11, 11, 10)
EPS = 1e-6
BLOCK_SIZE = 16
COMP_PAGE = BLOCK_SIZE // CR
ROPE_POS_OFFSET = D
RTOL = 1.6e-2
ATOL = 1e-2
MIXED_BATCH = ([260, 259, 138], [1, 1, 37], [8, 8, 8])


def _gemma_rmsnorm(
    input_: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Reference Gemma RMSNorm that also runs on SM70."""
    input_float = input_.float()
    normalized = input_float * torch.rsqrt(
        input_float.square().mean(dim=-1, keepdim=True) + eps
    )
    return (normalized * (1.0 + weight.float())).to(input_.dtype)


def _make_block_table(block_counts):
    num_blocks = sum(block_counts)
    table = torch.full((len(block_counts), max(block_counts)), -1, dtype=torch.int32)
    physical_blocks = torch.randperm(num_blocks)
    offset = 0
    for request, count in enumerate(block_counts):
        table[request, :count] = physical_blocks[offset : offset + count]
        offset += count
    return table, num_blocks


@pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1" and not current_platform.is_cuda(),
    reason="requires CUDA or the Triton interpreter",
)
@pytest.mark.parametrize(
    ("rows", "kv_dtype", "mrope"),
    [
        (1, "int8", True),
        (1, "float16", False),
        (4, "int8", True),
        (5, "float16", True),
        (16, "float16", False),
    ],
)
def test_qwen4_fused_main_prepare(rows, kv_dtype, mrope):
    device = "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda"
    torch.manual_seed(41)
    hq, head_dim = 4, 256
    positions = torch.arange(rows, device=device, dtype=torch.int64)
    rope_positions = (
        torch.stack((positions, positions + 1, positions + 3)) if mrope else positions
    )
    theta = torch.arange(rows + 3, device=device)[:, None] * torch.linspace(
        0.1, 1, 32, device=device
    )
    cos_sin = torch.cat((theta.cos(), theta.sin()), dim=-1).half()
    qkv = torch.randn(rows, (2 * hq + 2) * head_dim, dtype=torch.float16, device=device)
    if kv_dtype == "int8":
        qkv[0, -head_dim : -head_dim + 5] = torch.tensor(
            [127, 0.5, 1.5, -0.5, -1.5], device=device
        )
    q_weight = torch.randn(head_dim, dtype=torch.float16, device=device) * 0.2
    k_weight = q_weight.flip(0)
    # Write both pages through a sliced carrier with a nonzero storage offset.
    slots = positions + 31
    if rows > 1:
        slots[-1] = -1
    if kv_dtype == "int8":
        page_bytes = 32 * 2 * (head_dim + 4)
        carrier = bind_planar_kv_cache(
            torch.zeros(4 * page_bytes, device=device, dtype=torch.uint8),
            num_blocks=2,
            scheduler_block_size=32,
            kernel_block_size=32,
            num_heads=1,
            head_size=head_dim,
            page_size_bytes=page_bytes,
            member_index=1,
            member_count=2,
        )
    else:
        carrier = torch.zeros(
            4, 2, 32, 1, head_dim, dtype=torch.float16, device=device
        )[1::2]
    codec = resolve_kv_codec(kv_dtype)
    assert codec is not None
    view = KVCacheView.bind(carrier, codec, head_dim)
    q_out = torch.empty(rows, hq, head_dim, dtype=torch.float16, device=device)
    gate_out = torch.empty_like(q_out)
    main = QSAMainPrepare(qkv, q_out, gate_out, q_weight, k_weight, EPS, view, slots)

    side_q = qkv[:, : HQ * D]
    side_k = qkv[:, -D:]
    side_slots = positions % CR
    side_page = torch.zeros((1, 1), dtype=torch.int32, device=device)
    starts = torch.tensor([0, rows], dtype=torch.int32, device=device)
    comp_slots = torch.where(positions % CR == CR - 1, positions // CR, -1)
    work = torch.stack(
        (torch.zeros_like(positions[: rows // CR]), positions[: rows // CR]), dim=1
    )

    def prepare(main_args):
        side_out = torch.empty(rows, HQ, D, dtype=torch.float16, device=device)
        ring = torch.zeros(1, CR, 1, D, dtype=torch.float16, device=device)
        compressed = torch.zeros_like(ring)
        qsa_pre_indexer(
            side_q,
            side_k,
            rope_positions,
            cos_sin,
            q_weight[:D],
            k_weight[:D],
            EPS,
            side_out,
            ring,
            side_slots,
            side_page,
            starts,
            positions,
            compressed,
            comp_slots,
            work,
            compress_ratio=CR,
            mrope_section=MROPE_SECTION if mrope else None,
            rope_pos_offset=None,
            main=main_args,
        )
        return side_out, ring, compressed

    if rows == 1:
        qsa_prepare_main(
            main, rope_positions, cos_sin, MROPE_SECTION if mrope else None
        )
    else:
        for actual, expected in zip(prepare(main), prepare(None)):
            assert torch.equal(actual, expected)

    raw_qg, raw_k, raw_v = qkv.split((2 * hq * head_dim, head_dim, head_dim), dim=-1)
    raw_q, gate = raw_qg.view(rows, hq, 2 * head_dim).chunk(2, dim=-1)
    pairs = torch.arange(32, device=device)
    if mrope:
        axes = torch.where(pairs % 3 == 1, 1, torch.where(pairs % 3 == 2, 2, 0))
        rope_rows = rope_positions[axes, positions[:, None]]
    else:
        rope_rows = positions[:, None]
    cos = cos_sin[rope_rows, pairs][:, None].float()
    sin = cos_sin[rope_rows, pairs + 32][:, None].float()

    def reference(x, weight):
        normed = _gemma_rmsnorm(x, weight, EPS)
        x1, x2, rest = normed.split((32, 32, 192), dim=-1)
        return torch.cat(
            (
                x1.float() * cos - x2.float() * sin,
                x2.float() * cos + x1.float() * sin,
                rest,
            ),
            dim=-1,
        ).half()

    assert torch.equal(gate_out, gate)
    torch.testing.assert_close(q_out, reference(raw_q, q_weight), atol=2e-3, rtol=2e-3)
    active = slots >= 0
    pages = slots[active] // 32
    offsets = slots[active] % 32
    for payload, scale, ref in (
        (view.key, view.key_scale, reference(raw_k[:, None], k_weight)),
        (view.value, view.value_scale, raw_v[:, None]),
    ):
        written = payload[pages, offsets]
        if rows > 1:
            page, offset = divmod(31 + rows - 1, 32)
            assert not payload[page, offset].count_nonzero()
        if scale is None:
            torch.testing.assert_close(written, ref[active], atol=2e-3, rtol=2e-3)
        else:
            f32 = ref[active].float()
            expected_scale = (f32.abs().amax(dim=-1) / 127).clamp_min(1e-6)
            expected_codes = (f32 / expected_scale[..., None]).round().clamp(-128, 127)
            if payload is view.value:
                assert torch.equal(scale[pages, offsets], expected_scale)
                assert torch.equal(written, expected_codes.to(torch.int8))
            else:
                torch.testing.assert_close(scale[pages, offsets], expected_scale)
                assert (written.float() - expected_codes).abs().max() <= 1


@requires_qsa_kernels
@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize(
    "mrope,is_2d_positions,cache_rope_positions,state_size,seq_lens,query_lens,history_lens",
    [
        pytest.param(True, True, True, 4, *MIXED_BATCH, id="mrope"),
        pytest.param(False, False, False, 4, *MIXED_BATCH, id="text"),
        pytest.param(True, False, True, 8, *MIXED_BATCH, id="mrope-model-1d"),
        pytest.param(True, True, False, 4, *MIXED_BATCH, id="mrope-no-position-cache"),
        pytest.param(
            True,
            False,
            False,
            8,
            *MIXED_BATCH,
            id="mrope-model-1d-no-position-cache",
        ),
        pytest.param(
            False, False, True, 4, *MIXED_BATCH, id="text-with-position-cache"
        ),
        pytest.param(True, True, True, 4, [37], [37], [0], id="fresh"),
        pytest.param(True, True, True, 4, [4097], [4097], [0], id="tiled"),
    ],
)
def test_qsa_fused_pre_indexer_matches_unfused(
    mrope,
    is_2d_positions,
    cache_rope_positions,
    state_size,
    seq_lens,
    query_lens,
    history_lens,
) -> None:
    from vllm.model_executor.layers.rotary_embedding import get_rope

    device = "cuda"
    rope_params = {
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000,
        "rope_type": "default",
    }
    if mrope:
        rope_params["mrope_interleaved"] = True
        rope_params["mrope_section"] = list(MROPE_SECTION)
    with torch.device(device):
        rope = get_rope(
            head_size=256,
            max_position=32768,
            rope_parameters=rope_params,
            dtype=torch.bfloat16,
        )

    token_to_req = torch.cat(
        [
            torch.full((length,), request, dtype=torch.int32)
            for request, length in enumerate(query_lens)
        ]
    ).to(device)
    logical_positions = torch.cat(
        [
            torch.arange(seq_len - query_len, seq_len, dtype=torch.int64)
            for seq_len, query_len in zip(seq_lens, query_lens)
        ]
    ).to(device)
    num_tokens = logical_positions.numel()
    query_start_loc = torch.tensor(
        [0, *torch.tensor(query_lens).cumsum(0).tolist()], dtype=torch.int32
    ).to(device)
    positions = (
        torch.stack(
            [
                logical_positions,
                logical_positions // 7 + 3,
                logical_positions // 13 + 11,
            ]
        )
        if is_2d_positions
        else logical_positions
    )
    position_rows = (
        canonical_qsa_rope_positions(positions)
        if cache_rope_positions
        else logical_positions.view(-1, 1, 1).expand(-1, 1, 3)
    )

    compressed_block_counts = [
        (seq_len // CR + COMP_PAGE - 1) // COMP_PAGE for seq_len in seq_lens
    ]
    raw_block_table, num_raw_blocks = _make_block_table([1] * len(seq_lens))
    compressed_block_table, num_compressed_blocks = _make_block_table(
        compressed_block_counts
    )
    raw_block_table = raw_block_table.to(device)
    raw_slots = circular_qsa_slot_mapping(
        raw_block_table,
        token_to_req,
        logical_positions,
        state_size,
        query_start_loc,
    )
    compressed_slots = compressed_qsa_slot_mapping(
        compressed_block_table.to(device),
        token_to_req,
        logical_positions,
        COMP_PAGE,
        CR,
    )
    group_counts = torch.tensor(
        [
            seq_len // CR - (seq_len - query_len) // CR
            for seq_len, query_len in zip(seq_lens, query_lens)
        ],
        dtype=torch.int32,
        device=device,
    )
    k_work_counts = torch.maximum(group_counts, torch.ones_like(group_counts))
    k_start_loc = torch.cat([k_work_counts.new_zeros(1), k_work_counts.cumsum(0)])
    work_requests = torch.repeat_interleave(
        torch.arange(len(query_lens), dtype=torch.int32, device=device),
        k_work_counts,
    )
    local_work = torch.arange(
        int(k_start_loc[-1]), dtype=torch.int32, device=device
    ) - torch.repeat_interleave(k_start_loc[:-1], k_work_counts)
    max_k_work = (num_tokens + (CR - 1) * len(query_lens)) // CR
    k_work_metadata = torch.full((max_k_work, 2), -1, dtype=torch.int32, device=device)
    k_work_metadata[: work_requests.numel()] = torch.stack(
        (work_requests, local_work), dim=1
    )

    raw_width = D + 12 if cache_rope_positions else D
    # Match vLLM's padded-page cache layout: rows are contiguous, while physical
    # blocks have a larger stride than their logical contents.
    raw_page_elements = state_size * raw_width
    fused_raw_storage = torch.zeros(
        num_raw_blocks,
        raw_page_elements + 16,
        dtype=torch.bfloat16,
        device=device,
    )
    fused_raw = torch.as_strided(
        fused_raw_storage,
        (num_raw_blocks, state_size, 1, raw_width),
        (raw_page_elements + 16, raw_width, raw_width, 1),
    )
    for request, history_len in enumerate(history_lens):
        history_end = seq_lens[request] - query_lens[request]
        for position in range(history_end - history_len, history_end):
            block = int(raw_block_table[request, 0])
            row = fused_raw[block, position % state_size, 0]
            row[:D] = torch.randn(D, dtype=torch.bfloat16, device=device)
            if cache_rope_positions:
                row[ROPE_POS_OFFSET:].view(torch.int64).copy_(
                    torch.tensor(
                        [position, position // 7 + 3, position // 13 + 11],
                        dtype=torch.int64,
                        device=device,
                    )
                )
    unfused_raw = fused_raw.clone()
    compressed_page_elements = COMP_PAGE * D
    fused_compressed_storage = torch.zeros(
        num_compressed_blocks,
        compressed_page_elements + 16,
        dtype=torch.bfloat16,
        device=device,
    )
    fused_compressed = torch.as_strided(
        fused_compressed_storage,
        (num_compressed_blocks, COMP_PAGE, 1, D),
        (compressed_page_elements + 16, D, D, 1),
    )
    unfused_compressed = fused_compressed.clone()

    projected_qk = torch.randn(
        num_tokens, (HQ + 1) * D, dtype=torch.bfloat16, device=device
    )
    q_weight = torch.randn(D, dtype=torch.bfloat16, device=device) * 0.2
    k_weight = torch.randn(D, dtype=torch.bfloat16, device=device) * 0.2

    fused_query = torch.empty(num_tokens, HQ, D, dtype=torch.bfloat16, device=device)
    qsa_pre_indexer(
        projected_qk[:, : HQ * D],
        projected_qk[:, HQ * D :],
        positions,
        rope.cos_sin_cache,
        q_weight,
        k_weight,
        EPS,
        fused_query,
        fused_raw,
        raw_slots,
        raw_block_table,
        query_start_loc,
        logical_positions,
        fused_compressed,
        compressed_slots,
        k_work_metadata,
        compress_ratio=CR,
        mrope_section=MROPE_SECTION if mrope else None,
        rope_pos_offset=ROPE_POS_OFFSET if cache_rope_positions else None,
    )

    unfused_query = projected_qk[:, : HQ * D].reshape(num_tokens, HQ, D)
    unfused_query = _gemma_rmsnorm(
        unfused_query.reshape(-1, D), q_weight, EPS
    ).reshape_as(unfused_query)
    unfused_query = apply_qsa_rope(rope, positions, unfused_query)

    raw_keys = unfused_raw[..., :D]
    rope_positions = (
        unfused_raw[..., ROPE_POS_OFFSET:].view(torch.int64)
        if cache_rope_positions
        else None
    )
    pooled, first_positions = qsa_compress_groups_with_ratio(
        projected_qk[:, HQ * D :].reshape(-1, 1, D),
        position_rows,
        raw_keys,
        raw_block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
        CR,
        rope_positions,
    )
    compressed_rows = _gemma_rmsnorm(pooled.reshape(-1, D), k_weight, EPS).reshape(
        -1, 1, D
    )
    group_positions = (
        first_positions.transpose(0, 1) if mrope else first_positions[:, 0]
    )
    compressed_rows = apply_qsa_rope(rope, group_positions, compressed_rows)
    qsa_store_cache_rows(unfused_compressed, compressed_slots, compressed_rows)
    qsa_store_cache_rows(raw_keys, raw_slots, projected_qk[:, HQ * D :])
    if rope_positions is not None:
        qsa_store_cache_rows(rope_positions, raw_slots, position_rows)

    torch.testing.assert_close(fused_query, unfused_query, rtol=RTOL, atol=ATOL)
    assert torch.equal(fused_raw.view(torch.int16), unfused_raw.view(torch.int16))
    torch.testing.assert_close(
        fused_compressed, unfused_compressed, rtol=RTOL, atol=ATOL
    )


@pytest.mark.skipif(
    not current_platform.is_cuda() and os.getenv("TRITON_INTERPRET") != "1",
    reason="Requires CUDA or the Triton CPU interpreter",
)
@pytest.mark.parametrize(
    "use_fused",
    [False, pytest.param(True, marks=requires_qsa_kernels)],
)
def test_int8_writers_only_store_closed_groups(monkeypatch, use_fused):
    device = "cuda" if current_platform.is_cuda() else "cpu"
    if device == "cpu":
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    positions = torch.arange(4, 15, device=device)
    requests = torch.zeros_like(positions, dtype=torch.int32)
    starts = torch.tensor([0, positions.numel()], dtype=torch.int32, device=device)
    table = torch.tensor([[2, 1]], dtype=torch.int32, device=device)
    slots = compressed_qsa_slot_mapping(table, requests, positions, 2, CR)
    raw_slots = (positions % CR).to(torch.int64)
    raw_table = torch.zeros((1, 1), dtype=torch.int32, device=device)
    work = torch.tensor([[0, 0], [0, 1], [-1, -1]], dtype=torch.int32, device=device)
    keys = torch.randn((positions.numel(), D), dtype=torch.float16, device=device)
    q = torch.zeros_like(keys)
    q_out = torch.empty_like(q[:, None])
    weight = torch.zeros(D, dtype=q.dtype, device=device)
    angles = torch.randn((15, D // 4), dtype=q.dtype, device=device)
    cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1)

    def fused(cache):
        raw = keys.new_zeros((1, CR, 1, D))
        qsa_pre_indexer(
            q,
            keys,
            positions,
            cos_sin,
            weight,
            weight,
            EPS,
            q_out,
            raw,
            raw_slots,
            raw_table,
            starts,
            positions,
            cache,
            slots,
            work,
            compress_ratio=CR,
            mrope_section=None,
            rope_pos_offset=None,
        )
        return raw

    # Non-adjacent physical pages and a padded stride, with untouched bytes
    # distinguishable from any valid stored row.
    storage = torch.full((3, 280), -128, dtype=torch.int8, device=device)
    expected = storage.clone()
    int8 = storage.as_strided((3, 2, 1, 132), (280, 132, 132, 1))
    expected_view = expected.as_strided(int8.shape, int8.stride())
    live = slots >= 0
    pages, rows = slots[live] // 2, slots[live] % 2
    assert slots[live].tolist() == [5, 2]
    if use_fused:
        fp16 = keys.new_zeros((3, 2, 1, D))
        raw_fp16 = fused(fp16)
        raw_int8 = fused(int8)
        torch.testing.assert_close(raw_int8, raw_fp16, rtol=0, atol=0)
        dense = fp16[pages, rows]
    else:
        keys[3] = 0
        keys[7, :5] = keys.new_tensor([127.0, 1.5, 2.5, -1.5, -2.5])
        qsa_store_cache_rows(int8, slots, keys)
        dense = keys[live, None]
    reference = encode_qsa_index_int8(dense)
    torch.testing.assert_close(
        decode_qsa_index_int8(int8[pages, rows]),
        decode_qsa_index_int8(reference),
        rtol=0,
        atol=0,
    )
    expected_view[pages, rows] = int8[pages, rows]
    assert torch.equal(storage, expected)


@pytest.mark.skipif(
    os.getenv("TRITON_INTERPRET") != "1" and not current_platform.is_cuda(),
    reason="requires CUDA or the Triton interpreter",
)
def test_pre_indexer_independent_q_positions():
    device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"
    torch.manual_seed(127)
    rows = 16
    logical = torch.arange(rows, device=device)
    positions = torch.stack((logical, logical + 1, logical + 3))
    angles = torch.arange(rows + 3, device=device)[:, None] * torch.linspace(
        0.1, 1, D // 4, device=device
    )
    cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1).half()
    q = torch.randn(rows, HQ * D, dtype=torch.float16, device=device)
    k = torch.randn(rows, D, dtype=q.dtype, device=device)
    weight = torch.randn(D, dtype=q.dtype, device=device) * 0.2
    raw_slots = logical % CR
    table = torch.zeros((1, 1), dtype=torch.int32, device=device)
    starts = torch.tensor([0, rows], dtype=torch.int32, device=device)
    compressed_slots = torch.where(raw_slots == CR - 1, logical // CR, -1)
    groups = torch.arange(rows // CR, dtype=torch.int32, device=device)
    work = torch.stack((torch.zeros_like(groups), groups), dim=1)

    def prepare(query, **kwargs):
        out = query.new_empty((query.shape[0], HQ, D))
        raw = k.new_zeros((1, CR, 1, D))
        compressed = torch.zeros(
            (1, COMP_PAGE, 1, D + 4), device=device, dtype=torch.int8
        )
        qsa_pre_indexer(
            query,
            k,
            positions,
            cos_sin,
            weight,
            weight,
            EPS,
            out,
            raw,
            raw_slots,
            table,
            starts,
            logical,
            compressed,
            compressed_slots,
            work,
            compress_ratio=CR,
            mrope_section=MROPE_SECTION,
            rope_pos_offset=None,
            **kwargs,
        )
        return out, raw, compressed

    full_q, full_raw, full_compressed = prepare(q)
    explicit_positions = positions.T.contiguous().T
    same_size = prepare(q, q_positions=explicit_positions)
    for actual, expected in zip(same_size, (full_q, full_raw, full_compressed)):
        assert torch.equal(actual, expected)

    owned = torch.tensor([2, 3, 12, 13], device=device)
    folded_q, folded_raw, folded_compressed = prepare(
        q[owned], q_positions=explicit_positions[:, owned]
    )
    assert torch.equal(folded_q, full_q[owned])
    assert torch.equal(folded_raw, full_raw)
    assert torch.equal(folded_compressed, full_compressed)
    assert torch.equal(full_raw[0, :, 0], k[-CR:])
    assert torch.all(full_compressed[..., :D].count_nonzero(dim=-1) > 0)
