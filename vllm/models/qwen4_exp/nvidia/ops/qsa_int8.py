# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Planar token/head readers. Legacy scalar QSA kernels remain unchanged."""

import importlib
import math

import torch

from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.models.deepseek_v4.common.ops.fp8_software import (
    fp8_e4m3fn_bits_to_fp32_bitcast,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.attention.kv_cache_view import KVPageMapping
from vllm.v1.attention.kv_codecs import FP8_E4M3_PER_TOKEN_HEAD, INT8


@triton.jit(do_not_specialize=["num_requests", "num_rows"])
def _int8_sparse_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    final_lse_ptr,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    k_scale,
    v_scale,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KV_E4M3: tl.constexpr,
    RESOLVED_INDICES: tl.constexpr = False,
    K_SCALES=None,
    V_SCALES=None,
    KS_BLOCK: tl.constexpr = 0,
    KS_TOKEN: tl.constexpr = 0,
    KS_HEAD: tl.constexpr = 0,
    VS_BLOCK: tl.constexpr = 0,
    VS_TOKEN: tl.constexpr = 0,
    VS_HEAD: tl.constexpr = 0,
    DENSE: tl.constexpr = False,
    POSITIONS=None,
    SEQLENS=None,
    CAUSAL: tl.constexpr = True,
    SKIP_EMPTY_SPLITS: tl.constexpr = False,
    WINDOW_LEFT: tl.constexpr = -1,
    WINDOW_RIGHT: tl.constexpr = 0,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    )
    max_value = tl.full((BLOCK_M,), -1e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    softmax_scale_log2: tl.constexpr = HEAD_DIM ** (-0.5) * 1.4426950408889634
    qk_scale_log2 = softmax_scale_log2 * k_scale
    first_token = 0
    if DENSE:
        live_length = tl.load(SEQLENS + safe_request)
        if CAUSAL:
            live_length = tl.minimum(live_length, tl.load(POSITIONS + row) + 1)
        if WINDOW_LEFT >= 0:
            # Row at position p reads tokens p - left .. p + right only.
            position = tl.load(POSITIONS + row)
            first_token = tl.maximum(position - WINDOW_LEFT, 0)
            live_length = tl.minimum(live_length, position + WINDOW_RIGHT + 1)
            live_length -= first_token
        live_tiles = tl.cdiv(tl.maximum(live_length, 0), BLOCK_N)
        split_tile_start = split_id * live_tiles // NUM_SPLITS
        split_tile_end = (split_id + 1) * live_tiles // NUM_SPLITS
    else:
        split_tile_start = split_id * NUM_TILES // NUM_SPLITS
        split_tile_end = (split_id + 1) * NUM_TILES // NUM_SPLITS
    if SKIP_EMPTY_SPLITS:
        # DCP localization packs this rank's tokens before the -1 tail.
        first = tl.load(
            indices_ptr + row * stride_indices_row + split_tile_start * BLOCK_N
        )
        if first < 0:
            split_tile_end = split_tile_start
    for tile in range(split_tile_start, split_tile_end):
        columns = tile * BLOCK_N + column_offsets
        if DENSE:
            logical_token = tl.where(columns < live_length, first_token + columns, -1)
        else:
            logical_token = tl.load(
                indices_ptr + row * stride_indices_row + columns,
                mask=columns < TOPK,
                other=-1,
            )
        safe_token = tl.maximum(logical_token, 0)
        logical_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid = (request >= 0) & (request < num_requests) & (logical_token >= 0)
        if RESOLVED_INDICES:
            physical_page = logical_page
        else:
            valid &= logical_page < PAGE_TABLE_WIDTH
            physical_page = tl.load(
                block_table_ptr
                + safe_request * stride_table_req
                + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
                mask=valid,
                other=-1,
            )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        keys = tl.load(
            k_cache_ptr
            + safe_page[None, :] * stride_k_block
            + page_offset[None, :] * stride_k_token
            + kv_head * stride_k_head
            + dim_offsets[:, None],
            mask=valid[None, :],
            other=0.0,
        )
        values = tl.load(
            v_cache_ptr
            + safe_page[:, None] * stride_v_block
            + page_offset[:, None] * stride_v_token
            + kv_head * stride_v_head
            + dim_offsets[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        if KV_E4M3:
            keys = fp8_e4m3fn_bits_to_fp32_bitcast(keys)
            values = fp8_e4m3fn_bits_to_fp32_bitcast(values)
        keys = keys.to(query.dtype)
        values = values.to(query.dtype)
        key_scales = tl.load(
            K_SCALES
            + safe_page * KS_BLOCK
            + page_offset * KS_TOKEN
            + kv_head * KS_HEAD,
            mask=valid,
            other=0.0,
        )
        value_scales = tl.load(
            V_SCALES
            + safe_page * VS_BLOCK
            + page_offset * VS_TOKEN
            + kv_head * VS_HEAD,
            mask=valid,
            other=0.0,
        )
        scores = tl.dot(query, keys)
        scores *= key_scales[None, :]
        scores *= qk_scale_log2
        scores = tl.where(valid[None, :], scores, -1e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        weighted = tl.where(valid[None, :], probabilities * value_scales[None, :], 0.0)
        high = weighted.to(values.dtype)
        low = ((weighted - high.to(tl.float32)) * 2048.0).to(values.dtype)
        pv = tl.dot(low, values) * (1.0 / 2048.0)
        pv = tl.dot(high, values, acc=pv)
        accumulator = accumulator * alpha[:, None] + pv
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max
    has_values = (normalizer > 0) | (normalizer != normalizer)
    normalized_output = tl.where(
        has_values[:, None], accumulator / tl.maximum(normalizer[:, None], 1e-20), 0.0
    )
    output_mask = head_offsets[:, None] < GROUP_SIZE
    if NUM_SPLITS == 1:
        if final_lse_ptr is not None:
            lse = tl.where(
                has_values,
                max_value + tl.math.log2(tl.maximum(normalizer, 1e-20)),
                -float("inf"),
            )
            tl.store(
                final_lse_ptr + row * NUM_QUERY_HEADS + first_head + head_offsets,
                lse,
                mask=head_offsets < GROUP_SIZE,
            )
        if output_gate_ptr is not None:
            normalized_output = normalized_output.to(output_ptr.dtype.element_ty)
            output_gate = tl.load(
                output_gate_ptr
                + row * stride_output_gate_row
                + (first_head + head_offsets[:, None]) * stride_output_gate_head
                + dim_offsets[None, :],
                mask=output_mask,
                other=0.0,
            ).to(tl.float32)
            normalized_output = normalized_output.to(tl.float32) * tl.sigmoid(
                output_gate
            )
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1e-20)),
            -float("inf"),
        )
        tl.store(
            partial_output_ptr
            + (
                (split_id * num_rows + row) * NUM_QUERY_HEADS
                + first_head
                + head_offsets[:, None]
            )
            * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr
            + (split_id * num_rows + row) * NUM_QUERY_HEADS
            + first_head
            + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )


@triton.jit(do_not_specialize=["num_rows"])
def _int8_merge_kernel(
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    final_lse_ptr,
    output_gate_ptr,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    v_scale,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    KV_E4M3: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    head = tl.program_id(1)
    split_offsets = tl.arange(0, BLOCK_SPLITS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    split_mask = split_offsets < NUM_SPLITS
    lse = tl.load(
        partial_lse_ptr + (split_offsets * num_rows + row) * NUM_QUERY_HEADS + head,
        mask=split_mask,
        other=-float("inf"),
    )
    lse_max = tl.max(lse, axis=0)
    has_values = ((lse_max > -float("inf")) | (lse_max != lse_max)).to(tl.int1)
    shifted = tl.where(
        split_mask, tl.where(has_values, lse - lse_max, -float("inf")), -float("inf")
    )
    weights = tl.math.exp2(shifted)
    denominator = tl.sum(weights, axis=0)
    if final_lse_ptr is not None:
        merged_lse = tl.where(
            has_values,
            lse_max + tl.math.log2(tl.maximum(denominator, 1.0e-20)),
            -float("inf"),
        )
        tl.store(final_lse_ptr + row * NUM_QUERY_HEADS + head, merged_lse)
    partial_output = tl.load(
        partial_output_ptr
        + ((split_offsets[:, None] * num_rows + row) * NUM_QUERY_HEADS + head)
        * HEAD_DIM
        + dim_offsets[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    merged = tl.sum(partial_output * weights[:, None], axis=0)
    merged = tl.where(
        (denominator > 0) | (denominator != denominator), merged / denominator, 0.0
    )
    if KV_E4M3:
        # Apply the V scale once after combining all independently normalized
        # splits. Scaling partials earlier would repeat this work per split.
        merged *= v_scale
    if output_gate_ptr is not None:
        merged = merged.to(output_ptr.dtype.element_ty)
        output_gate = tl.load(
            output_gate_ptr
            + row * stride_output_gate_row
            + head * stride_output_gate_head
            + dim_offsets
        ).to(tl.float32)
        merged = merged.to(tl.float32) * tl.sigmoid(output_gate)
    tl.store(
        output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets,
        merged,
    )


def require_row_scaled_page4_abi() -> None:
    """Require the Flash-V100 page4 ABI for both per-vector KV payloads."""
    from flash_attn_v100.flash_attn_interface import flash_attn_v100_cuda as native

    if native.int8_page4_abi_version() != 2:
        raise RuntimeError(
            "Per-vector QSA KV requires Flash-V100 page4 ABI v2; rebuild the wheel"
        )


def validate_planes(q, k, v, sk, sv, codec=INT8):
    if not codec.stores(k, v) or k.shape != v.shape:
        raise ValueError(f"{codec.name} reader requires matching K/V payloads")
    if q.ndim != 3 or k.ndim != 4 or q.shape[2] != k.shape[3]:
        raise ValueError("INT8 reader Q/K/V shape mismatch")
    query_dtypes = (
        (torch.float16, torch.bfloat16)
        if codec is FP8_E4M3_PER_TOKEN_HEAD
        else (torch.float16,)
    )
    if q.shape[1] % k.shape[2] or q.dtype not in query_dtypes:
        raise ValueError("INT8 reader requires FP16 grouped-query heads")
    for plane in (sk, sv):
        if (
            plane is None
            or plane.dtype != torch.float32
            or plane.shape != k.shape[:3]
            or plane.device != k.device
        ):
            raise ValueError(
                "INT8 reader requires explicit FP32 token/head scale planes"
            )
    if q.device != k.device or k.device != v.device:
        raise ValueError("INT8 reader device mismatch")
    return KVPageMapping.bind_payload(k, v, 4)


def triton_attention(
    q,
    k,
    v,
    indices,
    table,
    requests,
    out,
    sk,
    sv,
    lse=None,
    gate=None,
    *,
    dense=False,
    positions=None,
    seq_lens=None,
    max_seq_len=0,
    causal=True,
    softmax_scale=None,
    codec=INT8,
    compacted_indices=False,
    window=(-1, 0),
):
    """FP32 late-scale reference/fallback; never expands the KV cache to Half."""
    validate_planes(q, k, v, sk, sv, codec)
    rows, heads, dim = q.shape
    width = max_seq_len if dense else indices.shape[1]
    group = heads // k.shape[2]
    if dense:
        block_n = 32
        tiles = triton.cdiv(width, block_n)
        # The kernel reads its range from the metadata. Constants that follow
        # the sequence length would compile one kernel per length.
        splits = 1 << (min(32, max(1, tiles)).bit_length() - 1)
        width = tiles = 0
        warps = 4
    else:
        from .qsa import _qsa_sparse_launch_profile

        # Match scalar E4M3 union/prefill: sufficiently many row/head
        # programs need no split-K workspace, regardless of prompt length.
        block_n, target_splits, warps = _qsa_sparse_launch_profile(
            rows * k.shape[2],
            triton.next_power_of_2(group),
            not current_platform.has_device_capability(80),
        )
        tiles = triton.cdiv(width, block_n)
        splits = min(1 << (tiles.bit_length() - 1), target_splits)
    if splits == 1 and not dense:
        partial = partial_lse = out
    else:
        partial = torch.empty((splits, *q.shape), device=q.device, dtype=torch.float32)
        partial_lse = torch.empty(
            (splits, rows, heads), device=q.device, dtype=torch.float32
        )
    # The legacy kernel's scale is fixed by D; adjust it explicitly for dense users.
    scale_ratio = (softmax_scale * dim**0.5) if softmax_scale is not None else 1.0
    _int8_sparse_kernel[(rows, k.shape[2], splits)](
        q,
        k,
        v,
        indices,
        table,
        requests,
        partial,
        partial_lse,
        out,
        lse,
        gate,
        q.stride(0),
        q.stride(1),
        *k.stride()[:3],
        *v.stride()[:3],
        indices.stride(0),
        table.stride(0),
        out.stride(0),
        out.stride(1),
        gate.stride(0) if gate is not None else 0,
        gate.stride(1) if gate is not None else 0,
        rows,
        k.shape[0],
        table.shape[0],
        scale_ratio,
        1.0,
        TOPK=width,
        PAGE_SIZE=k.shape[1],
        PAGE_TABLE_WIDTH=table.shape[1],
        GROUP_SIZE=group,
        HEAD_DIM=dim,
        NUM_QUERY_HEADS=heads,
        NUM_SPLITS=splits,
        NUM_TILES=tiles,
        BLOCK_M=max(16, triton.next_power_of_2(group)),
        BLOCK_N=block_n,
        KV_E4M3=codec is FP8_E4M3_PER_TOKEN_HEAD,
        K_SCALES=sk,
        V_SCALES=sv,
        KS_BLOCK=sk.stride(0),
        KS_TOKEN=sk.stride(1),
        KS_HEAD=sk.stride(2),
        VS_BLOCK=sv.stride(0),
        VS_TOKEN=sv.stride(1),
        VS_HEAD=sv.stride(2),
        DENSE=dense,
        POSITIONS=positions,
        SEQLENS=seq_lens,
        CAUSAL=causal,
        SKIP_EMPTY_SPLITS=(
            compacted_indices
            and rows <= 48
            and current_platform.is_device_capability(70)
        ),
        WINDOW_LEFT=window[0],
        WINDOW_RIGHT=window[1],
        num_warps=warps,
    )
    if splits == 1:
        return out
    _int8_merge_kernel[(rows, heads)](
        partial,
        partial_lse,
        out,
        lse,
        gate,
        out.stride(0),
        out.stride(1),
        gate.stride(0) if gate is not None else 0,
        gate.stride(1) if gate is not None else 0,
        rows,
        1.0,
        HEAD_DIM=dim,
        NUM_QUERY_HEADS=heads,
        NUM_SPLITS=splits,
        BLOCK_SPLITS=triton.next_power_of_2(splits),
        KV_E4M3=False,
        num_warps=4,
    )
    return out


def native_decode(
    q, k, v, indices, table, requests, positions, seq_lens, out, sk, sv, *, codec=INT8
):
    from flash_attn_v100.flash_attn_interface import flash_attn_v100_cuda as native

    from .qsa import _qsa_xqa_page4_block_table, _qsa_xqa_page4_workspace

    mapping = validate_planes(q, k, v, sk, sv, codec)
    pages, lengths = _qsa_xqa_page4_block_table(
        indices,
        table,
        requests,
        positions,
        seq_lens,
        k.shape[0],
        mapping.owner_tokens,
        mapping.owner_page_span,
    )
    parts = triton.cdiv(2051, 256)
    partial, maxima, sums, active = _qsa_xqa_page4_workspace(q, parts, torch.float32)
    native.decode_int8_page4_fwd(
        q.contiguous(),
        k,
        v,
        out,
        pages,
        lengths,
        partial,
        maxima,
        sums,
        active,
        sk,
        sv,
        mapping.owner_page_span,
        q.shape[2] ** -0.5,
    )
    return out


def _grouped_buffers(q, padded, out_dtype):
    """native_grouped's per-stream scratch and plan workspace for ``q``."""
    from .qsa import _qsa_grouped_page4_scratch, _qsa_grouped_page4_workspace

    slice_query, slice_out = _qsa_grouped_page4_scratch(q, padded, out_dtype)
    return slice_query, slice_out, *_qsa_grouped_page4_workspace(slice_query)


def _reserve_native_grouped(rows, heads, out_dtype, device):
    """Create the current stream's native_grouped buffers for ``rows`` query
    rows of ``heads`` heads (a stride-0 query: nothing is read)."""
    q = torch.empty((), dtype=torch.float16, device=device).expand(rows, heads, 256)
    _grouped_buffers(q, triton.cdiv(rows, 8) * 8, out_dtype)


def native_grouped(
    q,
    k,
    v,
    indices,
    table,
    requests,
    positions,
    seq_lens,
    out,
    sk,
    sv,
    lse=None,
    *,
    codec=INT8,
):
    from flash_attn_v100.flash_attn_interface import flash_attn_v100_cuda as native

    mapping = validate_planes(q, k, v, sk, sv, codec)
    rows = q.shape[0]
    padded = triton.cdiv(rows, 8) * 8
    slice_query, slice_out, pages, masks, lengths, slice_lse = _grouped_buffers(
        q, padded, out.dtype
    )
    if padded != rows:
        slice_query[rows:].zero_()
        ip = indices.new_empty((padded, indices.shape[1]))
        ip[rows:].fill_(-1)
        ip[:rows].copy_(indices)
        rp = requests.new_empty((padded,))
        rp[rows:].fill_(-1)
        rp[:rows].copy_(requests)
        pp = positions.new_empty((padded,))
        pp[rows:].fill_(-1)
        pp[:rows].copy_(positions)
    else:
        ip, rp, pp = indices, requests, positions
    native.grouped_sparse_page4_plan_fwd(
        ip,
        table,
        rp,
        pp,
        seq_lens,
        pages,
        masks,
        lengths,
        mapping.owner_tokens,
        mapping.owner_page_span,
        k.shape[0],
    )
    heads_per_slice = slice_query.shape[1]
    for head in range(0, q.shape[1], heads_per_slice):
        head_slice = slice(head, head + heads_per_slice)
        head_query = q[:, head_slice]
        if padded != rows or not head_query.is_contiguous():
            slice_query[:rows].copy_(head_query)
            head_query = slice_query
        native.grouped_sparse_int8_page4_fwd(
            head_query,
            k,
            v,
            slice_out,
            pages,
            masks,
            lengths,
            slice_lse,
            sk,
            sv,
            mapping.owner_page_span,
            q.shape[2] ** -0.5,
        )
        out[:, head_slice].copy_(slice_out[:rows])
        if lse is not None:
            sl = slice_lse[:rows]
            lse[:, head_slice].copy_(
                (sl * math.log2(math.e)).masked_fill(sl <= -1e29, -math.inf)
            )
    return out


def _fold_h8(heads, rows, codec, prefill):
    """Whether sparse_attention reads H8 as twice the rows of H4."""
    from .qsa import _SM70_QSA_GROUPED_PAGE4_QUERIES

    return (
        heads == 8
        and codec is INT8
        and 2 * rows >= _SM70_QSA_GROUPED_PAGE4_QUERIES
        and prefill
    )


def _grouped_heads(heads, codec, fold_h8):
    return heads % 6 == 0 or (heads == 4 and codec is INT8) or fold_h8


def _grouped_route(heads):
    """Whether a batch too large to decode takes native_grouped."""
    from .qsa import _SM70_QSA_GROUPED_PAGE4

    return heads not in (4, 8) or _SM70_QSA_GROUPED_PAGE4


def reserve_sparse_attention(rows, heads, out_dtype, device, *, codec=INT8):
    """Create the current stream's buffers sparse_attention's native route
    reads for a prefill batch of up to ``rows`` query rows. Without the
    prefill flag it reads a subset: the same, except nothing for H8."""
    fold = _fold_h8(heads, rows, codec, True)
    if _grouped_heads(heads, codec, fold) and _grouped_route(heads):
        _reserve_native_grouped(
            2 * rows if fold else rows, 4 if fold else heads, out_dtype, device
        )


def sparse_attention(
    q,
    k,
    v,
    indices,
    table,
    requests,
    out,
    gate,
    positions,
    seq_lens,
    sk,
    sv,
    lse=None,
    *,
    codec=INT8,
    compacted_indices=False,
    single_row_requests=False,
):
    """``single_row_requests``: every request has one query row (a decode step
    without speculative tokens); four- and six-head batches then take the
    decode reader at any row count."""
    from .qsa import (
        _SM70_QSA_XQA_PAGE4,
        _qsa_is_page4_prefill,
        _qsa_output_gate,
        _qsa_page4_h8_pseudo_rows,
    )

    if out is None:
        out = torch.empty_like(q)
    if q.shape[0] == 0:
        return out
    heads = q.shape[1]
    fold_h8 = _fold_h8(heads, q.shape[0], codec, _qsa_is_page4_prefill())
    native_shape = (
        q.dtype == torch.float16
        and _grouped_heads(heads, codec, fold_h8)
        and q.shape[2] == 256
        and indices.shape[1] == 2051
        and k.shape[2:] == (1, 256)
        and positions is not None
        and seq_lens is not None
    )
    if native_shape and lse is None:
        use_decode = heads in (4, 6) and (
            q.shape[0] < 8
            or single_row_requests
            or get_forward_context().additional_kwargs.get("sm70_qsa_draft_decode")
        )
        if use_decode:
            use_native = heads == 6 or _SM70_QSA_XQA_PAGE4
        else:
            use_native = _grouped_route(heads) and not (
                get_forward_context().additional_kwargs.get("qsa_reuses_mtp_selection")
            )
        if use_native:
            read = native_decode if use_decode else native_grouped
            if fold_h8:
                q_read, indices, requests, positions, out_read = (
                    _qsa_page4_h8_pseudo_rows(q, indices, requests, positions, out)
                )
            else:
                q_read, out_read = q, out
            read(
                q_read,
                k,
                v,
                indices,
                table,
                requests,
                positions,
                seq_lens,
                out_read,
                sk,
                sv,
                codec=codec,
            )
            if gate is not None:
                _qsa_output_gate(out, gate.view_as(q))
            return out
    return triton_attention(
        q,
        k,
        v,
        indices,
        table,
        requests,
        out,
        sk,
        sv,
        lse,
        gate.view_as(q) if gate is not None else None,
        codec=codec,
        compacted_indices=compacted_indices,
    )


def native_rows(q, k, v, sk, sv, indices, table, requests, out, lse):
    importlib.import_module("vllm._sm70_qsa_device_C")
    ops = torch.ops.vllm_sm70_qsa_device
    op = ops.rows_int8_planar_h8 if q.shape[1] == 8 else ops.rows_int8_planar
    op(q, k, v, sk, sv, indices, table, requests, out, lse)


def _rows_reader(codec):
    """Whether dcp_grouped reads a prefill batch outside a CUDA graph capture
    with native_rows (INT8 on SM70); other batches take native_grouped."""
    return codec is INT8 and current_platform.is_device_capability(70)


def reserve_dcp_grouped(rows, heads, out_dtype, device, *, codec, unflagged_rows):
    """Create the current stream's buffers dcp_grouped reads for a batch of
    up to ``rows`` query rows. With the rows reader, only a batch without the
    prefill flag or inside a capture takes native_grouped: at most
    ``unflagged_rows`` rows (the largest decode step or captured size)."""
    if _rows_reader(codec):
        rows = min(rows, unflagged_rows)
    grouped = _dcp_grouped_rows(rows, heads)
    if grouped:
        _reserve_native_grouped(grouped, heads, out_dtype, device)


def _dcp_grouped_rows(rows, heads):
    """The rows dcp_grouped reads through native_grouped when it does not
    take the rows reader (0: none)."""
    from .qsa import _SM70_QSA_DCP_GROUPED_PAGE4_MIN_ROWS

    if rows < _SM70_QSA_DCP_GROUPED_PAGE4_MIN_ROWS or heads not in (6, 12):
        return 0
    return rows // 8 * 8


def dcp_grouped(
    q, k, v, indices, table, requests, out, lse, sk, sv, *, codec=INT8, local_width=None
):
    """Row-scaled DCP uses the same owner mapping on each rank."""
    from .qsa import _SM70_QSA_DCP_GROUPED_PAGE4_MIN_ROWS

    # Like the scalar E4M3 route, decode-sized batches stay on the Triton
    # split-K path; the grouped route only pays off for large prefill batches.
    rows = q.shape[0]
    if q.dtype != torch.float16 or rows < _SM70_QSA_DCP_GROUPED_PAGE4_MIN_ROWS:
        return 0
    heads = q.shape[1]
    if heads not in (6, 8, 12) or indices.shape[1] != 2051:
        return 0
    use_rows = (
        _rows_reader(codec)
        and not torch.cuda.is_current_stream_capturing()
        and is_forward_context_available()
        and get_forward_context().additional_kwargs.get("qsa_has_prefill", False)
    )
    if use_rows:
        native_rows(
            q,
            k,
            v,
            sk,
            sv,
            indices[:, :local_width],
            table,
            requests,
            out,
            lse,
        )
        return rows
    rows = _dcp_grouped_rows(rows, heads)
    if not rows:
        return 0
    capacity = table.shape[1] * k.shape[1]
    positions = torch.full((rows,), capacity - 1, device=q.device, dtype=torch.int64)
    lengths = torch.full(
        (table.shape[0],), capacity, device=q.device, dtype=torch.int32
    )
    native_grouped(
        q[:rows],
        k,
        v,
        indices[:rows],
        table,
        requests[:rows],
        positions,
        lengths,
        out[:rows],
        sk,
        sv,
        lse[:rows],
        codec=codec,
    )
    return rows
