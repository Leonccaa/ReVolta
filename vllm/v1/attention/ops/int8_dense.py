# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Explicit late-scale planar INT8 dense fallback for Flash-V100 draft KV."""

from itertools import pairwise

import torch

from vllm.models.qwen4_exp.nvidia.ops.qsa_int8 import triton_attention
from vllm.triton_utils import tl, triton
from vllm.v1.attention.kv_cache_view import KVCacheView
from vllm.v1.attention.kv_codecs import INT8
from vllm.v1.attention.ops.native_d128 import prefill_d128


@triton.jit
def _dense_rows(starts, lengths, requests, positions, rows, BLOCK: tl.constexpr):
    request = tl.program_id(0)
    lane = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    start = tl.load(starts + request)
    end = tl.load(starts + request + 1)
    length = tl.load(lengths + request)
    valid = (start + lane < end) & (start + lane < rows)
    tl.store(requests + start + lane, request, valid)
    tl.store(positions + start + lane, length - (end - start) + lane, valid)


def forward_int8_dense(
    impl, query, kv_cache, metadata, output, output_scale=None, output_block_scale=None
):
    from vllm.logger import init_logger
    from vllm.v1.attention.backend import AttentionType

    if (
        impl.attn_type != AttentionType.DECODER
        or impl.alibi_slopes is not None
        or impl.logits_soft_cap
        or impl.sinks is not None
        or output_scale is not None
        or output_block_scale is not None
    ):
        raise NotImplementedError("Flash-V100 planar INT8 dense feature is unsupported")
    init_logger(__name__).info_once(
        "FLASH_ATTN_V100 INT8 dense/draft uses the explicit Triton late-scale route."
    )
    if output is None:
        output = torch.empty_like(query)
    if metadata is None:
        return output.zero_()
    rows = metadata.num_actual_tokens
    output.zero_()
    if not rows:
        return output
    view = KVCacheView.bind(kv_cache, INT8, impl.head_size)
    requests = torch.full((rows,), -1, dtype=torch.int32, device=query.device)
    positions = torch.full((rows,), -1, dtype=torch.int64, device=query.device)
    _dense_rows[
        (metadata.query_start_loc.numel() - 1, triton.cdiv(metadata.max_query_len, 256))
    ](
        metadata.query_start_loc,
        metadata.seq_lens,
        requests,
        positions,
        rows,
        BLOCK=256,
    )
    # The dense specialization does not dereference this placeholder.
    dummy_indices = requests[:, None]
    window = impl._flash_v100_window_size(metadata.causal)
    # Bound FP32 partials during long draft prefill; no full-cache Half bridge.
    splits = min(32, max(1, triton.cdiv(metadata.max_seq_len, 32)))
    rows_per_chunk = max(
        1, (64 * 1024**2) // (splits * query.shape[1] * query.shape[2] * 4)
    )
    # The native kernel takes the requests it can; the rows between go below.
    rest, done = [], 0
    if metadata.causal and impl.head_size == 128:
        offsets = metadata.query_start_loc_cpu.tolist()
        for i, (first, last) in enumerate(pairwise(offsets)):
            native = prefill_d128(
                query[first:last],
                view.key,
                view.value,
                metadata,
                i,
                window=window,
                scale=impl.scale,
                k_scales=view.key_scale,
                v_scales=view.value_scale,
            )
            if native is not None:
                output[first:last] = native
                rest.append((done, first))
                done = last
    rest.append((done, rows))
    for start, end in (
        (start, min(last, start + rows_per_chunk))
        for first, last in rest
        for start in range(first, last, rows_per_chunk)
    ):
        triton_attention(
            query[start:end],
            view.key,
            view.value,
            dummy_indices[start:end],
            metadata.block_table,
            requests[start:end],
            output[start:end],
            view.key_scale,
            view.value_scale,
            dense=True,
            positions=positions[start:end],
            seq_lens=metadata.seq_lens,
            max_seq_len=metadata.max_seq_len,
            causal=metadata.causal,
            softmax_scale=impl.scale,
            window=window,
        )
    return output


def write_int8_dense(impl, layer, key, value, kv_cache, slots):
    from vllm import _custom_ops as ops

    view = KVCacheView.bind(kv_cache, INT8, impl.head_size)
    ops.reshape_and_cache_flash(
        key,
        value,
        view.key,
        view.value,
        slots,
        "int8",
        layer._k_scale,
        layer._v_scale,
        **view.scale_kwargs,
    )
