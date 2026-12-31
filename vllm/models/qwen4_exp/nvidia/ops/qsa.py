# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels for the Qwen4Exp weight-free QSA path."""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from itertools import pairwise
from typing import Any

import regex as re
import torch
import torch.nn.functional as F

import vllm._custom_ops as ops
import vllm.envs as envs
from vllm.compilation.sm70_decode_graph import is_sm70_decode_graph_compiling
from vllm.config.kernel import Sm70QsaTuningConfig
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.models.deepseek_v4.common.ops.fp8_software import (
    fp8_e4m3fn_bits_to_fp32_bitcast as fp8_e4m3fn_bits_to_fp32,
)
from vllm.models.qwen4_exp.common.qsa_cache import QSA_PREFILL_MIN_ROWS_PER_OWNER
from vllm.models.qwen4_exp.config import QSA_INDEX_DCP_SHARD_TOPK
from vllm.models.qwen4_exp.nvidia.ops.sm70_qsa_tuning import sm70_qsa_tuning
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.v1.attention.kv_cache_view import KVCacheView
from vllm.v1.attention.kv_codecs import (
    FP8_E4M3_PER_TOKEN_HEAD,
    FP16,
    INT8,
    resolve_kv_codec,
)

from .qsa_index_codec import load_index_int8_scale, store_index_int8_row
from .qsa_request_segments import (
    qsa_mqa_request_segments_paged,
    request_segments_unsupported,
)

logger = init_logger(__name__)

QSA_GPU_HISTORY_MAX_ROWS = 64
QSA_GPU_HISTORY_MAX_WIDTH = 4096
QSA_PREFILL_PAGE4_MAX_PAGES = 8192

_LOGITS_WORKSPACE_BYTES = 128 * 1024 * 1024
_TOPK_WORKSPACE_BYTES = 1024 * 1024
_SM70_QSA_TOPK_LIBRARY = os.getenv("VLLM_SM70_QSA_TOPK_LIBRARY")
if _SM70_QSA_TOPK_LIBRARY is not None:
    torch.ops.load_library(_SM70_QSA_TOPK_LIBRARY)
    _topk_version = getattr(
        torch.ops._C_qsa_sm70, "decode_specialization_version", None
    )
    if _topk_version is not None:
        logger.info(
            "SM70 QSA source-overlay decode specialization version %d.", _topk_version()
        )

if hasattr(torch.ops._C_qsa_sm70, "qsa_lexicographic_topk"):

    @torch.library.register_fake("_C_qsa_sm70::qsa_lexicographic_topk")
    def _qsa_lexicographic_topk_sidecar_fake(
        logits: torch.Tensor,
        lengths: torch.Tensor,
        output: torch.Tensor,
        topk: int,
    ) -> None:
        del logits, lengths, output, topk
        return None


_SM70_INDEXER_CUBLAS = os.getenv("VLLM_SM70_QSA_INDEXER_CUBLAS", "1") == "1"
_SM70_QSA_MTP_TOPK = envs.VLLM_SM70_QSA_MTP_TOPK
# Lower the single-request cuBLAS row floor for short warm appends to 128
# rows (1Cat #1601). Set the flag to 0 to restore the original routing.
# Near-tied blocks may differ from paged; the score-work gate is unchanged.
_SM70_QSA_SHORT_APPEND = envs.VLLM_SM70_QSA_SHORT_APPEND
_SM70_QSA_SHORT_APPEND_MIN_ROWS = 128
_SM70_QSA_SHORT_APPEND_MIN_COLUMNS = 4096
_SM70_QSA_XQA_PAGE4 = os.getenv("VLLM_SM70_QSA_XQA_PAGE4", "1") == "1"
_SM70_QSA_XQA_PAGE4_PARTITION = 1024
_SM70_QSA_XQA_PAGE4_PAGES = 513
_SM70_QSA_XQA_PAGE4_MARKER = 1 << 30
_SM70_QSA_GROUPED_PAGE4 = os.getenv("VLLM_SM70_QSA_GROUPED_PAGE4", "1") == "1"
_SM70_QSA_GROUPED_PAD_FIX = os.getenv("VLLM_SM70_QSA_GROUPED_PAD_FIX", "1") == "1"
_SM70_QSA_GROUPED_PAGE4_QUERIES = 8
# DCP-local attention: the grouped route costs a near-constant 1-2 ms up to
# about 512 rows on V100 and overtakes the Triton LSE route at 128-256 rows.
_SM70_QSA_DCP_GROUPED_PAGE4_MIN_ROWS = 256
_SM70_QSA_GROUPED_PAGE4_OUTPUT_PAGES = (
    _SM70_QSA_XQA_PAGE4_PAGES * _SM70_QSA_GROUPED_PAGE4_QUERIES + 56
)
_SM70_QSA_XQA_PAGE4_WORKSPACES: dict[
    tuple[int, int, int, int, int, torch.dtype],
    tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
] = {}
_SM70_QSA_GROUPED_PAGE4_SCRATCH: dict[
    tuple[torch.device, int, torch.dtype, int], tuple[torch.Tensor, torch.Tensor]
] = {}
_SM70_QSA_GROUPED_PAGE4_WORKSPACES: dict[
    tuple[int, int, int],
    tuple[
        int,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ],
] = {}
_SM70_QSA_GROUPED_PAGE4_ABI_CACHE: tuple[object, int] | None = None


def _qsa_grouped_page4_abi_version(flash_attn_v100_cuda) -> int:
    """Return the grouped-page4 ABI without probing it on the hot path.

    New Flash-V100 builds expose an explicit version. Wheels predating that
    capability query are recognized conservatively from pybind's generated
    signature: ABI v1 has arguments 0..8, while ABI v2 has arguments 0..11.
    An unknown binding is treated as unsupported instead of risking a server
    crash on the first large prefill.
    """
    global _SM70_QSA_GROUPED_PAGE4_ABI_CACHE
    cached = _SM70_QSA_GROUPED_PAGE4_ABI_CACHE
    if cached is not None and cached[0] is flash_attn_v100_cuda:
        return cached[1]

    version = 0
    capability = getattr(flash_attn_v100_cuda, "grouped_sparse_page4_abi_version", None)
    if callable(capability):
        try:
            version = int(capability())
        except (RuntimeError, TypeError, ValueError):
            version = 0
    else:
        binding = getattr(flash_attn_v100_cuda, "grouped_sparse_page4_fwd", None)
        doc = getattr(binding, "__doc__", "") or ""
        argument_ids = [int(match) for match in re.findall(r"\barg(\d+):", doc)]
        if argument_ids:
            highest_argument = max(argument_ids)
            if highest_argument >= 11:
                version = 2
            elif highest_argument >= 8:
                version = 1

    _SM70_QSA_GROUPED_PAGE4_ABI_CACHE = (flash_attn_v100_cuda, version)
    return version


def _qsa_grouped_page4_supported(
    flash_attn_v100_cuda,
    kv_cache_dtype: str,
) -> bool:
    if resolve_kv_codec(kv_cache_dtype) in (INT8, FP8_E4M3_PER_TOKEN_HEAD):
        capability = getattr(flash_attn_v100_cuda, "int8_page4_abi_version", None)
        return (
            callable(capability)
            and capability() == 2
            and callable(
                getattr(flash_attn_v100_cuda, "grouped_sparse_int8_page4_fwd", None)
            )
            and callable(
                getattr(flash_attn_v100_cuda, "grouped_sparse_page4_plan_fwd", None)
            )
        )
    forward = getattr(flash_attn_v100_cuda, "grouped_sparse_page4_fwd", None)
    planner = getattr(flash_attn_v100_cuda, "grouped_sparse_page4_plan_fwd", None)
    if not callable(forward) or not callable(planner):
        return False
    abi_version = _qsa_grouped_page4_abi_version(flash_attn_v100_cuda)
    return abi_version >= 2 or (
        abi_version == 1 and kv_cache_dtype in ("auto", "float16")
    )


@triton.jit(
    do_not_specialize=["num_requests", "num_rows", "num_columns", "stride_logits_row"],
    do_not_specialize_on_alignment=[
        "token_to_req_ptr",
        "query_positions_ptr",
        "sequence_lengths_ptr",
    ],
)
def _qsa_mqa_paged_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    token_to_req_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_table_req,
    stride_table_page,
    stride_logits_row,
    num_rows,
    num_columns,
    num_pages,
    num_requests,
    score_divisor,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    TILES_PER_PROG: tl.constexpr,
    STAGES: tl.constexpr,
    MAX_N: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    ORDERED_HEAD_SUM: tl.constexpr = False,
    INDEX_DCP_WORLD: tl.constexpr = 1,
    INDEX_DCP_RANK: tl.constexpr = 0,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    heads = tl.arange(0, MAX_N)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_position = tl.load(query_positions_ptr + row)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request,
        mask=(request >= 0) & (request < num_requests),
        other=0,
    )
    visible = tl.minimum(
        (query_position + 1) // COMPRESS_RATIO,
        sequence_length // COMPRESS_RATIO,
    )
    if INDEX_DCP_WORLD > 1:
        # A DCP-sharded indexer owns groups g % W == rank at columns g // W, so
        # the visible prefix of global groups maps to this local prefix.
        visible = (
            tl.maximum(visible, 0) + INDEX_DCP_WORLD - 1 - INDEX_DCP_RANK
        ) // INDEX_DCP_WORLD
    if tl.program_id(1) == 0:
        tl.store(visible_blocks_ptr + row, visible)
    tile_start = tl.program_id(1) * TILES_PER_PROG
    # Top-k is bounded by visible_blocks, so columns beyond it need no value.
    if tile_start * BLOCK_N >= visible:
        return
    tile_end = tl.minimum(tile_start + TILES_PER_PROG, tl.cdiv(visible, BLOCK_N))
    tile_end = tl.minimum(tile_end, tl.cdiv(num_columns, BLOCK_N))

    # Pad the small head axis to a tensor-core-compatible N dimension.
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + heads[None, :] * stride_q_head
        + dims[:, None] * stride_q_dim,
        mask=(heads[None, :] < NUM_HEADS) & (dims[:, None] < HEAD_DIM),
        other=0.0,
    )
    column_offsets = tl.arange(0, BLOCK_N)
    for tile in tl.range(tile_start, tile_end, num_stages=STAGES):
        columns = tile * BLOCK_N + column_offsets
        live = columns < visible
        logical_page = tl.minimum(columns // PAGE_SIZE, PAGE_TABLE_WIDTH - 1)
        page_offset = columns % PAGE_SIZE
        physical_page = tl.load(
            page_table_ptr
            + safe_request * stride_table_req
            + logical_page * stride_table_page,
            mask=live,
            other=-1,
        )
        page_valid = live & (physical_page >= 0) & (physical_page < num_pages)
        # physical_page * block stride can overflow int32 for large caches.
        safe_physical_page = tl.maximum(physical_page, 0).to(tl.int64)
        key_rows = (
            k_cache_ptr
            + safe_physical_page * stride_cache_block
            + page_offset * stride_cache_token
        )
        if k_cache_ptr.dtype.element_ty == tl.int8:
            # Row alignment for the trailing FP32 scale also lets Triton
            # vectorize the byte loads before dequantization.
            key_rows = tl.multiple_of(key_rows, 4)
        keys = tl.load(
            key_rows[:, None] + dims[None, :] * stride_cache_dim,
            mask=page_valid[:, None] & (dims[None, :] < HEAD_DIM),
            other=0.0,
            eviction_policy="evict_first",
        )
        if k_cache_ptr.dtype.element_ty == tl.int8:
            scale = load_index_int8_scale(key_rows, page_valid)
            keys = (keys.to(tl.float32) * scale[:, None]).to(query.dtype)
        scores = tl.dot(keys, query, out_dtype=tl.float32)
        scores = tl.where(heads[None, :] < NUM_HEADS, tl.maximum(scores, 0.0), 0.0)
        if ORDERED_HEAD_SUM:
            # The SM70 64-column reference sums the four live heads from
            # left to right. A narrower tile otherwise changes that tree.
            # Benchmark-only: exact but slower; runtime keeps the default.
            tl.static_assert(NUM_HEADS == 4)
            h0 = tl.gather(scores, tl.full((BLOCK_N, 1), 0, tl.int32), 1).reshape(
                (BLOCK_N,)
            )
            h1 = tl.gather(scores, tl.full((BLOCK_N, 1), 1, tl.int32), 1).reshape(
                (BLOCK_N,)
            )
            h2 = tl.gather(scores, tl.full((BLOCK_N, 1), 2, tl.int32), 1).reshape(
                (BLOCK_N,)
            )
            h3 = tl.gather(scores, tl.full((BLOCK_N, 1), 3, tl.int32), 1).reshape(
                (BLOCK_N,)
            )
            score = ((h0 + h1) + h2) + h3
        else:
            score = tl.sum(scores, axis=1)
        score = score / score_divisor
        tl.store(
            logits_ptr + row * stride_logits_row + columns,
            tl.where(page_valid, score, -float("inf")),
            mask=live & (columns < num_columns),
        )


@triton.jit(
    do_not_specialize=["rows", "num_requests"],
    do_not_specialize_on_alignment=["query_positions_ptr", "sequence_lengths_ptr"],
)
def _qsa_visible_blocks_kernel(
    token_to_req_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    visible_blocks_ptr,
    rows,
    num_requests,
    COMPRESS_RATIO: tl.constexpr,
    INDEX_DCP_WORLD: tl.constexpr = 1,
    INDEX_DCP_RANK: tl.constexpr = 0,
) -> None:
    row = tl.program_id(0)
    request = tl.load(token_to_req_ptr + row, mask=row < rows, other=-1)
    valid_request = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_position = tl.load(query_positions_ptr + row, mask=row < rows, other=-1)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request,
        mask=(row < rows) & valid_request,
        other=0,
    )
    visible = tl.minimum(
        (query_position + 1) // COMPRESS_RATIO,
        sequence_length // COMPRESS_RATIO,
    )
    if INDEX_DCP_WORLD > 1:
        # A DCP-sharded indexer owns groups g % W == rank at columns g // W, so
        # the visible prefix of global groups maps to this local prefix.
        visible = (
            tl.maximum(visible, 0) + INDEX_DCP_WORLD - 1 - INDEX_DCP_RANK
        ) // INDEX_DCP_WORLD
    tl.store(
        visible_blocks_ptr + row,
        tl.where(valid_request, tl.maximum(visible, 0), 0),
        mask=row < rows,
    )


@triton.jit(do_not_specialize=["columns", "column_start"])
def _qsa_gather_single_request_keys_kernel(
    cache_ptr,
    page_table_ptr,
    keys_ptr,
    valid_ptr,
    stride_cache_page,
    stride_cache_token,
    stride_cache_dim,
    stride_table_page,
    stride_keys_row,
    columns,
    num_pages,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    column_start=0,
) -> None:
    column = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    absolute_column = column_start + column
    logical_page = absolute_column // PAGE_SIZE
    page_offset = absolute_column % PAGE_SIZE
    physical_page = tl.load(
        page_table_ptr + logical_page * stride_table_page,
        mask=(column < columns) & (logical_page < PAGE_TABLE_WIDTH),
        other=-1,
    )
    valid = (column < columns) & (physical_page >= 0) & (physical_page < num_pages)
    safe_page = tl.maximum(physical_page, 0).to(tl.int64)
    key_row = (
        cache_ptr + safe_page * stride_cache_page + page_offset * stride_cache_token
    )
    key = tl.load(
        key_row + dims * stride_cache_dim,
        mask=valid & (dims < HEAD_DIM),
        other=0.0,
    )
    if cache_ptr.dtype.element_ty == tl.int8:
        scale = load_index_int8_scale(key_row, valid)
        key = (key.to(tl.float32) * scale).to(tl.float16)
    tl.store(
        keys_ptr + column * stride_keys_row + dims,
        key,
        mask=(column < columns) & (dims < HEAD_DIM),
    )
    tl.store(valid_ptr + column, valid, mask=column < columns)


@triton.jit(
    do_not_specialize=["width", "stride_score_row", "stride_logits_row"],
    do_not_specialize_on_alignment=["visible_ptr"],
)
def _qsa_relu_headsum_visible_kernel(
    score_ptr,
    visible_ptr,
    key_valid_ptr,
    logits_ptr,
    stride_score_row,
    stride_score_column,
    stride_logits_row,
    width,
    column_start,
    score_divisor,
    NUM_HEADS: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    absolute_columns = column_start + columns
    visible = tl.load(visible_ptr + row)
    key_valid = tl.load(
        key_valid_ptr + columns,
        mask=columns < width,
        other=0,
    ).to(tl.int1)
    live = (columns < width) & (absolute_columns < visible) & key_valid
    score = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for head in range(NUM_HEADS):
        values = tl.load(
            score_ptr
            + (row * NUM_HEADS + head) * stride_score_row
            + columns * stride_score_column,
            mask=columns < width,
            other=0.0,
        ).to(tl.float32)
        score += tl.maximum(values, 0.0)
    tl.store(
        logits_ptr + row * stride_logits_row + absolute_columns,
        tl.where(live, score / score_divisor, -float("inf")),
        mask=columns < width,
    )


@triton.jit(
    do_not_specialize=["rows", "num_requests"],
    do_not_specialize_on_alignment=[
        "query_positions_ptr",
        "sequence_lengths_ptr",
        "token_to_req_ptr",
        "output_ptr",
    ],
)
def _expand_qsa_indices_kernel(
    block_indices_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    token_to_req_ptr,
    output_ptr,
    stride_blocks_row,
    stride_blocks_column,
    stride_output_row,
    stride_output_column,
    rows,
    num_requests,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    TOKEN_TOPK: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    COLUMN_BLOCK: tl.constexpr,
    FOLD_COUNT: tl.constexpr = 1,
) -> None:
    row = tl.program_id(0)
    columns = tl.program_id(1) * COLUMN_BLOCK + tl.arange(0, COLUMN_BLOCK)
    query_position = tl.load(query_positions_ptr + row)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request,
        mask=(request >= 0) & (request < num_requests),
        other=0,
    )
    complete_blocks = tl.minimum(
        tl.minimum(
            (query_position + 1) // COMPRESS_RATIO,
            sequence_length // COMPRESS_RATIO,
        ),
        BLOCK_TOPK,
    )
    expanded_count = complete_blocks * COMPRESS_RATIO
    tail_start = ((query_position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
    tail_count = (query_position + 1) - tail_start

    is_expanded = columns < expanded_count
    block_rank = columns // COMPRESS_RATIO
    offset = columns % COMPRESS_RATIO
    safe_rank = tl.minimum(block_rank, BLOCK_TOPK - 1)
    if FOLD_COUNT != 1:
        # Gathered rank r owns logical segments r and FOLD_COUNT - 1 - r.
        h_step = rows >> (3 if FOLD_COUNT == 8 else 2)
        seg = row // h_step
        seg_off = row - seg * h_step
        folded_seg = tl.where(
            seg < FOLD_COUNT // 2, seg * 2, (FOLD_COUNT - 1 - seg) * 2 + 1
        )
        src_row = folded_seg * h_step + seg_off
    else:
        src_row = row
    block = tl.load(
        block_indices_ptr
        + src_row * stride_blocks_row
        + safe_rank * stride_blocks_column,
        mask=(row < rows) & is_expanded,
        other=-1,
    )
    expanded = block * COMPRESS_RATIO + offset
    tail_offset = columns - expanded_count
    is_tail = (
        (columns >= expanded_count)
        & (tail_offset < tail_count)
        & (tail_offset < COMPRESS_RATIO - 1)
    )
    token = tl.where(is_expanded, expanded, tail_start + tail_offset)
    valid = (
        (row < rows)
        & (columns < OUTPUT_WIDTH)
        & (is_expanded | is_tail)
        & (token >= 0)
        & (token < sequence_length)
    )
    tl.store(
        output_ptr + row * stride_output_row + columns * stride_output_column,
        tl.where(valid, token, -1),
        mask=(row < rows) & (columns < OUTPUT_WIDTH),
    )


@triton.jit
def _qsa_xqa_page4_table_kernel(
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    encoded_pages_ptr,
    xqa_sequence_lengths_ptr,
    stride_indices_row,
    stride_table_req,
    stride_encoded_row,
    rows,
    num_cache_blocks,
    num_requests,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    INDEX_WIDTH: tl.constexpr,
    OUTPUT_PAGES: tl.constexpr,
    BLOCK_PAGES: tl.constexpr,
    PHYSICAL_PAGE_STRIDE: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    slots = tl.arange(0, BLOCK_PAGES)
    request = tl.load(token_to_req_ptr + row)
    request_is_valid = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_position = tl.load(query_positions_ptr + row)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request,
        mask=request_is_valid,
        other=0,
    )
    # Padded graph rows use position -1. Clamp malformed or stale positions to
    # the request's live sequence so they cannot expose a synthetic tail page.
    visible_tokens = tl.minimum(
        tl.maximum(query_position + 1, 0),
        sequence_length,
    )
    columns = slots * 4
    index_ptr = indices_ptr + row * stride_indices_row + columns
    logical_token = tl.load(
        index_ptr,
        mask=(row < rows) & request_is_valid & (columns < INDEX_WIDTH),
        other=-1,
    )
    safe_token = tl.maximum(logical_token, 0)
    logical_page = safe_token // PAGE_SIZE
    page_offset = safe_token - logical_page * PAGE_SIZE
    valid = (
        (row < rows)
        & request_is_valid
        & (logical_token >= 0)
        & (logical_token < visible_tokens)
        & (logical_page < PAGE_TABLE_WIDTH)
    )
    physical_page = tl.load(
        block_table_ptr
        + safe_request * stride_table_req
        + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
        mask=valid,
        other=-1,
    )
    valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
    # Draft steps can reuse a selection made before the current position.
    # Count the selected tokens, including a retained partial page, so the
    # native reader only visits pages represented in the sorted plan.
    page_tokens = valid.to(tl.int32)
    for offset in tl.static_range(1, 4):
        next_valid = (
            (page_tokens == offset)
            & (columns + offset < INDEX_WIDTH)
            & (logical_token + offset < visible_tokens)
        )
        next_token = tl.load(index_ptr + offset, mask=next_valid, other=-1)
        page_tokens += (next_valid & (next_token == logical_token + offset)).to(
            tl.int32
        )
    physical_microblock = (
        tl.maximum(physical_page, 0) * PHYSICAL_PAGE_STRIDE + page_offset // 4
    )
    # Sort by logical token, not allocator-dependent physical page ID. Keep
    # the partial causal page after all complete pages and invalid slots last.
    logical_key = safe_token.to(tl.int64) << 31
    encoded = tl.where(
        page_tokens == 4,
        logical_key | physical_microblock.to(tl.int64),
        tl.where(
            page_tokens > 0,
            (1 << 62) | logical_key | physical_microblock.to(tl.int64),
            9223372036854775807,
        ),
    )
    tl.store(
        encoded_pages_ptr + row * stride_encoded_row + slots,
        encoded,
        mask=(row < rows) & (slots < OUTPUT_PAGES),
    )
    tl.store(
        xqa_sequence_lengths_ptr + row,
        tl.sum(page_tokens, axis=0),
        mask=row < rows,
    )


@triton.jit
def _qsa_resolve_physical_indices_kernel(
    indices_ptr,
    table_ptr,
    token_to_req_ptr,
    output_ptr,
    stride_indices_row,
    stride_table_req,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    token = tl.load(
        indices_ptr + row * stride_indices_row + columns, mask=columns < TOPK, other=-1
    )
    safe_token = tl.maximum(token, 0)
    page = safe_token // PAGE_SIZE
    valid = (
        (columns < TOPK)
        & (request >= 0)
        & (request < num_requests)
        & (token >= 0)
        & (page < PAGE_TABLE_WIDTH)
    )
    physical = tl.load(
        table_ptr + safe_request * stride_table_req + page, mask=valid, other=-1
    )
    valid &= (physical >= 0) & (physical < num_cache_blocks)
    # Keep logical order, duplicates and invalid slots. Never sort by page.
    slot = physical.to(tl.int64) * PAGE_SIZE + safe_token % PAGE_SIZE
    tl.store(
        output_ptr + row * TOPK + columns,
        tl.where(valid, slot, -1),
        mask=columns < TOPK,
    )


@triton.jit(do_not_specialize=["num_requests", "num_rows"])
def _qsa_sparse_paged_gqa_splitk_kernel(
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
    SKIP_EMPTY_SPLITS: tl.constexpr = False,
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

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    softmax_scale_log2: tl.constexpr = (HEAD_DIM**-0.5) * 1.4426950408889634
    qk_scale_log2 = softmax_scale_log2
    if KV_E4M3:
        # Keep the exactly decoded E4M3 values in the dot inputs and apply the
        # scalar K dequantization factor once to the accumulated QK scores.
        qk_scale_log2 *= k_scale

    # Dynamic bounds avoid padded main-loop iterations for uneven splits.
    split_tile_start = split_id * NUM_TILES // NUM_SPLITS
    split_tile_end = (split_id + 1) * NUM_TILES // NUM_SPLITS
    if SKIP_EMPTY_SPLITS:
        # DCP localization packs each row's owned tokens before the -1 tail.
        first = tl.load(
            indices_ptr + row * stride_indices_row + split_tile_start * BLOCK_N
        )
        if first < 0:
            split_tile_end = split_tile_start
    for tile in range(split_tile_start, split_tile_end):
        columns = tile * BLOCK_N + column_offsets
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
        # physical_page * block stride can overflow int32 for large caches.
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
            keys = fp8_e4m3fn_bits_to_fp32(keys).to(query.dtype)
            values = fp8_e4m3fn_bits_to_fp32(values).to(query.dtype)
        scores = tl.dot(query, keys)
        # Scaling scores avoids re-quantizing a scaled query to BF16.
        scores *= qk_scale_log2
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        accumulator = tl.dot(
            probabilities.to(values.dtype),
            values,
            acc=accumulator * alpha[:, None],
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    normalized_output = tl.where(
        has_values[:, None],
        accumulator / tl.maximum(normalizer[:, None], 1.0e-20),
        0.0,
    )
    output_mask = head_offsets[:, None] < GROUP_SIZE
    if NUM_SPLITS == 1:
        if final_lse_ptr is not None:
            lse = tl.where(
                has_values,
                max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
                -float("inf"),
            )
            tl.store(
                final_lse_ptr + row * NUM_QUERY_HEADS + first_head + head_offsets,
                lse,
                mask=head_offsets < GROUP_SIZE,
            )
        if KV_E4M3:
            # V dequantization is linear, so apply its scalar after the
            # normalized FP32 accumulation instead of to every loaded value.
            normalized_output *= v_scale
        if output_gate_ptr is not None:
            # Preserve the compiled path's rounded attention output before
            # evaluating the sigmoid gate and final product in FP32.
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
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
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
def _qsa_merge_splitk_kernel(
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
    has_values = lse_max > -float("inf")
    shifted = tl.where(split_mask & has_values, lse - lse_max, -float("inf"))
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
    merged = tl.where(denominator > 0, merged / denominator, 0.0)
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


@triton.jit
def _qsa_output_gate_kernel(
    input_ptr,
    output_ptr,
    output_gate_ptr,
    stride_input_row,
    stride_input_head,
    stride_input_dim,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    HEAD_DIM: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    head = tl.program_id(1)
    dim_offsets = tl.arange(0, HEAD_DIM)
    # Preserve the rounding of copying the FP32 DCP merge to output first.
    value = (
        tl.load(
            input_ptr
            + row * stride_input_row
            + head * stride_input_head
            + dim_offsets * stride_input_dim
        )
        .to(output_ptr.dtype.element_ty)
        .to(tl.float32)
    )
    gate = tl.load(
        output_gate_ptr
        + row * stride_output_gate_row
        + head * stride_output_gate_head
        + dim_offsets
    ).to(tl.float32)
    tl.store(
        output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets,
        value * tl.sigmoid(gate),
    )


def _qsa_output_gate(
    output: torch.Tensor,
    output_gate: torch.Tensor,
    *,
    merged: torch.Tensor | None = None,
) -> None:
    source = output if merged is None else merged
    _qsa_output_gate_kernel[(output.shape[0], output.shape[1])](
        source,
        output,
        output_gate,
        source.stride(0),
        source.stride(1),
        source.stride(2),
        output.stride(0),
        output.stride(1),
        output_gate.stride(0),
        output_gate.stride(1),
        HEAD_DIM=output.shape[2],
        num_warps=4,
    )


@triton.jit
def _store_qsa_rows_kernel(
    cache_ptr,
    slots_ptr,
    rows_ptr,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_rows_row,
    stride_rows_dim,
    num_rows,
    num_blocks,
    PAGE_SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    slot = tl.load(slots_ptr + row)
    valid = (row < num_rows) & (slot >= 0) & (slot < num_blocks * PAGE_SIZE)
    block = tl.maximum(slot, 0) // PAGE_SIZE
    token = tl.maximum(slot, 0) % PAGE_SIZE
    rows = rows_ptr + row * stride_rows_row + dims * stride_rows_dim
    if cache_ptr.dtype.element_ty == tl.int8:
        if valid:
            cache_row = (
                cache_ptr
                + block.to(tl.int64) * stride_cache_block
                + token * stride_cache_token
            )
            store_index_int8_row(cache_row, dims, tl.load(rows))
    else:
        values = tl.load(rows, mask=valid & (dims < WIDTH), other=0)
        tl.store(
            cache_ptr
            + block * stride_cache_block
            + token * stride_cache_token
            + dims * stride_cache_dim,
            values,
            mask=valid & (dims < WIDTH),
        )


@triton.jit
def _compress_qsa_groups_kernel(
    raw_keys_ptr,  # this step's raw key rows, straight from activations
    raw_positions_ptr,  # this step's per-token positions
    compressor_state_cache_ptr,  # per-request ring of previous raw keys
    rope_cache_ptr,  # packed RoPE position tail of the ring
    compressor_state_table_ptr,
    token_to_req_ptr,
    query_start_loc_ptr,
    logical_positions_ptr,
    compressed_slots_ptr,
    pooled_ptr,
    first_positions_ptr,
    stride_raw_row,
    stride_raw_dim,
    stride_raw_positions_row,
    stride_raw_positions_dim,
    stride_compressor_state_block,
    stride_compressor_state_token,
    stride_compressor_state_dim,
    stride_rope_block,
    stride_rope_token,
    stride_rope_dim,
    stride_compressor_state_table_req,
    stride_pooled_row,
    stride_pooled_dim,
    stride_positions_row,
    stride_positions_dim,
    num_rows,
    num_compressor_state_blocks,
    num_requests,
    COMPRESSOR_STATE_SIZE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    LOAD_ROPE_POSITIONS: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    request = tl.load(token_to_req_ptr + row)
    end_position = tl.load(logical_positions_ptr + row)
    compressed_slot = tl.load(compressed_slots_ptr + row)
    valid_request = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_row_start = tl.load(
        query_start_loc_ptr + safe_request, mask=valid_request, other=0
    )
    query_row_end = tl.load(
        query_start_loc_ptr + safe_request + 1, mask=valid_request, other=0
    )
    chunk_start_position = end_position - (row - query_row_start)
    compressor_state_block = tl.load(
        compressor_state_table_ptr + safe_request * stride_compressor_state_table_req,
        mask=valid_request,
        other=-1,
    )
    valid_compressor_state_block = (compressor_state_block >= 0) & (
        compressor_state_block < num_compressor_state_blocks
    )
    valid_row = (
        (row < num_rows)
        & valid_request
        & (row >= query_row_start)
        & (row < query_row_end)
        & (end_position >= COMPRESS_RATIO - 1)
        & (compressed_slot >= 0)
    )
    accumulator = tl.zeros((BLOCK_D,), dtype=tl.float32)

    # A group can span the compressor-state ring (older members) and this
    # step's raw rows (members at positions >= chunk_start_position).
    for group_offset in tl.range(0, COMPRESS_RATIO):
        position = end_position - (COMPRESS_RATIO - 1 - group_offset)
        use_raw = position >= chunk_start_position
        raw_row = query_row_start + position - chunk_start_position
        raw_values = tl.load(
            raw_keys_ptr + raw_row * stride_raw_row + dims * stride_raw_dim,
            mask=valid_row
            & use_raw
            & (raw_row >= query_row_start)
            & (raw_row < query_row_end)
            & (raw_row < num_rows)
            & (dims < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        compressor_state_values = tl.load(
            compressor_state_cache_ptr
            + tl.maximum(compressor_state_block, 0).to(tl.int64)
            * stride_compressor_state_block
            + (position % COMPRESSOR_STATE_SIZE) * stride_compressor_state_token
            + dims * stride_compressor_state_dim,
            mask=valid_row
            & ~use_raw
            & valid_compressor_state_block
            & (dims < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        accumulator += tl.where(use_raw, raw_values, compressor_state_values)

    tl.store(
        pooled_ptr + row * stride_pooled_row + dims * stride_pooled_dim,
        accumulator / COMPRESS_RATIO,
        mask=(row < num_rows) & (dims < HEAD_DIM),
    )

    position_dims = tl.arange(0, 4)
    first_position = end_position - COMPRESS_RATIO + 1
    if LOAD_ROPE_POSITIONS:
        first_from_raw = first_position >= chunk_start_position
        raw_first_row = query_row_start + first_position - chunk_start_position
        raw_position_values = tl.load(
            raw_positions_ptr
            + raw_first_row * stride_raw_positions_row
            + position_dims * stride_raw_positions_dim,
            mask=valid_row
            & first_from_raw
            & (raw_first_row >= query_row_start)
            & (raw_first_row < query_row_end)
            & (raw_first_row < num_rows)
            & (position_dims < 3),
            other=0,
        )
        compressor_state_position_values = tl.load(
            rope_cache_ptr
            + tl.maximum(compressor_state_block, 0).to(tl.int64) * stride_rope_block
            + (first_position % COMPRESSOR_STATE_SIZE) * stride_rope_token
            + position_dims * stride_rope_dim,
            mask=valid_row
            & ~first_from_raw
            & valid_compressor_state_block
            & (position_dims < 3),
            other=0,
        )
        position_values = tl.where(
            first_from_raw,
            raw_position_values,
            compressor_state_position_values,
        )
    else:
        position_values = tl.where(valid_row, first_position, 0)
    tl.store(
        first_positions_ptr
        + row * stride_positions_row
        + position_dims * stride_positions_dim,
        position_values,
        mask=(row < num_rows) & (position_dims < 3),
    )


def _validate_mqa(q: torch.Tensor) -> None:
    if q.ndim != 3 or q.shape[1] <= 0 or q.shape[2] <= 0:
        raise ValueError("QSA query must be [rows, heads, head_dim]")


def qsa_mqa_paged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    num_columns: int | None = None,
    score_scale: float | None = None,
    shared_key_scoring: bool = False,
    index_dcp_world_size: int = 1,
    index_dcp_rank: int = 0,
    *,
    skip_full_selection: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute QSA scores directly from a paged compressed-key cache.

    With a DCP-sharded indexer the cache and page table hold this rank's local
    columns; visible lengths are converted to the local prefix. The native
    shared-key scorer derives visibility from positions and the sequence
    length, so it receives equivalent local values instead (see
    ``_shared_key_local_inputs``); each local column's score is computed
    exactly as for the matching global column.

    The compact selector can request visibility alone for rows it fully
    selects. The scores of those rows must then stay unread.
    """

    _validate_mqa(q)
    if not q.is_cuda or not HAS_TRITON:
        raise RuntimeError("paged QSA scoring requires CUDA and Triton")
    if k_cache.ndim != 4 or k_cache.shape[2] != 1:
        raise ValueError("QSA cache must be [pages, page_size, 1, head_dim]")
    width = k_cache.shape[3] - (4 if k_cache.dtype == torch.int8 else 0)
    if width != q.shape[2]:
        raise ValueError("QSA query and cache dimensions must match")
    if page_table.ndim != 2:
        raise ValueError("QSA page table must be two-dimensional")
    if q.shape[0] and (not all(k_cache.shape[:2]) or not all(page_table.shape)):
        raise ValueError("QSA paged scoring cache and page table must be nonempty")
    if token_to_req.shape != (q.shape[0],):
        raise ValueError("QSA request mapping must match query rows")
    if query_positions.shape != (q.shape[0],):
        raise ValueError("QSA query positions must match query rows")
    if sequence_lengths.shape != (page_table.shape[0],):
        raise ValueError("QSA sequence lengths must match page-table requests")
    if compress_ratio <= 0:
        raise ValueError("QSA compression ratio must be positive")
    score_divisor = math.sqrt(q.shape[2]) if score_scale is None else score_scale
    if score_divisor <= 0:
        raise ValueError("QSA score scale must be positive")

    capacity = page_table.shape[1] * k_cache.shape[1]
    columns = capacity if num_columns is None else num_columns
    if columns < 0:
        raise ValueError("QSA score width must be non-negative")
    if shared_key_scoring and 0 < columns <= capacity and q.shape[0]:
        from .qsa_shared_key import maybe_shared_key_scores

        positions_arg, lengths_arg = query_positions, sequence_lengths
        # Convert only inputs the unsharded gate would accept, so sharding never
        # widens the shared-key support domain (e.g. non-contiguous positions).
        if (
            index_dcp_world_size > 1
            and query_positions.is_contiguous()
            and sequence_lengths.is_contiguous()
        ):
            positions_arg, lengths_arg = _shared_key_local_inputs(
                query_positions,
                sequence_lengths,
                compress_ratio,
                index_dcp_world_size,
                index_dcp_rank,
            )
        result = maybe_shared_key_scores(
            q,
            k_cache,
            page_table,
            token_to_req,
            positions_arg,
            lengths_arg,
            compress_ratio,
            columns,
            score_divisor,
            skip_full_selection,
        )
        if result is not None:
            return result
    logits = torch.empty((q.shape[0], columns), dtype=torch.float32, device=q.device)
    visible_blocks = torch.empty(q.shape[0], dtype=torch.int32, device=q.device)
    if not q.shape[0] or not columns:
        return logits, visible_blocks
    sm70 = (
        q.shape[0] == 1 or k_cache.dtype == torch.int8
    ) and current_platform.is_device_capability(70)
    # The smaller single-row tile exposes more independent CTAs on V100.
    BLOCK_N = 32 if sm70 and q.shape[0] == 1 else 64
    # Spread INT8 dequantization across more lanes without changing the dot tile.
    num_warps = 4 if sm70 and BLOCK_N == 64 and k_cache.dtype == torch.int8 else 2
    BLOCK_D = max(16, triton.next_power_of_2(q.shape[2]))
    MAX_N = max(16, triton.next_power_of_2(q.shape[1]))
    # Tuned on GB300: larger row batches provide enough parallelism to reuse Q.
    tiles_per_program = 1 if q.shape[0] <= 32 else 8
    _qsa_mqa_paged_kernel[
        (q.shape[0], triton.cdiv(columns, BLOCK_N * tiles_per_program))
    ](
        q,
        k_cache,
        page_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        visible_blocks,
        logits,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(3),
        page_table.stride(0),
        page_table.stride(1),
        logits.stride(0),
        q.shape[0],
        columns,
        k_cache.shape[0],
        page_table.shape[0],
        float(score_divisor),
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=page_table.shape[1],
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        BLOCK_N=BLOCK_N,
        BLOCK_D=BLOCK_D,
        TILES_PER_PROG=tiles_per_program,
        STAGES=2,
        MAX_N=MAX_N,
        COMPRESS_RATIO=compress_ratio,
        INDEX_DCP_WORLD=index_dcp_world_size,
        INDEX_DCP_RANK=index_dcp_rank,
        num_warps=num_warps,
    )
    return logits, visible_blocks


def _qsa_indexer_cublas_shape_supported(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
) -> bool:
    """Whether the exact Qwen3.8 single-request index shape can use cuBLAS."""

    return (
        q.dtype == torch.float16
        and q.ndim == 3
        and q.shape[1:] == (4, 128)
        and k_cache.ndim == 4
        and (k_cache.dtype, *k_cache.shape[2:])
        in ((torch.float16, 1, 128), (torch.int8, 1, 132))
        and page_table.ndim == 2
        and page_table.shape[0] == 1
    )


def _use_sm70_qsa_indexer_cublas(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    bounded_columns: int | None = None,
) -> bool:
    min_rows = _qsa_indexer_cublas_min_rows()
    if (
        _SM70_QSA_SHORT_APPEND
        and bounded_columns is not None
        and bounded_columns >= _SM70_QSA_SHORT_APPEND_MIN_COLUMNS
    ):
        min_rows = min(min_rows, _SM70_QSA_SHORT_APPEND_MIN_ROWS)
    return (
        _SM70_INDEXER_CUBLAS
        and current_platform.is_device_capability(70)
        and q.shape[0] >= min_rows
        and _qsa_indexer_cublas_shape_supported(q, k_cache, page_table)
    )


def _qsa_cublas_route_columns(
    score_columns: int,
    max_seq_len: int | None,
    compress_ratio: int,
    world: int,
    block_topk: int,
    capacity_columns: int,
) -> int:
    """Width the cuBLAS-or-paged choice is made on.

    The work threshold was set for indexer shards of at most DCP width. A wider
    split (the TP group) keeps the route of the DCP split: cuBLAS and the paged
    scorer need not agree on the last bit, so a route that flipped with the
    shard width could change which near-tied group is selected.
    """
    if max_seq_len is None or world <= 2:
        return score_columns
    live = -(-(max_seq_len // compress_ratio) // 2)
    return min(capacity_columns * world // 2, max(block_topk, live))


def _qsa_indexer_cublas_work_supported(rows: int, columns: int) -> bool:
    return rows * columns >= sm70_qsa_tuning().cublas_min_score_elements


def _qsa_indexer_cublas_min_rows() -> int:
    return sm70_qsa_tuning().cublas_min_rows


def _qsa_indexer_score_tile_bytes() -> int:
    return sm70_qsa_tuning().score_tile_mb * 1024 * 1024


def _on_sm70_cuda(q: torch.Tensor) -> bool:
    return q.is_cuda and current_platform.is_device_capability(70)


def _use_sm70_qsa_request_segments(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
) -> bool:
    """Multi-request batches score with the request-segmented scorer (bitwise
    equal to the paged scorer, keys read once per segment of up to four rows).
    Single-request batches keep the shared-key or cuBLAS paths above."""

    if not envs.VLLM_SM70_QSA_REQUEST_SEGMENTS or not _on_sm70_cuda(q):
        return False
    reason = request_segments_unsupported(
        q, k_cache, page_table, token_to_req, query_positions, sequence_lengths
    )
    if reason is not None:
        # The shared-key scorer takes these batches (see `shared_key_reason`).
        if reason not in ("single_request", "one_row_per_request"):
            logger.info_once("SM70 QSA request-segmented scorer fallback: %s.", reason)
        return False
    logger.info_once(
        "Using the SM70 QSA request-segmented scorer for multi-request batches."
    )
    return True


def _use_sm70_qsa_lexicographic_topk(topk: int) -> bool:
    """Use the exact, deterministic selector for Volta QSA."""

    return topk == 512 and current_platform.is_device_capability(70)


def _sm70_qsa_lexicographic_topk_op():
    """Prefer an opt-in source-validation fragment over the wheel op."""

    sidecar = torch.ops._C_qsa_sm70
    if hasattr(sidecar, "qsa_lexicographic_topk"):
        return sidecar.qsa_lexicographic_topk
    return torch.ops._C.qsa_lexicographic_topk


@triton.jit(
    do_not_specialize=["NP", "NL"],
    do_not_specialize_on_alignment=["Positions"],
)
def _shared_key_local_inputs_kernel(
    Positions,
    Lengths,
    OutPositions,
    OutLengths,
    NP,
    NL,
    C: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    pos = tl.load(Positions + i, i < NP, 0).to(tl.int64)
    length = tl.load(Lengths + i, i < NL, 0).to(tl.int64)
    # Clamp after division, as in the torch reference. For negative numerators
    # the floor/truncation difference vanishes under max(..., 0).
    vp = tl.maximum((pos + 1) // C, 0)
    vl = tl.maximum(length // C, 0)
    tl.store(OutPositions + i, ((vp + WORLD - 1 - RANK) // WORLD) * C - 1, i < NP)
    tl.store(OutLengths + i, ((vl + WORLD - 1 - RANK) // WORLD) * C, i < NL)


def _shared_key_local_inputs(
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    world: int,
    rank: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Positions and lengths whose visible group count is this rank's prefix.

    The native shared-key scorer computes ``min(position + 1, length) //
    compress_ratio`` visible groups and scores columns below it. A rank owning
    global groups ``g = c * world + rank`` sees the local prefix
    ``V_r = (V + world - 1 - rank) // world`` of the global count ``V``.
    Passing ``position' = V_r(pos) * compress_ratio - 1`` and
    ``length' = V_r(len) * compress_ratio`` makes the kernel see exactly
    ``V_r`` (``V_r`` is monotone, so the min commutes). Each output column's
    reduction does not depend on the visible count, so local columns are
    scored like the matching global ones (verified bit for bit on SM70 by
    test_shared_key_scores_sharded_match_global). Domain: real QSA metadata
    (positions far below int64 overflow; padded rows are negative and map to
    zero visible groups). Fixed shapes and no host sync.
    """
    if (
        envs.VLLM_SM70_QSA_LOCAL_INPUTS_FUSED
        and (query_positions.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")
        and query_positions.is_contiguous()
        and sequence_lengths.is_contiguous()
        and query_positions.device == sequence_lengths.device
        and query_positions.ndim == sequence_lengths.ndim == 1
        and query_positions.dtype in (torch.int32, torch.int64)
        and sequence_lengths.dtype in (torch.int32, torch.int64)
        and compress_ratio > 0
        and world > 0
        and 0 <= rank < world
    ):
        positions = torch.empty_like(query_positions)
        lengths = torch.empty_like(sequence_lengths)
        n = max(positions.numel(), lengths.numel())
        if n:
            _shared_key_local_inputs_kernel[(triton.cdiv(n, 128),)](
                query_positions,
                sequence_lengths,
                positions,
                lengths,
                positions.numel(),
                lengths.numel(),
                compress_ratio,
                world,
                rank,
                128,
            )
        return positions, lengths
    c = compress_ratio
    prefix = query_positions.to(torch.int64) + 1
    visible = torch.clamp(prefix // c, min=0)
    local = (visible + (world - 1 - rank)) // world
    positions = (local * c - 1).to(query_positions.dtype)
    seq_visible = torch.clamp(sequence_lengths.to(torch.int64) // c, min=0)
    lengths = ((seq_visible + (world - 1 - rank)) // world * c).to(
        sequence_lengths.dtype
    )
    return positions.contiguous(), lengths.contiguous()


def validate_qsa_index_dcp_shard_runtime(block_topk: int) -> None:
    """Reject sharded-indexer setups the candidate merge cannot run.

    Called when a sharded indexer layer is built, so an unsupported device or
    budget fails at startup instead of at the first merge. The merge reuses
    the exact SM70 lexicographic top-k, which takes 512 selected groups.
    """
    if not current_platform.is_cuda() or not current_platform.is_device_capability(70):
        raise ValueError(
            "QSA indexer DCP sharding needs NVIDIA SM70 GPUs: its candidate "
            "merge uses the exact SM70 lexicographic top-k"
        )
    if block_topk != QSA_INDEX_DCP_SHARD_TOPK:
        raise ValueError(
            "QSA indexer DCP sharding needs 512 selected groups per row "
            f"(indexer budget / compress ratio), got {block_topk}"
        )
    if not (
        hasattr(torch.ops._C_qsa_sm70, "qsa_lexicographic_topk")
        or hasattr(torch.ops._C, "qsa_lexicographic_topk")
    ):
        raise ValueError(
            "QSA indexer DCP sharding needs the qsa_lexicographic_topk op, "
            "which this build does not provide"
        )


def _qsa_visible_blocks(
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    index_dcp_world_size: int = 1,
    index_dcp_rank: int = 0,
) -> torch.Tensor:
    rows = query_positions.shape[0]
    visible = torch.empty(rows, dtype=torch.int32, device=query_positions.device)
    if rows:
        _qsa_visible_blocks_kernel[(rows,)](
            token_to_req,
            query_positions,
            sequence_lengths,
            visible,
            rows,
            sequence_lengths.shape[0],
            COMPRESS_RATIO=compress_ratio,
            INDEX_DCP_WORLD=index_dcp_world_size,
            INDEX_DCP_RANK=index_dcp_rank,
            num_warps=1,
        )
    return visible


def _qsa_gather_single_request_keys(
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    columns: int,
    column_start: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    int8 = k_cache.dtype == torch.int8
    width = k_cache.shape[3] - (4 if int8 else 0)
    dtype = torch.float16 if int8 else k_cache.dtype
    keys = torch.empty((columns, width), dtype=dtype, device=k_cache.device)
    valid = torch.empty(columns, dtype=torch.uint8, device=k_cache.device)
    if columns:
        _qsa_gather_single_request_keys_kernel[(columns,)](
            k_cache,
            page_table[0],
            keys,
            valid,
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(3),
            page_table.stride(1),
            keys.stride(0),
            columns,
            k_cache.shape[0],
            PAGE_SIZE=k_cache.shape[1],
            PAGE_TABLE_WIDTH=page_table.shape[1],
            HEAD_DIM=width,
            BLOCK_D=triton.next_power_of_2(width),
            column_start=column_start,
            num_warps=4,
        )
    return keys, valid


def _qsa_mqa_cublas(
    q: torch.Tensor,
    keys: torch.Tensor,
    key_valid: torch.Tensor,
    visible: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _qsa_mqa_cublas_tiles(
        q,
        visible,
        keys.shape[0],
        lambda start, stop: (keys[start:stop], key_valid[start:stop]),
    )


def _qsa_mqa_cublas_tiles(
    q: torch.Tensor,
    visible: torch.Tensor,
    columns: int,
    load_tile: Callable[[int, int], tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score one request with Volta Tensor Cores and a fused QSA epilogue."""
    rows, num_heads, head_dim = q.shape
    logits = torch.empty((rows, columns), dtype=torch.float32, device=q.device)
    if not rows or not columns:
        return logits, visible

    q2 = q.reshape(rows * num_heads, head_dim)
    bytes_per_column = max(1, q2.shape[0] * torch.float32.itemsize)
    tile_columns = max(
        256,
        min(columns, _qsa_indexer_score_tile_bytes() // bytes_per_column),
    )
    tile_columns = max(256, tile_columns // 256 * 256)
    for column_start in range(0, columns, tile_columns):
        column_stop = min(column_start + tile_columns, columns)
        width = column_stop - column_start
        keys, key_valid = load_tile(column_start, column_stop)
        # FP16 inputs, FP32 accumulation/output. This still selects Volta HMMA
        # through cuBLAS while avoiding an FP16 round trip before top-k.
        scores = torch.mm(
            q2,
            keys.t(),
            out_dtype=torch.float32,
        )
        _qsa_relu_headsum_visible_kernel[(rows, triton.cdiv(width, 256))](
            scores,
            visible,
            key_valid,
            logits,
            scores.stride(0),
            scores.stride(1),
            logits.stride(0),
            width,
            column_start,
            math.sqrt(head_dim),
            NUM_HEADS=num_heads,
            BLOCK_N=256,
            num_warps=4,
        )
        del scores, keys, key_valid
    return logits, visible


def expand_qsa_block_indices_cuda(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_to_req: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    out: torch.Tensor | None = None,
    *,
    folded8: bool = False,
    folded4: bool = False,
) -> torch.Tensor:
    """Expand compressed blocks and compact the causal tail of the open group."""

    if not block_indices.is_cuda or not HAS_TRITON:
        raise RuntimeError("QSA CUDA expansion requires Triton")
    if token_topk % compress_ratio:
        raise ValueError("QSA token top-k must be divisible by compression ratio")
    block_topk = token_topk // compress_ratio
    output_width = token_topk + compress_ratio - 1
    if block_indices.shape != (query_positions.numel(), block_topk):
        raise ValueError("QSA compressed top-k has an invalid shape")
    if token_to_req.shape != query_positions.shape:
        raise ValueError("QSA request mapping must match query positions")
    if sequence_lengths.ndim != 1 or not sequence_lengths.shape[0]:
        raise ValueError("QSA request sequence lengths must be nonempty")
    if out is None:
        out = torch.empty(
            (block_indices.shape[0], output_width),
            dtype=torch.int32,
            device=block_indices.device,
        )
    elif out.shape != (block_indices.shape[0], output_width):
        raise ValueError("QSA expansion output has an invalid shape")
    if not block_indices.shape[0]:
        return out
    column_block = 256
    _expand_qsa_indices_kernel[
        (block_indices.shape[0], triton.cdiv(output_width, column_block))
    ](
        block_indices,
        query_positions,
        sequence_lengths,
        token_to_req,
        out,
        block_indices.stride(0),
        block_indices.stride(1),
        out.stride(0),
        out.stride(1),
        block_indices.shape[0],
        sequence_lengths.shape[0],
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        TOKEN_TOPK=token_topk,
        OUTPUT_WIDTH=output_width,
        COLUMN_BLOCK=column_block,
        FOLD_COUNT=8 if folded8 else 4 if folded4 else 1,
        num_warps=4,
    )
    return out


def _qsa_indexer_request_segments(
    query_start_loc: list[int],
    min_rows: int,
) -> list[tuple[int, int, int | None]]:
    """Split a batch's rows into single-request runs and multi-request runs.

    Returns ``(start, end, request)`` row ranges in order. A request with at
    least ``min_rows`` rows gets its own range with its index; consecutive
    smaller requests share one range with ``request=None``.
    """

    segments: list[tuple[int, int, int | None]] = []
    for request, (start, end) in enumerate(pairwise(query_start_loc)):
        if end <= start:
            continue
        if end - start >= min_rows:
            segments.append((start, end, request))
        elif segments and segments[-1][2] is None and segments[-1][1] == start:
            segments[-1] = (segments[-1][0], end, None)
        else:
            segments.append((start, end, None))
    return segments


def _qsa_select_by_request(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor,
    query_start_loc_cpu: torch.Tensor,
    max_seq_len: int | None = None,
    seq_lens_cpu_upper_bound: torch.Tensor | None = None,
    *,
    index_dcp_world_size: int = 1,
    index_dcp_rank: int = 0,
    prefill_ranges: tuple[tuple[int, int], ...] = (),
) -> bool:
    """Select a multi-request batch one long request at a time.

    The cuBLAS indexer serves only one request's page table. Without this, a
    prefill that shares its step with decode rows or another prefill falls
    back to the paged Triton scorer, whose cost grows with the context length.
    Each request with enough rows is selected on its own, exactly as when it
    runs alone; the remaining short requests keep the batched fallback. The
    row split comes from the host copy of ``query_start_loc``, so no device
    synchronization is added. Returns False when the batch is left unchanged.
    """

    rows = q.shape[0]
    if (
        page_table.shape[0] < 2
        or not _SM70_INDEXER_CUBLAS
        or not current_platform.is_device_capability(70)
        or not _qsa_indexer_cublas_shape_supported(q, k_cache, page_table[:1])
    ):
        return False
    query_start_loc = query_start_loc_cpu.tolist()
    # CUDA-graph padding can add rows past the mapped requests; leave such
    # batches (decode graphs) on the batched path.
    if query_start_loc[0] != 0 or query_start_loc[-1] != rows:
        return False
    segment_min_rows = _qsa_indexer_cublas_min_rows()
    if _SM70_QSA_SHORT_APPEND and (max_seq_len or 0) >= 16384:
        segment_min_rows = min(segment_min_rows, _SM70_QSA_SHORT_APPEND_MIN_ROWS)
    segments = _qsa_indexer_request_segments(query_start_loc, segment_min_rows)
    if all(request is None for _, _, request in segments):
        return False
    for start, end, request in segments:
        host_bound = max_seq_len
        if request is not None and seq_lens_cpu_upper_bound is not None:
            host_bound = int(seq_lens_cpu_upper_bound[request])
        bound_args: dict[str, Any] = (
            {"max_seq_len": host_bound} if host_bound is not None else {}
        )
        if index_dcp_world_size > 1:
            bound_args["index_dcp_world_size"] = index_dcp_world_size
            bound_args["index_dcp_rank"] = index_dcp_rank
        if prefill_ranges:
            bound_args["prefill_ranges"] = tuple(
                (max(a, start) - start, min(b, end) - start)
                for a, b in prefill_ranges
                if a < end and start < b
            )
        if request is None:
            qsa_select_paged_tokens(
                q[start:end],
                k_cache,
                page_table,
                token_to_req[start:end],
                query_positions[start:end],
                sequence_lengths,
                token_topk,
                compress_ratio,
                out[start:end],
                **bound_args,
            )
        else:
            qsa_select_paged_tokens(
                q[start:end],
                k_cache,
                page_table[request : request + 1],
                torch.zeros_like(token_to_req[start:end]),
                query_positions[start:end],
                sequence_lengths[request : request + 1],
                token_topk,
                compress_ratio,
                out[start:end],
                **bound_args,
            )
    return True


def qsa_select_paged_tokens(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
    query_start_loc_cpu: torch.Tensor | None = None,
    shared_key_scoring: bool = False,
    max_seq_len: int | None = None,
    seq_lens_cpu_upper_bound: torch.Tensor | None = None,
    index_dcp_world_size: int = 1,
    index_dcp_rank: int = 0,
    *,
    prefill_ranges: tuple[tuple[int, int], ...] = (),
    batch_query_starts: torch.Tensor | None = None,
    fused_topk: bool = False,
    fuse_topk_expand: bool = False,
    tp_group: Any = None,
    q_already_folded8: bool = False,
) -> torch.Tensor:
    """Score and select QSA indices, using a host bound when available.

    Host lengths only bound scoring storage. Device visibility still masks
    every row; callers without a host bound retain the existing fallback.

    With a DCP-sharded indexer (``index_dcp_world_size > 1``) this rank scores
    only its local columns. Every host-side routing decision (chunking, cuBLAS
    eligibility, score width) uses bounds that are identical on all ranks, so
    each rank issues the same sequence of cross-rank merges.
    """
    world = index_dcp_world_size
    if world < 1 or not 0 <= index_dcp_rank < world:
        raise ValueError("QSA indexer DCP rank must belong to its world size")
    # Unsharded calls keep their exact previous signatures.
    shard_kwargs: dict[str, Any] = (
        {"index_dcp_world_size": world, "index_dcp_rank": index_dcp_rank}
        if world > 1
        else {}
    )
    if world > 1 and shared_key_scoring:
        logger.info_once(
            "QSA indexer DCP sharding allows the native shared-key scorer on "
            "rank-local columns when eligible (see 'Using SM70 QSA shared-key')."
        )

    rows = q.shape[0] * 4 if q_already_folded8 else q.shape[0]
    output_width = token_topk + compress_ratio - 1
    if out is None:
        out = torch.empty((rows, output_width), dtype=torch.int32, device=q.device)
    if out.shape != (rows, output_width):
        raise ValueError("QSA selection output has an invalid shape")
    if not rows:
        return out
    capturing = q.is_cuda and torch.cuda.is_current_stream_capturing()
    if (
        not capturing
        and not q_already_folded8
        and query_start_loc_cpu is not None
        and _qsa_select_by_request(
            q,
            k_cache,
            page_table,
            token_to_req,
            query_positions,
            sequence_lengths,
            token_topk,
            compress_ratio,
            out,
            query_start_loc_cpu,
            max_seq_len,
            seq_lens_cpu_upper_bound,
            prefill_ranges=prefill_ranges,
            **shard_kwargs,
        )
    ):
        return out

    capacity_columns = page_table.shape[1] * k_cache.shape[1]
    score_columns = capacity_columns
    block_topk = token_topk // compress_ratio
    contiguous_keys: torch.Tensor | None = None
    key_valid: torch.Tensor | None = None
    all_visible: torch.Tensor | None = None
    # The same local upper bound on every rank (ceil over ranks).
    host_columns = (
        min(
            capacity_columns,
            max(block_topk, -(-(max_seq_len // compress_ratio) // world)),
        )
        if max_seq_len is not None
        else None
    )
    # Both gates use the route columns. The row floor checks them rounded up
    # to 4 as in 1Cat #1601; the work gate below uses the unrounded width.
    route_columns = (
        _qsa_cublas_route_columns(
            host_columns,
            max_seq_len,
            compress_ratio,
            world,
            block_topk,
            capacity_columns,
        )
        if host_columns is not None
        else None
    )
    bounded_columns = (
        triton.cdiv(route_columns, 4) * 4 if route_columns is not None else None
    )
    # Capture uses device visibility, not a cuBLAS width fixed by dummy lengths.
    # Pre-folded Q holds only this rank's row eighths and is eager-only.
    if not capturing and (
        q_already_folded8
        or (
            _use_sm70_qsa_indexer_cublas(q, k_cache, page_table, bounded_columns)
            and (world == 1 or max_seq_len is not None)
        )
    ):
        # Sharded ranks need a host bound: a device max of their local
        # visibility differs by rank and would desynchronize the merges.
        all_visible = _qsa_visible_blocks(
            token_to_req,
            query_positions,
            sequence_lengths,
            compress_ratio,
            **shard_kwargs,
        )
        # cuBLAS has a rectangular host-side launch shape, unlike the paged
        # Triton kernel's device-side early exit. Bound it to this chunk's live
        # prefix so early-context prefill does not multiply the unused 140K
        # model-capacity tail. The host upper bound removes the scalar sync;
        # device visibility masks any extra columns before top-k selection.
        if host_columns is not None:
            score_columns = host_columns
        else:
            score_columns = min(
                capacity_columns, max(block_topk, int(all_visible.max().item()))
            )
            route_columns = score_columns
        assert route_columns is not None
        if q_already_folded8 or _qsa_indexer_cublas_work_supported(rows, route_columns):
            logger.info_once(
                "Using SM70 QSA indexer prefill cuBLAS path "
                "(single-request FP16, rows=%d, score_tile_mib=%d).",
                rows,
                _qsa_indexer_score_tile_bytes() // (1024 * 1024),
            )
            # Reuse the FP16 gather across row chunks. INT8 pages are instead
            # decoded one GEMM column tile at a time below.
            if k_cache.dtype == torch.float16:
                contiguous_keys, key_valid = _qsa_gather_single_request_keys(
                    k_cache, page_table, score_columns
                )
        else:
            score_columns = capacity_columns
            all_visible = None
    # Replicated index keys only: DCP column shards use their existing merge.
    tp_step = 0
    tp_folded8 = False
    tp_folded4 = False
    if (
        tp_group is not None
        and tp_group.world_size in (2, 4)
        and world == 1
        and 1024 <= rows <= 16384
        and q.shape[1:] == (4, 128)
        and token_topk == 2048
        and compress_ratio == 4
        and all_visible is not None
    ):
        step = triton.cdiv(rows, tp_group.world_size)
        smallest_partition = rows - (tp_group.world_size - 1) * step
        if q_already_folded8 or (
            smallest_partition >= _qsa_indexer_cublas_min_rows()
            and _qsa_indexer_cublas_work_supported(smallest_partition, score_columns)
        ):
            tp_step = step
            assert all_visible is not None
            if tp_group.world_size == 4 and (rows & 7) == 0 and rows >= 2048:
                tp_folded8 = True
                h_step = rows >> 3
                rank = tp_group.rank_in_group
                s0 = slice(rank * h_step, (rank + 1) * h_step)
                s1 = slice((7 - rank) * h_step, (8 - rank) * h_step)
                if not q_already_folded8:
                    q = torch.cat((q[s0], q[s1]), dim=0)
                all_visible = torch.cat((all_visible[s0], all_visible[s1]), dim=0)
                rows = 2 * h_step
            elif tp_group.world_size == 2 and (rows & 3) == 0 and rows >= 2048:
                tp_folded4 = True
                h_step = rows >> 2
                rank = tp_group.rank_in_group
                s0 = slice(rank * h_step, (rank + 1) * h_step)
                s1 = slice((3 - rank) * h_step, (4 - rank) * h_step)
                q = torch.cat((q[s0], q[s1]), dim=0)
                all_visible = torch.cat((all_visible[s0], all_visible[s1]), dim=0)
                rows = 2 * h_step
            else:
                first = tp_group.rank_in_group * step
                last = min(first + step, rows)
                q = q[first:last]
                all_visible = all_visible[first:last]
                rows = last - first
            logger.info_once(
                "Using SM70 QSA TP%d prefill row partition with block-index AllGather.",
                tp_group.world_size,
            )
    rows_per_chunk = max(1, _LOGITS_WORKSPACE_BYTES // max(score_columns * 4, 1))
    # Preserve the existing chunk boundaries and DCP collective sequence.
    paged_columns = score_columns
    if max_seq_len is not None and not capturing:
        live_blocks = -(-(max_seq_len // compress_ratio) // world)
        paged_columns = min(
            capacity_columns, triton.cdiv(max(block_topk, live_blocks), 4) * 4
        )
    chunk_rows = min(rows, rows_per_chunk)
    blocks_buffer = torch.empty(
        (tp_step or chunk_rows, block_topk), dtype=torch.int32, device=q.device
    )
    exact_topk = _use_sm70_qsa_lexicographic_topk(block_topk)
    if (
        fused_topk
        and world == 1
        and not prefill_ranges
        and exact_topk
        and _SM70_QSA_TOPK_LIBRARY is None
        and rows == chunk_rows <= 64
        and q.dtype == torch.float16
        and q.shape[1:] == (4, 128)
        and (k_cache.dtype, *k_cache.shape[2:])
        in ((torch.float16, 1, 128), (torch.int8, 1, 132))
        and all_visible is None
        and 0 < paged_columns <= capacity_columns
    ):
        from .qsa_shared_key import shared_key_topk

        shared_key_topk(
            q,
            k_cache,
            page_table,
            token_to_req,
            query_positions,
            sequence_lengths,
            compress_ratio,
            paged_columns,
            math.sqrt(q.shape[2]),
            blocks_buffer,
        )
        return expand_qsa_block_indices_cuda(
            blocks_buffer,
            query_positions,
            sequence_lengths,
            token_to_req,
            compress_ratio,
            token_topk,
            out,
        )
    fuse_shard_decode = exact_topk and _use_qsa_shard_decode_fusion(q, world)
    compact_batch_topk = (
        exact_topk
        and 2 <= rows <= 64
        and envs.VLLM_SM70_QSA_COMPACT_TOPK
        and _SM70_QSA_TOPK_LIBRARY is None
    )
    compact_topk_expand = None
    if (
        fuse_topk_expand
        and compact_batch_topk
        and world == 1
        and not prefill_ranges
        and not tp_step
        and (token_topk, compress_ratio) == (2048, 4)
        and out.stride(1) == 1
        and query_positions.dtype == torch.int64
        and sequence_lengths.dtype == token_to_req.dtype == torch.int32
    ):
        from .qsa_shared_key import load_operator

        if load_operator():
            compact_topk_expand = getattr(
                torch.ops.vllm_sm70_qsa_indexer, "run_compact_topk_expand", None
            )
    topk_workspace = (
        None
        if exact_topk
        else torch.empty((_TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=q.device)
    )
    score_kwargs = (
        {"skip_full_selection": True}
        if compact_topk_expand is not None and paged_columns >= 2048
        else {}
    )
    for row_start in range(0, rows, rows_per_chunk):
        row_end = min(row_start + rows_per_chunk, rows)
        row_slice = slice(row_start, row_end)
        topk_columns = score_columns
        if all_visible is not None:
            if contiguous_keys is not None and key_valid is not None:
                logits, visible_blocks = _qsa_mqa_cublas(
                    q[row_slice], contiguous_keys, key_valid, all_visible[row_slice]
                )
            else:
                logits, visible_blocks = _qsa_mqa_cublas_tiles(
                    q[row_slice],
                    all_visible[row_slice],
                    score_columns,
                    lambda start, stop: _qsa_gather_single_request_keys(
                        k_cache, page_table, stop - start, column_start=start
                    ),
                )
        elif _use_sm70_qsa_request_segments(
            q[row_slice],
            k_cache,
            page_table,
            token_to_req[row_slice],
            query_positions[row_slice],
            sequence_lengths,
        ):
            scores = None
            if (
                world == 1
                and rows == chunk_rows
                and shared_key_scoring
                and batch_query_starts is not None
            ):
                from .qsa_shared_key import maybe_batched_decode_scores

                scores = maybe_batched_decode_scores(
                    q,
                    k_cache,
                    page_table,
                    batch_query_starts,
                    query_positions,
                    sequence_lengths,
                    compress_ratio,
                )
            if scores is None:
                scores = qsa_mqa_request_segments_paged(
                    q[row_slice],
                    k_cache,
                    page_table,
                    token_to_req[row_slice],
                    query_positions[row_slice],
                    sequence_lengths,
                    compress_ratio,
                    **shard_kwargs,
                )
            logits, visible_blocks = scores
            del scores
        else:
            logits, visible_blocks = qsa_mqa_paged(
                q[row_slice],
                k_cache,
                page_table,
                token_to_req[row_slice],
                query_positions[row_slice],
                sequence_lengths,
                compress_ratio,
                num_columns=paged_columns,
                shared_key_scoring=shared_key_scoring,
                **score_kwargs,
                **shard_kwargs,
            )
            topk_columns = paged_columns
        blocks = (
            blocks_buffer[row_slice]
            if tp_step
            else blocks_buffer[: row_end - row_start]
        )
        if compact_topk_expand is not None and logits.shape[1] >= 2048:
            compact_topk_expand(
                logits,
                visible_blocks,
                blocks,
                query_positions[row_slice],
                sequence_lengths,
                token_to_req[row_slice],
                out[row_slice],
                _SM70_QSA_MTP_TOPK,
            )
            del logits, visible_blocks
            logger.info_once("Using SM70 QSA compact Top-512 with token expansion.")
            continue
        use_cooperative_topk = (
            blocks.shape[0] <= 32
            and logits.stride(0) % 4 == 0
            and current_platform.has_device_capability(90)
            and not current_platform.is_device_capability_family(120)
        )
        owner_merge = (
            world > 1
            and row_end - row_start >= QSA_PREFILL_MIN_ROWS_PER_OWNER * world
            and any(a <= row_start and row_end <= b for a, b in prefill_ranges)
        )
        if fuse_shard_decode and not owner_merge:
            _select_and_merge_qsa_shard_decode(
                logits,
                visible_blocks,
                blocks,
                index_dcp_rank,
                compact_batch_topk,
                _SM70_QSA_MTP_TOPK
                and (compact_batch_topk or blocks.shape[0] in (5, 10)),
            )
        elif exact_topk:
            logger.info_once(
                "Using exact SM70 QSA lexicographic top-k "
                "(score descending, block index ascending)."
            )
            if compact_batch_topk:
                ops.qsa_lexicographic_topk_v154(
                    logits, visible_blocks, blocks, block_topk, _SM70_QSA_MTP_TOPK
                )
            elif _SM70_QSA_MTP_TOPK and blocks.shape[0] in (5, 10):
                torch.ops._C.qsa_lexicographic_topk(
                    logits, visible_blocks, blocks, block_topk, True
                )
                logger.info_once("Using exact SM70 MTP batch QSA selector.")
            else:
                _sm70_qsa_lexicographic_topk_op()(
                    logits, visible_blocks, blocks, block_topk
                )
        else:
            topk_op = (
                torch.ops._C.cooperative_topk
                if use_cooperative_topk
                else torch.ops._C.persistent_topk
            )
            topk_op(
                logits,
                visible_blocks,
                blocks,
                topk_workspace,
                block_topk,
                topk_columns,
            )
        if world > 1 and (not fuse_shard_decode or owner_merge):
            # Local columns -> global groups, merged across the DCP group.
            blocks = _merge_sharded_index_blocks(
                blocks,
                logits,
                visible_blocks,
                world,
                index_dcp_rank,
                block_topk,
                row_keys=(token_to_req[row_slice], query_positions[row_slice]),
                owner_merge=owner_merge,
            )
        # Drop this row chunk before allocating the next score matrix.
        del logits, visible_blocks
        if not tp_step:
            expand_qsa_block_indices_cuda(
                blocks,
                query_positions[row_slice],
                sequence_lengths,
                token_to_req[row_slice],
                compress_ratio,
                token_topk,
                out[row_slice],
            )
    if tp_step:
        # Collect compressed block IDs before expanding them to token indices.
        blocks_buffer[rows:].fill_(-1)
        gathered_blocks = tp_group.all_gather(blocks_buffer, dim=0)[: out.shape[0]]
        expand_qsa_block_indices_cuda(
            gathered_blocks,
            query_positions,
            sequence_lengths,
            token_to_req,
            compress_ratio,
            token_topk,
            out,
            folded8=tp_folded8,
            folded4=tp_folded4,
        )
    return out


def _use_qsa_shard_decode_fusion(q: torch.Tensor, world: int) -> bool:
    return (
        world == 4
        and envs.VLLM_QSA_INDEX_SHARD_FUSED_MERGE
        and not envs.VLLM_QSA_INDEX_SHARD_DEBUG
        and _SM70_QSA_TOPK_LIBRARY is None
        and is_forward_context_available()
        and get_forward_context().is_uniform_decode
        and torch.cuda.is_current_stream_capturing()
    )


def _select_and_merge_qsa_shard_decode(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    blocks: torch.Tensor,
    rank: int,
    v154: bool,
    decode_batch: bool,
) -> None:
    from vllm.distributed import get_tp_group

    packed = torch.empty(
        (blocks.shape[0], 2 * blocks.shape[1]), dtype=torch.int32, device=logits.device
    )
    ops.qsa_lexicographic_topk_pack(logits, lengths, packed, rank, v154, decode_batch)
    tp_group = get_tp_group()
    ca = getattr(tp_group.device_communicator, "ca_comm", None)
    if ca is None or not ca.try_sm70_qsa_shard_merge(packed, blocks):
        gathered = tp_group.all_gather(packed.unsqueeze(0), dim=0)
        ops.sm70_qsa_shard_merge(gathered, blocks)


_INDEX_SHARD_PAD_ID = torch.iinfo(torch.int32).max
# -inf; pads are excluded by group id and length, never by score.
_INDEX_SHARD_PAD_SCORE_BITS = -8388608  # 0xFF800000 as int32
_index_shard_merge_calls = 0


@triton.jit(do_not_specialize=["stride_values_row"])
def _index_shard_pack_or_map_kernel(
    indices_ptr,
    values_ptr,
    output_ptr,
    stride_indices_row,
    stride_indices_col,
    stride_values_row,
    stride_values_col,
    K: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    PACK: tl.constexpr,
    BLOCK: tl.constexpr,
    PAD_ID: tl.constexpr = _INDEX_SHARD_PAD_ID,
    PAD_SCORE_BITS: tl.constexpr = _INDEX_SHARD_PAD_SCORE_BITS,
):
    """Gather raw int32 words, either packing candidates or mapping positions."""
    row = tl.program_id(0)
    lane = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    index = tl.load(
        indices_ptr + row * stride_indices_row + lane * stride_indices_col,
        lane < K,
        other=-1,
    )
    valid = (lane < K) & (index >= 0)
    # Masked lanes never read unwritten logits, including an empty rank's col 0.
    value = tl.load(
        values_ptr + row * stride_values_row + tl.maximum(index, 0) * stride_values_col,
        valid,
        other=0,
    )
    if PACK:
        tl.store(
            output_ptr + row * (2 * K) + lane,
            tl.where(valid, value, PAD_SCORE_BITS),
            lane < K,
        )
        tl.store(
            output_ptr + row * (2 * K) + K + lane,
            tl.where(valid, index * WORLD + RANK, PAD_ID),
            lane < K,
        )
    else:
        tl.store(output_ptr + row * K + lane, tl.where(valid, value, -1), lane < K)


@triton.jit
def _index_shard_merge_kernel(
    gathered_ptr,
    scores_ptr,
    groups_ptr,
    lengths_ptr,
    stride_rank,
    stride_row,
    stride_col,
    K: tl.constexpr,
    WORLD: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
    RANK_BLOCK: tl.constexpr,
    PAD_ID: tl.constexpr = _INDEX_SHARD_PAD_ID,
    PAD_SCORE_BITS: tl.constexpr = _INDEX_SHARD_PAD_SCORE_BITS,
):
    row = tl.program_id(0)
    rank = tl.program_id(1)
    tile = tl.program_id(2)
    lane = tile * BLOCK + tl.arange(0, BLOCK)
    base = gathered_ptr + rank * stride_rank + row * stride_row
    group = tl.load(base + (K + lane) * stride_col, lane < K, other=PAD_ID)
    score = tl.load(base + lane * stride_col, lane < K, other=PAD_SCORE_BITS)
    position = lane
    for peer in tl.static_range(WORLD):
        if peer != rank:
            lo = tl.full((BLOCK,), 0, tl.int32)
            hi = tl.full((BLOCK,), K, tl.int32)
            for _ in range(SEARCH_STEPS):
                mid = (lo + hi) // 2
                other = tl.load(
                    gathered_ptr
                    + peer * stride_rank
                    + row * stride_row
                    + (K + mid) * stride_col,
                    (lane < K) & (mid < K),
                    other=PAD_ID,
                )
                before = (other < group) | ((other == group) & (peer < rank))
                advance = (mid < K) & before
                lo = tl.where(advance, mid + 1, lo)
                hi = tl.where(advance, hi, mid)
            position += lo
    tl.store(scores_ptr + row * (WORLD * K) + position, score, lane < K)
    tl.store(groups_ptr + row * (WORLD * K) + position, group, lane < K)

    if (rank == 0) & (tile == 0):
        # Lower_bound(INT32_MAX) is each list's valid prefix length. One CTA
        # writes the row sum, with no initialization, atomics or extra launch.
        peers = tl.arange(0, RANK_BLOCK)
        lo = tl.full((RANK_BLOCK,), 0, tl.int32)
        hi = tl.full((RANK_BLOCK,), K, tl.int32)
        for _ in range(SEARCH_STEPS):
            mid = (lo + hi) // 2
            other = tl.load(
                gathered_ptr
                + peers * stride_rank
                + row * stride_row
                + (K + mid) * stride_col,
                (peers < WORLD) & (mid < K),
                other=PAD_ID,
            )
            advance = (mid < K) & (other < PAD_ID)
            lo = tl.where(advance, mid + 1, lo)
            hi = tl.where(advance, hi, mid)
        tl.store(lengths_ptr + row, tl.sum(tl.where(peers < WORLD, lo, 0), 0))


def _pack_index_shard_candidates(
    blocks: torch.Tensor, logits: torch.Tensor, world: int, rank: int
) -> torch.Tensor:
    rows, k = blocks.shape
    # The kernel reads raw words with no bounds beyond these shapes; the torch
    # reference would raise on the same mistakes, so check them on the host.
    if blocks.dtype != torch.int32 or logits.dtype != torch.float32:
        raise TypeError("QSA shard pack expects int32 blocks and float32 logits")
    if logits.dim() != 2 or logits.shape[0] < rows or logits.device != blocks.device:
        raise ValueError("QSA shard pack needs logits rows for every selection row")
    packed = torch.empty((rows, 2 * k), dtype=torch.int32, device=blocks.device)
    _index_shard_pack_or_map_kernel[(rows, triton.cdiv(k, 128))](
        blocks,
        logits.view(torch.int32),
        packed,
        *blocks.stride(),
        *logits.stride(),
        k,
        world,
        rank,
        True,
        128,
    )
    return packed


def _sort_index_shard_candidates(
    gathered: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    world, rows, width = gathered.shape
    k = width // 2
    # Integer stores preserve every FP32 bit pattern, including signaling NaNs.
    scores = torch.empty((rows, world * k), dtype=torch.int32, device=gathered.device)
    groups = torch.empty_like(scores)
    lengths = torch.empty((rows,), dtype=torch.int32, device=gathered.device)
    _index_shard_merge_kernel[(rows, world, triton.cdiv(k, 128))](
        gathered,
        scores,
        groups,
        lengths,
        *gathered.stride(),
        k,
        world,
        k.bit_length(),
        128,
        triton.next_power_of_2(world),
    )
    return scores.view(torch.float32), groups, lengths


def _map_index_shard_positions(
    positions: torch.Tensor, groups: torch.Tensor
) -> torch.Tensor:
    rows, k = positions.shape
    # The kernel writes row * k + lane, so allocate a row-major output.
    merged = torch.empty((rows, k), dtype=torch.int32, device=positions.device)
    _index_shard_pack_or_map_kernel[(rows, triton.cdiv(k, 128))](
        positions,
        groups,
        merged,
        *positions.stride(),
        *groups.stride(),
        k,
        1,
        0,
        False,
        128,
    )
    return merged


def _check_index_shard_plan(
    rows: int,
    block_topk: int,
    world: int,
    row_keys: tuple[torch.Tensor, torch.Tensor] | None,
    all_gather: Callable[[torch.Tensor], torch.Tensor],
    owner_merge: bool,
) -> None:
    """Debug: fail if TP ranks are not merging the same rows in step.

    All-gathers a fixed [1, 7] int64 descriptor (per-process call index, rows,
    top-k, world, request and position checksums, and owner mode) before the
    candidate exchange. Host-synchronizing; skipped during CUDA graph capture.
    """
    global _index_shard_merge_calls
    _index_shard_merge_calls += 1
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return
    device = row_keys[0].device if row_keys is not None else None
    desc = torch.tensor(
        [_index_shard_merge_calls, rows, block_topk, world, 0, 0, int(owner_merge)],
        dtype=torch.int64,
        device=device,
    )
    if row_keys is not None:
        weights = torch.arange(1, rows + 1, dtype=torch.int64, device=device)
        for slot, key in ((4, row_keys[0]), (5, row_keys[1])):
            desc[slot] = (key[:rows].to(torch.int64) * weights).sum()
    seen = all_gather(desc.unsqueeze(0))
    if seen.shape != (world, 7) or not bool((seen == seen[:1]).all()):
        raise RuntimeError(
            "QSA indexer DCP shard ranks disagree before the candidate "
            "exchange (call, rows, top-k, world, request sum, position "
            f"sum, owner mode per rank): {seen.tolist()}"
        )


def _check_index_shard_local_order(blocks: torch.Tensor) -> None:
    """Debug: fail unless each row is ascending with -1 only at the tail.

    The fused merge relies on this order and would silently misplace
    candidates otherwise. Host-synchronizing; skipped during graph capture.
    """
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return
    valid = blocks >= 0
    pad_then_valid = (~valid[:, :-1]) & valid[:, 1:]
    not_ascending = valid[:, 1:] & (blocks[:, 1:] <= blocks[:, :-1])
    if bool(pad_then_valid.any()) or bool(not_ascending.any()):
        raise RuntimeError(
            "QSA shard merge needs ascending local columns with -1 only at "
            "the tail; set VLLM_QSA_INDEX_SHARD_FUSED_MERGE=0 to use the "
            "torch reference merge"
        )


def _merge_sharded_index_blocks(
    blocks: torch.Tensor,
    logits: torch.Tensor,
    visible_blocks: torch.Tensor,
    world: int,
    rank: int,
    block_topk: int,
    *,
    row_keys: tuple[torch.Tensor, torch.Tensor] | None = None,
    owner_merge: bool = False,
    all_gather: Callable[[torch.Tensor], torch.Tensor] | None = None,
    select: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, int], None]
    | None = None,
    use_triton: bool | None = None,
) -> torch.Tensor:
    """Merge rank-local top-k groups into the unsharded global selection.

    ``blocks`` holds this rank's selected local columns (ascending, -1 padded).
    Each candidate carries its own key: the FP32 score it was selected with
    and its global group ``column * world + rank``. All ranks all-gather the
    fixed-shape candidate rows, order them by global group (pads last), and
    rerun the same lexicographic top-k: its "lower position wins ties, emit
    positions ascending" rule then equals "lower global group wins, emit
    groups ascending". Every rank calls this with the same shapes, so the
    collective sequence stays aligned across the TP group. On large prefill
    chunks each TP rank instead receives a contiguous range of query rows
    from every rank, then all-gathers the selected int32 groups.

    The exact local selector emits increasing columns, hence each rank's
    global groups are already sorted. For candidate (rank r, offset j), its
    stable merged position is j plus each earlier rank's upper_bound(group)
    and each later rank's lower_bound(group). This also orders repeated pad
    ids by (rank, offset), exactly as argsort(stable=True) on rank-major input.
    Distinct candidates therefore write distinct positions covering [0, W*K).
    Scores move as int32 words throughout, and the valid prefix length is the
    sum of lower_bound(INT32_MAX) over ranks. Top-k sees identical score bits,
    positions and lengths, so both its tie-breaking and output are unchanged.

    By default only the SM70 exact-top-k path uses Triton, unless
    VLLM_QSA_INDEX_SHARD_FUSED_MERGE=0 selects the torch reference.
    ``use_triton=False`` retains the torch reference, and True allows
    interpreter testing with a supplied selector. The Triton merge requires
    every rank's ``blocks`` to be ascending with -1 only at the tail (the
    exact selector guarantees it; VLLM_QSA_INDEX_SHARD_DEBUG checks it). All
    production shapes are fixed, with no host sync.
    """
    del visible_blocks  # local lengths are already encoded by -1 padding
    rows = blocks.shape[0]
    if blocks.shape != (rows, block_topk):
        raise ValueError("QSA shard merge expects [rows, block_topk] selections")
    if use_triton is None:
        use_triton = (
            envs.VLLM_QSA_INDEX_SHARD_FUSED_MERGE
            and _use_sm70_qsa_lexicographic_topk(block_topk)
        )
    if use_triton and envs.VLLM_QSA_INDEX_SHARD_DEBUG:
        _check_index_shard_local_order(blocks)
    if use_triton:
        packed = _pack_index_shard_candidates(blocks, logits, world, rank)
    else:
        valid = blocks >= 0
        columns = blocks.clamp_min(0).long()
        # Fixed shape: -1 lanes gather column 0, which is in bounds but may be
        # unwritten when this rank sees no column; those bits are replaced by a
        # deterministic pad here and never leave this function.
        score_bits = torch.where(
            valid,
            torch.gather(logits[:rows], 1, columns).view(torch.int32),
            torch.full_like(blocks, _INDEX_SHARD_PAD_SCORE_BITS),
        )
        groups = torch.where(
            valid, blocks * world + rank, torch.full_like(blocks, _INDEX_SHARD_PAD_ID)
        )
        packed = torch.cat((score_bits, groups), dim=1)
    tp_group = None
    if all_gather is None:
        from vllm.distributed import get_tp_group

        tp_group = get_tp_group()
        all_gather = lambda t: tp_group.all_gather(t, dim=0)  # noqa: E731
    if envs.VLLM_QSA_INDEX_SHARD_DEBUG:
        _check_index_shard_plan(
            rows, block_topk, world, row_keys, all_gather, owner_merge
        )
    total_rows = rows
    if owner_merge:
        from vllm.distributed import get_tp_group

        rows = triton.cdiv(total_rows, world)
        padding = rows * world - total_rows
        if padding:
            # Pad with empty rows. Score words at pad IDs are never selected.
            packed = F.pad(packed, (0, 0, 0, padding), value=_INDEX_SHARD_PAD_ID)
        send = packed.view(world, rows, 2 * block_topk)
        gathered = torch.empty_like(send)
        # Equal splits by destination on send, source rank order on receive.
        get_tp_group().all_to_all(gathered, send)
    else:
        gathered = None
        if (
            tp_group is not None
            and world == 4
            and block_topk == 512
            and is_forward_context_available()
            and get_forward_context().is_uniform_decode
        ):
            ca = getattr(tp_group.device_communicator, "ca_comm", None)
            if ca is not None:
                gathered = ca.try_sm70_tp4_push_allgather(packed)
        if gathered is None:
            gathered = all_gather(packed.unsqueeze(0))
    if gathered.shape != (world, rows, 2 * block_topk):
        # Catches a local world/wrapper mismatch only: all_gather sizes its
        # output from this rank's input. Cross-rank row layout is checked by
        # VLLM_QSA_INDEX_SHARD_DEBUG; a rank that never arrives still hangs.
        raise RuntimeError(
            f"QSA indexer shard all-gather shape {tuple(gathered.shape)} != "
            f"{(world, rows, 2 * block_topk)}"
        )
    if use_triton:
        sorted_scores, sorted_groups, lengths = _sort_index_shard_candidates(gathered)
    else:
        cand_scores = (
            gathered[:, :, :block_topk]
            .permute(1, 0, 2)
            .reshape(rows, -1)
            .view(torch.float32)
        )
        cand_groups = gathered[:, :, block_topk:].permute(1, 0, 2).reshape(rows, -1)
        order = torch.argsort(cand_groups, dim=1, stable=True)
        sorted_groups = torch.gather(cand_groups, 1, order)
        sorted_scores = torch.gather(cand_scores, 1, order).contiguous()
        lengths = (sorted_groups != _INDEX_SHARD_PAD_ID).sum(dim=1, dtype=torch.int32)
    positions = torch.empty((rows, block_topk), dtype=torch.int32, device=blocks.device)
    if select is None:
        if not _use_sm70_qsa_lexicographic_topk(block_topk):
            raise RuntimeError("QSA indexer DCP sharding needs the exact SM70 top-k")
        if (
            _SM70_QSA_MTP_TOPK
            and 17 <= rows <= 64
            and world * block_topk <= 2304
            and _SM70_QSA_TOPK_LIBRARY is None
            and is_sm70_decode_graph_compiling()
        ):
            ops.qsa_lexicographic_topk_v154(
                sorted_scores, lengths, positions, block_topk, True
            )
        elif _SM70_QSA_MTP_TOPK and (
            rows in (5, 10) or (1 <= rows <= 16 and world * block_topk <= 2304)
        ):
            torch.ops._C.qsa_lexicographic_topk(
                sorted_scores, lengths, positions, block_topk, True
            )
        else:
            _sm70_qsa_lexicographic_topk_op()(
                sorted_scores, lengths, positions, block_topk
            )
    else:
        select(sorted_scores, lengths, positions, block_topk)
    if use_triton:
        merged = _map_index_shard_positions(positions, sorted_groups)
    else:
        merged = torch.gather(sorted_groups, 1, positions.clamp_min(0).long())
        merged = torch.where(positions >= 0, merged, torch.full_like(merged, -1))
    return all_gather(merged)[:total_rows] if owner_merge else merged


def qsa_gpu_history_workspace(
    rows: int, width: int, num_heads: int
) -> list[torch.Tensor]:
    from vllm.v1.worker.workspace import current_workspace_manager

    splits = rows * num_heads * triton.cdiv(width, 64)
    return current_workspace_manager().get_simultaneous(
        ((splits, 256), torch.float32), ((splits, 2), torch.float32)
    )


def qsa_gpu_history(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    table: torch.Tensor,
    requests: torch.Tensor,
    positions: torch.Tensor,
    lengths: torch.Tensor,
    out: torch.Tensor,
    gate: torch.Tensor | None,
    *,
    k_scale_cache: torch.Tensor | None = None,
    v_scale_cache: torch.Tensor | None = None,
) -> None:
    # 1Cat #1701 reads the original GPU cache table inside the split-K kernel.
    # Reuse the runner workspace for FP32 partial outputs and softmax state.
    partial, state = qsa_gpu_history_workspace(q.shape[0], indices.shape[1], q.shape[1])
    gate = gate.view_as(q) if gate is not None else None
    tail = (indices, table, requests, positions, lengths, out, gate, partial, state)
    native = torch.ops.vllm_sm70_qsa_device
    if k.dtype == torch.uint8:
        native.run_gpu_kv_nvfp4(q, k, v, k_scale_cache, v_scale_cache, *tail)
    elif k.dtype == torch.int8:
        native.run_gpu_kv_int8(q, k, v, k_scale_cache, v_scale_cache, *tail)
    else:
        native.run_gpu_kv_fp16(q, k, v, *tail)
    logger.info_once("Using SM70 native H%d QSA GPU history (%s).", q.shape[1], k.dtype)


def _qsa_xqa_page4_heads(heads: int, fp16_cache: bool) -> bool:
    """The query heads the page4 readers take."""
    return heads == 6 or (heads in (4, 8) and fp16_cache)


def _qsa_xqa_page4_rows(
    heads: int,
    rows: int,
    uint8_cache: bool,
    prefill: bool,
    tuning: Sm70QsaTuningConfig | None = None,
) -> bool:
    """Whether a batch of ``rows`` query rows takes the page4 readers."""
    return (heads != 8 or prefill) and (
        # H4 at any row count: whole groups of eight rows take the grouped
        # reader and the remaining rows the XQA reader. H8 prefill folds
        # to H4 and uses the same policy.
        heads in (4, 8)
        or rows >= sm70_qsa_tuning(tuning).xqa_page4_min_rows
        or (uint8_cache and rows > 16)
    )


def _qsa_xqa_page4_shape_supported(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor | None,
    sequence_lengths: torch.Tensor | None,
    allow_packed_pages: bool = False,
) -> bool:
    # DCP-sharded caches interleave the pages of several layers, so a layer's
    # page stride is a multiple of its own page. Page4 microblock addressing
    # only needs that stride in whole microblocks.
    page_numel = k_cache.shape[1] * 256 if k_cache.ndim == 4 else 0
    page_stride_supported = k_cache.stride(0) in (page_numel, 2 * page_numel) or (
        allow_packed_pages
        and k_cache.stride(0) >= 2 * page_numel
        and k_cache.stride(0) % (4 * 256) == 0
    )
    return (
        query_positions is not None
        and sequence_lengths is not None
        and q.dtype == torch.float16
        and k_cache.dtype == v_cache.dtype
        and k_cache.dtype in (torch.float16, torch.uint8)
        and q.device
        == k_cache.device
        == v_cache.device
        == logical_indices.device
        == block_table.device
        == token_to_req.device
        == query_positions.device
        == sequence_lengths.device
        and q.ndim == 3
        and q.shape[2] == 256
        and _qsa_xqa_page4_heads(q.shape[1], k_cache.dtype == torch.float16)
        and q.stride(2) == 1
        and k_cache.ndim == 4
        and v_cache.shape == k_cache.shape
        and k_cache.shape[2:] == (1, 256)
        and k_cache.shape[1] % 4 == 0
        and k_cache.stride(3) == v_cache.stride(3) == 1
        and k_cache.stride(1) == v_cache.stride(1) == 256
        and k_cache.stride(0) == v_cache.stride(0)
        and page_stride_supported
        and logical_indices.shape == (q.shape[0], 2051)
        and logical_indices.dtype == torch.int32
        and logical_indices.stride(1) == 1
        and block_table.ndim == 2
        and block_table.dtype == torch.int32
        and block_table.stride(1) == 1
        and token_to_req.shape == (q.shape[0],)
        and token_to_req.dtype == torch.int32
        and token_to_req.stride(0) == 1
        and query_positions.shape == (q.shape[0],)
        and query_positions.dtype == torch.int64
        and query_positions.stride(0) == 1
        and sequence_lengths.shape == (block_table.shape[0],)
        and sequence_lengths.dtype == torch.int32
        and sequence_lengths.stride(0) == 1
        and k_cache.shape[0] * (k_cache.stride(0) // (4 * 256))
        < _SM70_QSA_XQA_PAGE4_MARKER
    )


def _qsa_is_page4_prefill() -> bool:
    return is_forward_context_available() and bool(
        get_forward_context().additional_kwargs.get("qsa_has_prefill")
    )


def _qsa_page4_h8_pseudo_rows(
    q: torch.Tensor,
    indices: torch.Tensor,
    requests: torch.Tensor,
    positions: torch.Tensor,
    out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Both groups of four Q heads read the same KV head and selection.
    shape = (2 * q.shape[0], 4, 256)
    return (
        q.reshape(shape),
        indices.repeat_interleave(2, dim=0),
        requests.repeat_interleave(2, dim=0),
        positions.repeat_interleave(2, dim=0),
        out.view(shape),
    )


def _use_sm70_qsa_xqa_page4(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor | None,
    sequence_lengths: torch.Tensor | None,
) -> bool:
    return (
        _SM70_QSA_XQA_PAGE4
        and current_platform.is_device_capability(70)
        and _qsa_xqa_page4_rows(
            q.shape[1],
            q.shape[0],
            k_cache.dtype == torch.uint8,
            q.shape[1] != 8 or _qsa_is_page4_prefill(),
        )
        and _qsa_xqa_page4_shape_supported(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            query_positions,
            sequence_lengths,
        )
    )


def _qsa_xqa_page4_block_table(
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    num_cache_blocks: int,
    page_size: int,
    physical_page_stride: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if physical_page_stride is None:
        physical_page_stride = page_size // 4
    rows = logical_indices.shape[0]
    encoded_pages = torch.empty(
        (rows, _SM70_QSA_XQA_PAGE4_PAGES),
        dtype=torch.int64,
        device=logical_indices.device,
    )
    xqa_sequence_lengths = torch.empty(
        (rows,), dtype=torch.int32, device=logical_indices.device
    )
    _qsa_xqa_page4_table_kernel[(rows,)](
        logical_indices,
        block_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        encoded_pages,
        xqa_sequence_lengths,
        logical_indices.stride(0),
        block_table.stride(0),
        encoded_pages.stride(0),
        rows,
        num_cache_blocks,
        block_table.shape[0],
        PAGE_SIZE=page_size,
        PAGE_TABLE_WIDTH=block_table.shape[1],
        INDEX_WIDTH=logical_indices.shape[1],
        OUTPUT_PAGES=_SM70_QSA_XQA_PAGE4_PAGES,
        BLOCK_PAGES=1024,
        PHYSICAL_PAGE_STRIDE=physical_page_stride,
        num_warps=4,
    )
    sorted_pages = torch.sort(encoded_pages, dim=1).values
    physical_pages = torch.bitwise_and(
        sorted_pages,
        _SM70_QSA_XQA_PAGE4_MARKER - 1,
    ).to(torch.int32)
    return physical_pages, xqa_sequence_lengths


def _qsa_xqa_page4_workspace(
    q: torch.Tensor,
    num_partitions: int,
    partial_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    device_index = q.device.index if q.device.index is not None else -1
    stream_id = int(torch.cuda.current_stream(q.device).cuda_stream)
    key = (
        device_index,
        stream_id,
        q.shape[1],
        q.shape[2],
        num_partitions,
        partial_dtype,
    )
    workspace = _SM70_QSA_XQA_PAGE4_WORKSPACES.get(key)
    first_use = workspace is None
    rows = q.shape[0]
    if workspace is None or workspace[0] < rows:
        capture_rows = 0
        if first_use and is_forward_context_available():
            capture_rows = get_forward_context().max_cudagraph_capture_size
        capacity = max(rows, capture_rows)
        temporary_output = torch.empty(
            (capacity, q.shape[1], num_partitions, q.shape[2]),
            dtype=partial_dtype,
            device=q.device,
        )
        max_logits = torch.empty(
            (capacity, q.shape[1], num_partitions),
            dtype=torch.float32,
            device=q.device,
        )
        exp_sums = torch.empty_like(max_logits)
        # Fill on-device so allocation is valid during capture.
        active_num_partitions = torch.full(
            (1,), num_partitions, dtype=torch.int32, device=q.device
        )
        workspace = (
            capacity,
            temporary_output,
            max_logits,
            exp_sums,
            active_num_partitions,
        )
        # Target and draft capture on the same stream. Reserve the full graph
        # range on first use and keep its addresses when an eager batch is larger.
        if first_use:
            _SM70_QSA_XQA_PAGE4_WORKSPACES[key] = workspace
    _, temporary_output, max_logits, exp_sums, active_num_partitions = workspace
    return (
        temporary_output[:rows],
        max_logits[:rows],
        exp_sums[:rows],
        active_num_partitions,
    )


def _qsa_grouped_page4_capacity(n: int) -> int:
    """The grouped reader's cached buffers hold a power of two of ``n``."""
    return 1 << (n - 1).bit_length()


def _qsa_grouped_page4_slice_heads(heads: int) -> int:
    return 4 if heads == 4 else 6


def page4_grouped_workspace_bytes(
    rows: int,
    heads: int,
    *,
    dcp: bool = False,
    head_dim: int = 256,
    output_itemsize: int = 2,
    lpt: bool | None = None,
) -> dict[str, int]:
    """Device bytes the grouped page4 reader takes for one call of up to
    ``rows`` query rows of ``heads`` heads (DCP: the gathered heads): the
    codecs' largest route, by the shapes it allocates. No GPU needed.

    Without DCP, H8 prefill reads twice the rows as H4
    (``_qsa_page4_h8_pseudo_rows``, which copies the indices, requests and
    positions), and INT8 ``native_grouped`` pads the rows to eight (copying
    them again) and keeps query/output scratch
    (``_qsa_grouped_page4_scratch``). The plan workspace
    (``_qsa_grouped_page4_workspace``) holds pages, masks, sequence lengths
    and LSE for a power of two of eight-row groups. With DCP the readers
    take whole groups in slices of four or six heads: the FP16 wrapper
    copies each query slice, and native_grouped keeps FP16 query and FP32
    output scratch (INT8 prefill takes the rows reader, which needs neither;
    they are billed for the codecs that do). With LPT launch order
    (``lpt``, None: ``VLLM_SM70_QSA_GROUPED_LPT``) the DCP wrapper also
    holds reordered copies of the plan and the query, and each restored
    head slice's output and LSE lives into the next slice's call.
    """
    queries = _SM70_QSA_GROUPED_PAGE4_QUERIES
    if dcp:
        rows = rows // queries * queries
        sliced = _qsa_grouped_page4_slice_heads(heads)
        # The FP16 wrapper copies each head slice of the query
        # (``.contiguous()``) per call; native_grouped (H6/H12, a codec that
        # does not take the rows reader) keeps FP16 query and FP32 output
        # scratch per stream.
        copies = rows * sliced * head_dim * 2
        capacity = _qsa_grouped_page4_capacity(max(rows, 1))
        scratch = capacity * sliced * head_dim * (2 + 4)
        # Each slice's LSE is scaled into a new tensor before its copy out.
        reorder = rows * sliced * 4
        if envs.VLLM_SM70_QSA_GROUPED_LPT if lpt is None else lpt:
            groups = rows // queries
            reorder += (
                # _qsa_grouped_lpt_permute: the order (and argsort's own
                # int64 indices), pages, masks and lengths, the whole query.
                groups * (2 * 8 + 2 * 4 * _SM70_QSA_GROUPED_PAGE4_OUTPUT_PAGES + 4)
                + rows * heads * head_dim * 2
                # _qsa_grouped_lpt_restore: one slice's FP16 output and FP32
                # LSE, live beside the next slice's call.
                + rows * sliced * (head_dim * 2 + 4)
            )
    else:
        reorder = 0
        fold = heads == 8
        if fold:
            rows, heads = 2 * rows, 4
        rows = -(-rows // queries) * queries
        # int32 selection (2051 columns) and requests, int64 positions.
        copies = (2 if fold else 1) * rows * (4 * 2051 + 4 + 8)
        scratch = (
            _qsa_grouped_page4_capacity(rows)
            * _qsa_grouped_page4_slice_heads(heads)
            * head_dim
            * (2 + output_itemsize)
        )
    groups = _qsa_grouped_page4_capacity(max(rows // queries, 1))
    pages = _SM70_QSA_GROUPED_PAGE4_OUTPUT_PAGES
    return {
        "grouped_plan_workspace": groups
        * (2 * 4 * pages + 4 + 4 * queries * _qsa_grouped_page4_slice_heads(heads)),
        "grouped_scratch": scratch,
        "grouped_row_copies": copies,
        "grouped_reorder": reorder,
    }


def _qsa_grouped_page4_workspace(
    q: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    groups = q.shape[0] // _SM70_QSA_GROUPED_PAGE4_QUERIES
    device_index = q.device.index if q.device.index is not None else -1
    stream_id = int(torch.cuda.current_stream(q.device).cuda_stream)
    key = (device_index, stream_id, q.shape[1])
    workspace = _SM70_QSA_GROUPED_PAGE4_WORKSPACES.get(key)
    if workspace is None or workspace[0] < groups:
        capacity = _qsa_grouped_page4_capacity(groups)
        grouped_pages = torch.empty(
            (capacity, _SM70_QSA_GROUPED_PAGE4_OUTPUT_PAGES),
            dtype=torch.int32,
            device=q.device,
        )
        token_masks = torch.empty(
            (capacity, _SM70_QSA_GROUPED_PAGE4_OUTPUT_PAGES),
            dtype=torch.uint32,
            device=q.device,
        )
        grouped_sequence_lengths = torch.empty(
            (capacity,), dtype=torch.int32, device=q.device
        )
        lse = torch.empty(
            (capacity * _SM70_QSA_GROUPED_PAGE4_QUERIES, q.shape[1]),
            dtype=torch.float32,
            device=q.device,
        )
        workspace = (
            capacity,
            grouped_pages,
            token_masks,
            grouped_sequence_lengths,
            lse,
        )
        _SM70_QSA_GROUPED_PAGE4_WORKSPACES[key] = workspace
    _, grouped_pages, token_masks, grouped_sequence_lengths, lse = workspace
    return (
        grouped_pages[:groups],
        token_masks[:groups],
        grouped_sequence_lengths[:groups],
        lse[: q.shape[0]],
    )


def qsa_prefill_page4_workspace(rows: int, max_pages: int) -> list[torch.Tensor]:
    from vllm.v1.worker.workspace import current_workspace_manager

    groups = rows // 16
    return current_workspace_manager().get_simultaneous(
        ((groups, max_pages), torch.int32),
        ((groups, max_pages), torch.int64),
        ((groups,), torch.int32),
    )


def has_qsa_prefill_page4_int8_op() -> bool:
    return hasattr(
        torch.ops.vllm_sm70_fn_prefill, "qsa_sparse_page4_fwd_d256_int8_sm70"
    )


def _qsa_prefill_page4_int8_shape_supported(
    q,
    k,
    v,
    indices,
    table,
    requests,
    positions,
    lengths,
    out,
    sk,
    sv,
) -> bool:
    # This reader has its own INT8 contract; do not widen XQA eligibility.
    from .qsa_int8 import validate_planes

    try:
        validate_planes(q, k, v, sk, sv)
    except ValueError:
        return False
    return (
        q.shape[1:] == (4, 256)
        and k.shape[1] in (4, 16, 32)
        and k.shape[2:] == (1, 256)
        and sk.stride() == sv.stride()
        and sk.stride(0) >= k.shape[1]
        and sk.stride(1) == 1
        and sk.stride(2) > 0
        and k.shape[0] * (1 << (k.shape[1] // 4 - 1).bit_length()) < 2**31
        and k.data_ptr() % 8 == v.data_ptr() % 8 == 0
        and out.shape == q.shape
        and out.dtype == q.dtype
        and out.device == q.device
        and q.device
        == indices.device
        == table.device
        == requests.device
        == positions.device
        == lengths.device
        and indices.shape == (q.shape[0], 2051)
        and indices.dtype == torch.int32
        and indices.stride(1) == 1
        and table.ndim == 2
        and table.shape[0] == 1
        and table.dtype == torch.int32
        and table.stride(1) == 1
        and requests.shape == (q.shape[0],)
        and requests.dtype == torch.int32
        and requests.stride(0) == 1
        and positions.shape == (q.shape[0],)
        and positions.dtype == torch.int64
        and positions.stride(0) == 1
        and lengths.shape == (1,)
        and lengths.dtype == torch.int32
        and lengths.stride(0) == 1
    )


def qsa_sparse_prefill_sm70_page4(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    out: torch.Tensor,
    output_gate: torch.Tensor | None,
    max_seq_len: int,
    *,
    k_scale_cache: torch.Tensor | None = None,
    v_scale_cache: torch.Tensor | None = None,
) -> int:
    """Write complete Q16 groups; the caller handles any remaining rows."""
    rows = q.shape[0] // 16 * 16
    if (
        rows == 0
        or q.shape[1:] != (4, 256)
        or not q.is_contiguous()
        or not out.is_contiguous()
        or max_seq_len <= 0
        or torch.cuda.is_current_stream_capturing()
    ):
        return 0
    if k_cache.dtype == torch.int8:
        if not _qsa_prefill_page4_int8_shape_supported(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            query_positions,
            sequence_lengths,
            out,
            k_scale_cache,
            v_scale_cache,
        ):
            return 0
    elif k_cache.dtype != torch.float16 or not _qsa_xqa_page4_shape_supported(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        query_positions,
        sequence_lengths,
    ):
        return 0

    # Each group can contain up to 16 requests. The hash planner drops
    # entries when its table fills, so bound the union using live lengths.
    max_pages = triton.cdiv(max_seq_len, 4) * min(sequence_lengths.numel(), 16)
    if max_pages > QSA_PREFILL_PAGE4_MAX_PAGES:
        return 0
    use_small_hash = max_pages <= 3584
    pages, masks, lengths = qsa_prefill_page4_workspace(rows, max_pages)
    native = torch.ops.vllm_sm70_fn_prefill
    native.qsa_sparse_page4_plan_sm70(
        logical_indices[:rows],
        block_table,
        token_to_req[:rows],
        query_positions[:rows],
        sequence_lengths,
        pages,
        masks,
        lengths,
        k_cache.shape[1],
        k_cache.shape[0],
        16,
        use_small_hash,
    )
    if k_cache.dtype == torch.int8:
        native.qsa_sparse_page4_fwd_d256_int8_sm70(
            out[:rows],
            q[:rows],
            k_cache,
            v_cache,
            k_scale_cache,
            v_scale_cache,
            pages,
            masks,
            lengths,
            256**-0.5,
        )
    else:
        native.qsa_sparse_page4_fwd_d256_sm70(
            out[:rows], q[:rows], k_cache, v_cache, pages, masks, lengths, 256**-0.5
        )
    if output_gate is not None:
        _qsa_output_gate(out[:rows], output_gate[:rows].view_as(out[:rows]))
    logger.info_once(
        "Using native SM70 QSA page4 prefill (G=4, Q_GROUP=16, hash planner)."
    )
    return rows


def warmup_qsa_prefill_page4_int8(device: torch.device) -> None:
    """Prime both Q16 planners and the reader on the current lane stream."""
    # One private KV page and one query group keep the warmup independent of
    # the request block table, dummy metadata and the shared model KV cache.
    view = KVCacheView.bind(
        torch.zeros((1, 2, 16, 1, 260), dtype=torch.int8, device=device), INT8, 256
    )
    q = torch.zeros((16, 4, 256), dtype=torch.float16, device=device)
    out = torch.empty_like(q)
    selected = torch.full((16, 2051), -1, dtype=torch.int32, device=device)
    selected[:, :4] = torch.arange(4, dtype=torch.int32, device=device)
    table = torch.zeros((1, 1), dtype=torch.int32, device=device)
    requests = torch.zeros(16, dtype=torch.int32, device=device)
    positions = torch.arange(16, dtype=torch.int64, device=device)
    lengths = torch.full((1,), 16, dtype=torch.int32, device=device)
    for bound in (16, 4 * QSA_PREFILL_PAGE4_MAX_PAGES):
        qsa_sparse_prefill_sm70_page4(
            q,
            view.key,
            view.value,
            selected,
            table,
            requests,
            positions,
            lengths,
            out,
            q,
            bound,
            **view.scale_kwargs,
        )


def _qsa_grouped_page4_scratch(
    q: torch.Tensor, rows: int, output_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    heads = _qsa_grouped_page4_slice_heads(q.shape[1])
    # During capture, let the graph pool own these addresses. A later warmup
    # on the shared capture stream can grow and replace the eager allocation.
    if torch.cuda.is_current_stream_capturing():
        shape = (rows, heads, q.shape[2])
        return q.new_empty(shape), q.new_empty(shape, dtype=output_dtype)
    stream = int(torch.cuda.current_stream(q.device).cuda_stream)
    key = (q.device, stream, output_dtype, heads)
    scratch = _SM70_QSA_GROUPED_PAGE4_SCRATCH.get(key)
    if scratch is None or scratch[0].shape[0] < rows:
        capacity = _qsa_grouped_page4_capacity(rows)
        shape = (capacity, heads, q.shape[2])
        scratch = (
            torch.empty(shape, device=q.device, dtype=q.dtype),
            torch.empty(shape, device=q.device, dtype=output_dtype),
        )
        _SM70_QSA_GROUPED_PAGE4_SCRATCH[key] = scratch
    query, output = scratch
    return query[:rows], output[:rows]


def release_qsa_stream_workspaces(streams: set[int]) -> None:
    """Drop the page4 readers' buffers of the CUDA streams ``streams`` (a
    prefill lane's, once it shuts down)."""
    caches: tuple[dict[Any, Any], ...] = (
        _SM70_QSA_XQA_PAGE4_WORKSPACES,
        _SM70_QSA_GROUPED_PAGE4_SCRATCH,
        _SM70_QSA_GROUPED_PAGE4_WORKSPACES,
    )
    for cache in caches:
        for key in [key for key in cache if key[1] in streams]:
            del cache[key]


def _qsa_xqa_page4_physical_kv(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    microblock_stride = 4 * q.shape[2]
    if k_cache.stride(0) == k_cache.shape[1] * q.shape[2]:
        microblocks_per_cache_block = k_cache.shape[1] // 4
        physical_k_cache = k_cache.view(
            k_cache.shape[0] * microblocks_per_cache_block,
            4,
            1,
            q.shape[2],
        )
        physical_v_cache = v_cache.view_as(physical_k_cache)
    else:
        # The local FlashAttention ABI interleaves K and V inside every
        # physical cache block. The virtual page IDs carry that doubled block
        # stride, while this narrow view exposes a four-token page stride.
        physical_shape = (k_cache.shape[0], 4, 1, q.shape[2])
        physical_strides = (
            microblock_stride,
            q.shape[2],
            q.shape[2],
            1,
        )
        physical_k_cache = k_cache.as_strided(physical_shape, physical_strides)
        physical_v_cache = v_cache.as_strided(physical_shape, physical_strides)
    return physical_k_cache, physical_v_cache


def _qsa_grouped_page4_forward(
    flash_attn_v100_cuda,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    out: torch.Tensor,
    grouped_pages: torch.Tensor,
    token_masks: torch.Tensor,
    grouped_sequence_lengths: torch.Tensor,
    lse: torch.Tensor,
    softmax_scale: float,
    kv_cache_dtype: str,
    k_scale: float,
    v_scale: float,
) -> None:
    forward_args = (
        q,
        k_cache,
        v_cache,
        out,
        grouped_pages,
        token_masks,
        grouped_sequence_lengths,
        lse,
        softmax_scale,
    )
    abi_version = _qsa_grouped_page4_abi_version(flash_attn_v100_cuda)
    if abi_version >= 2:
        flash_attn_v100_cuda.grouped_sparse_page4_fwd(
            *forward_args,
            kv_cache_dtype,
            k_scale,
            v_scale,
        )
        return

    # ABI v1 only supports the original FP16 K/V contract. The route
    # eligibility check rejects quantized K/V before the planner runs.
    assert abi_version == 1 and kv_cache_dtype in ("auto", "float16")
    flash_attn_v100_cuda.grouped_sparse_page4_fwd(*forward_args)


def _qsa_grouped_page4_plan(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    flash_attn_v100_cuda,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plan grouped page4 microblocks; the plan does not depend on Q's values."""
    grouped_pages, token_masks, grouped_sequence_lengths, lse = (
        _qsa_grouped_page4_workspace(q)
    )
    physical_page_stride = k_cache.stride(0) // (4 * q.shape[2])
    flash_attn_v100_cuda.grouped_sparse_page4_plan_fwd(
        logical_indices,
        block_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        grouped_pages,
        token_masks,
        grouped_sequence_lengths,
        k_cache.shape[1],
        physical_page_stride,
        k_cache.shape[0],
    )
    if _SM70_QSA_GROUPED_PAD_FIX and q.shape[1] != 4:
        # H4 clears masked K/V rows in the grouped kernel.
        # W12: the planner pads each category to a multiple of 8 with
        # (physical microblock 0 = null block, mask 0) and counts the
        # padding in seq_len. The forward loads page 0's K/V for those
        # padded rows, sets P=0, but 0 * NaN survives the P@V MMA when page
        # 0 holds fp16 GDN state that decodes to E4M3 NaN (W8). Repoint
        # every mask==0 (padding) entry at this group's first real
        # microblock (column 0; real entries always carry a nonzero mask).
        # torch.where + copy_ has no host sync -> CUDA-graph capturable.
        grouped_pages.copy_(
            torch.where(token_masks == 0, grouped_pages[:, :1], grouped_pages)
        )
    return grouped_pages, token_masks, grouped_sequence_lengths, lse


def _qsa_sparse_paged_attention_sm70_grouped_page4(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    out: torch.Tensor,
    kv_cache_dtype: str,
    k_scale: float,
    v_scale: float,
    flash_attn_v100_cuda,
) -> torch.Tensor:
    grouped_pages, token_masks, grouped_sequence_lengths, lse = _qsa_grouped_page4_plan(
        q,
        k_cache,
        logical_indices,
        block_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        flash_attn_v100_cuda,
    )
    physical_k_cache, physical_v_cache = _qsa_xqa_page4_physical_kv(q, k_cache, v_cache)
    _qsa_grouped_page4_forward(
        flash_attn_v100_cuda,
        q,
        physical_k_cache,
        physical_v_cache,
        out,
        grouped_pages,
        token_masks,
        grouped_sequence_lengths,
        lse,
        q.shape[2] ** -0.5,
        kv_cache_dtype,
        k_scale,
        v_scale,
    )
    logger.info_once(
        "Using SM70 grouped QSA Flash-V100 page4 prefill route (rows=%d, groups=%d).",
        q.shape[0],
        q.shape[0] // _SM70_QSA_GROUPED_PAGE4_QUERIES,
    )
    return out


# VLLM_SM70_QSA_GROUPED_LPT (default off): launch grouped page4 CTAs in
# descending planned work. Bit-identical by construction: the kernel reads and
# writes only per-group data.
_SM70_QSA_GROUPED_LPT = envs.VLLM_SM70_QSA_GROUPED_LPT


def _qsa_grouped_lpt_permute(
    grouped_pages: torch.Tensor,
    token_masks: torch.Tensor,
    grouped_sequence_lengths: torch.Tensor,
    q_rows: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reorder groups by planned length, longest first (no host sync)."""
    groups = grouped_sequence_lengths.shape[0]
    order = torch.argsort(grouped_sequence_lengths, descending=True, stable=True)
    q_perm = (
        q_rows.reshape(groups, _SM70_QSA_GROUPED_PAGE4_QUERIES, *q_rows.shape[1:])
        .index_select(0, order)
        .reshape(q_rows.shape)
    )
    return (
        order,
        grouped_pages.index_select(0, order),
        # uint32 index kernels are not available on every backend; move the
        # bits through an int32 view instead.
        token_masks.view(torch.int32).index_select(0, order).view(token_masks.dtype),
        grouped_sequence_lengths.index_select(0, order),
        q_perm,
    )


def _qsa_grouped_lpt_restore(
    order: torch.Tensor, out: torch.Tensor, lse: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Put per-group outputs written in launch order back in row order."""
    groups = order.shape[0]
    q = _SM70_QSA_GROUPED_PAGE4_QUERIES
    restored_out = torch.empty_like(out)
    restored_out.view(groups, q, *out.shape[1:]).index_copy_(
        0, order, out.view(groups, q, *out.shape[1:])
    )
    restored_lse = torch.empty_like(lse)
    restored_lse.view(groups, q, *lse.shape[1:]).index_copy_(
        0, order, lse.view(groups, q, *lse.shape[1:])
    )
    return restored_out, restored_lse


# Caches whose readers live in qsa_int8.
_QSA_INT8_CODECS = (INT8, FP8_E4M3_PER_TOKEN_HEAD)


def reserve_qsa_prefill_workspaces(
    rows: int,
    heads: int,
    kv_cache_dtype: str,
    out_dtype: torch.dtype,
    device: torch.device,
    *,
    dcp: bool,
    local_width: int | None = None,
    width: int = 2051,
    tuning: Sm70QsaTuningConfig | None = None,
    unflagged_rows: int,
) -> None:
    """Create the current stream's workspaces the native readers take for a
    batch of up to ``rows`` query rows of ``heads`` heads: those of
    ``qsa_sparse_paged_attention`` or, with ``dcp``, of
    ``qsa_dcp_sparse_paged_attention_sm70_grouped_page4`` (the gathered
    heads; ``local_width`` and ``width`` as it is given them).
    ``unflagged_rows``: the largest batch read without the prefill flag or
    inside a capture (a decode step, a captured size)."""
    codec = resolve_kv_codec(kv_cache_dtype)
    if codec not in _QSA_INT8_CODECS:
        _reserve_fp16_grouped_page4(
            rows, heads, kv_cache_dtype, device, dcp, local_width, width, tuning
        )
        return
    from .qsa_int8 import reserve_dcp_grouped, reserve_sparse_attention

    if dcp:
        reserve_dcp_grouped(
            rows, heads, out_dtype, device, codec=codec, unflagged_rows=unflagged_rows
        )
    else:
        reserve_sparse_attention(rows, heads, out_dtype, device, codec=codec)


def _qsa_dcp_grouped_page4_heads(
    q_heads: int, fp16_cache: bool, local_width: int | None, width: int
) -> int:
    """The head slice the DCP grouped route plans for (it takes the gathered
    heads when they are a multiple of it)."""
    # The planner reads whole four-column groups only, so the four-head route
    # needs every selected column inside them (interleave 4 keeps all 2051).
    if (
        q_heads % 6
        and fp16_cache
        and local_width is not None
        and local_width <= width // 4 * 4
    ):
        return 4
    return 6


def _reserve_grouped_page4_plan(rows: int, heads: int, device: torch.device) -> None:
    """Create the current stream's grouped page4 plan workspace for up to
    ``rows`` query rows of ``heads`` heads (it depends on the shape only)."""
    rows = rows // _SM70_QSA_GROUPED_PAGE4_QUERIES * _SM70_QSA_GROUPED_PAGE4_QUERIES
    if rows:
        q = torch.empty((), dtype=torch.float16, device=device)
        _qsa_grouped_page4_workspace(q.expand(rows, heads, 256))


def _reserve_fp16_grouped_page4(
    rows: int,
    heads: int,
    kv_cache_dtype: str,
    device: torch.device,
    dcp: bool,
    local_width: int | None,
    width: int,
    tuning: Sm70QsaTuningConfig | None,
) -> None:
    """The grouped page4 plan of the FP16 and scalar E4M3 caches' readers
    (no scratch: the query goes in as is): of
    ``qsa_dcp_sparse_paged_attention_sm70_grouped_page4`` with ``dcp``, else
    of ``qsa_sparse_paged_attention`` for a prefill batch."""
    if not (
        _SM70_QSA_XQA_PAGE4
        and _SM70_QSA_GROUPED_PAGE4
        and current_platform.is_device_capability(70)
    ):
        return
    fp16 = resolve_kv_codec(kv_cache_dtype) is FP16
    e4m3 = kv_cache_dtype in ("fp8", "fp8_e4m3")
    if not (fp16 or e4m3):
        return
    if dcp:
        sliced = _qsa_dcp_grouped_page4_heads(heads, fp16, local_width, width)
        if heads % sliced or rows < _SM70_QSA_DCP_GROUPED_PAGE4_MIN_ROWS:
            return
        heads = sliced
    else:
        if not (
            _qsa_xqa_page4_heads(heads, fp16)
            and _qsa_xqa_page4_rows(heads, rows, e4m3, True, tuning)
        ):
            return
        if heads == 8:
            # _qsa_page4_h8_pseudo_rows: twice the rows of H4.
            rows, heads = 2 * rows, 4
    try:
        from flash_attn_v100.flash_attn_interface import flash_attn_v100_cuda
    except ImportError:
        return
    if _qsa_grouped_page4_supported(
        flash_attn_v100_cuda, "fp8_e4m3" if e4m3 else "auto"
    ):
        _reserve_grouped_page4_plan(rows, heads, device)


def qsa_dcp_sparse_paged_attention_sm70_grouped_page4(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    local_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    kv_cache_dtype: str,
    k_scale: float,
    v_scale: float,
    k_scale_cache: torch.Tensor | None = None,
    v_scale_cache: torch.Tensor | None = None,
    *,
    local_width: int | None = None,
) -> int:
    """Run a QSA DCP batch through its native prefill route.

    ``q`` holds the gathered heads of every DCP rank and ``local_indices`` this
    rank's compacted selection at the full 2051-column width. INT8 row prefill
    reads only the first ``local_width`` columns and processes every row.
    Grouped page4 shares one plan across the head slices. Localized IDs
    already enforce causality, so both routes use the local capacity as the
    visibility bound.

    Writes FP32 ``out`` and base-2 ``lse`` (-inf for rows without a local
    token), as the Triton route does. Returns the number of rows written.
    Grouped page4 writes a multiple of eight rows. The caller runs the
    remaining rows through ``qsa_sparse_paged_attention``.
    """
    codec = resolve_kv_codec(kv_cache_dtype)
    if codec in _QSA_INT8_CODECS:
        from .qsa_int8 import dcp_grouped

        return dcp_grouped(
            q,
            k_cache,
            v_cache,
            local_indices,
            block_table,
            token_to_req,
            out,
            lse,
            k_scale_cache,
            v_scale_cache,
            codec=codec,
            local_width=local_width,
        )

    if q.ndim != 3:
        return 0
    heads = _qsa_dcp_grouped_page4_heads(
        q.shape[1],
        codec is FP16 and k_cache.dtype == torch.float16,
        local_width,
        local_indices.shape[1],
    )
    group = _SM70_QSA_GROUPED_PAGE4_QUERIES
    rows = q.shape[0] // group * group
    if not (
        _SM70_QSA_XQA_PAGE4
        and _SM70_QSA_GROUPED_PAGE4
        and rows >= _SM70_QSA_DCP_GROUPED_PAGE4_MIN_ROWS
        and q.shape[1] % heads == 0
        and out.shape == q.shape
        and out.dtype == torch.float32
        and lse.shape == q.shape[:2]
        # The planner rejects strided metadata; fall back instead.
        and local_indices.is_contiguous()
        and block_table.is_contiguous()
        and current_platform.is_device_capability(70)
    ):
        return 0
    try:
        from flash_attn_v100.flash_attn_interface import flash_attn_v100_cuda
    except ImportError:
        return 0
    kv_cache_dtype = "fp8_e4m3" if kv_cache_dtype in ("fp8", "fp8_e4m3") else "auto"
    if not _qsa_grouped_page4_supported(flash_attn_v100_cuda, kv_cache_dtype):
        return 0
    capacity = block_table.shape[1] * k_cache.shape[1]
    query_positions = torch.full(
        (rows,), capacity - 1, dtype=torch.int64, device=q.device
    )
    sequence_lengths = torch.full(
        (block_table.shape[0],), capacity, dtype=torch.int32, device=q.device
    )
    q_slice = q[:rows, :heads]
    if not _qsa_xqa_page4_shape_supported(
        q_slice,
        k_cache,
        v_cache,
        local_indices[:rows],
        block_table,
        token_to_req[:rows],
        query_positions,
        sequence_lengths,
        allow_packed_pages=True,
    ):
        return 0

    grouped_pages, token_masks, grouped_sequence_lengths, slice_lse = (
        _qsa_grouped_page4_plan(
            q_slice,
            k_cache,
            local_indices[:rows],
            block_table,
            token_to_req[:rows],
            query_positions,
            sequence_lengths,
            flash_attn_v100_cuda,
        )
    )
    physical_k_cache, physical_v_cache = _qsa_xqa_page4_physical_kv(
        q_slice, k_cache, v_cache
    )
    q_rows = q[:rows]
    order = None
    if _SM70_QSA_GROUPED_LPT:
        # Launch the heaviest groups first (longest-processing-time order) to
        # shorten the last wave. Each group's inputs move together and its
        # outputs move back, so every group computes exactly what it did.
        order, grouped_pages, token_masks, grouped_sequence_lengths, q_rows = (
            _qsa_grouped_lpt_permute(
                grouped_pages, token_masks, grouped_sequence_lengths, q_rows
            )
        )
    slice_out = torch.empty(q_slice.shape, dtype=torch.float16, device=q.device)
    for head in range(0, q.shape[1], heads):
        _qsa_grouped_page4_forward(
            flash_attn_v100_cuda,
            q_rows[:, head : head + heads].contiguous(),
            physical_k_cache,
            physical_v_cache,
            slice_out,
            grouped_pages,
            token_masks,
            grouped_sequence_lengths,
            slice_lse,
            q.shape[2] ** -0.5,
            kv_cache_dtype,
            k_scale,
            v_scale,
        )
        head_out, head_lse = slice_out, slice_lse[:rows]
        if order is not None:
            head_out, head_lse = _qsa_grouped_lpt_restore(order, slice_out, head_lse)
        out[:rows, head : head + heads].copy_(head_out)
        # The kernel writes natural-log LSE and -1e30 for rows without keys.
        lse[:rows, head : head + heads].copy_(
            (head_lse * math.log2(math.e)).masked_fill_(head_lse <= -1.0e29, -math.inf)
        )
    logger.info_once(
        "Using SM70 grouped QSA Flash-V100 page4 route for DCP-local attention "
        "(rows=%d, heads=%d).",
        rows,
        q.shape[1],
    )
    return rows


def _qsa_sparse_paged_attention_sm70_xqa_page4_batch(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    out: torch.Tensor,
    kv_cache_dtype: str,
    k_scale: float,
    v_scale: float,
    flash_attn_v100_cuda,
) -> torch.Tensor:
    virtual_block_table, xqa_sequence_lengths = _qsa_xqa_page4_block_table(
        logical_indices,
        block_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        k_cache.shape[0],
        k_cache.shape[1],
        k_cache.stride(0) // (4 * q.shape[2]),
    )
    # Generic E4M3 G6 XQA supports P256 for virtual page4 caches. Its P1024
    # specialization is restricted to the page1568 layout. Use P256 for H4
    # decode as well to expose more context partitions in small batches.
    partition_size = (
        256
        if kv_cache_dtype == "fp8_e4m3" or q.shape[1] == 4
        else _SM70_QSA_XQA_PAGE4_PARTITION
    )
    num_partitions = math.ceil(logical_indices.shape[1] / partition_size)
    partial_dtype = torch.float32 if kv_cache_dtype == "fp8_e4m3" else torch.float16
    temporary_output, max_logits, exp_sums, active_num_partitions = (
        _qsa_xqa_page4_workspace(q, num_partitions, partial_dtype)
    )
    physical_k_cache, physical_v_cache = _qsa_xqa_page4_physical_kv(q, k_cache, v_cache)
    flash_attn_v100_cuda.decode_paged_xqa_fwd(
        q,
        physical_k_cache,
        physical_v_cache,
        out,
        virtual_block_table,
        xqa_sequence_lengths,
        temporary_output,
        max_logits,
        exp_sums,
        active_num_partitions,
        q.shape[2] ** -0.5,
        partition_size,
        num_partitions,
        kv_cache_dtype,
        k_scale,
        v_scale,
        -1,
        -1,
        0,
    )
    logger.info_once(
        "Using SM70 QSA Flash-V100 XQA page4 prefill route (rows=%d, partitions=%d).",
        q.shape[0],
        num_partitions,
    )
    return out


def _qsa_sparse_paged_attention_sm70_xqa_page4(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    out: torch.Tensor,
    kv_cache_dtype: str,
    k_scale: float,
    v_scale: float,
) -> torch.Tensor | None:
    if q.shape[1] == 8:
        q4, indices, requests, positions, out4 = _qsa_page4_h8_pseudo_rows(
            q, logical_indices, token_to_req, query_positions, out
        )
        result = _qsa_sparse_paged_attention_sm70_xqa_page4(
            q4,
            k_cache,
            v_cache,
            indices,
            block_table,
            requests,
            positions,
            sequence_lengths,
            out4,
            kv_cache_dtype,
            k_scale,
            v_scale,
        )
        return out if result is not None else None

    try:
        from flash_attn_v100.flash_attn_interface import flash_attn_v100_cuda
    except ImportError:
        logger.warning_once(
            "SM70 QSA page4 XQA route is unavailable because Flash-V100 "
            "could not be imported; using Triton sparse attention."
        )
        return None
    if not hasattr(flash_attn_v100_cuda, "decode_paged_xqa_fwd"):
        logger.warning_once(
            "SM70 QSA page4 XQA route is unavailable in this Flash-V100 build; "
            "using Triton sparse attention."
        )
        return None

    grouped_enabled = _SM70_QSA_GROUPED_PAGE4 and _qsa_grouped_page4_supported(
        flash_attn_v100_cuda, kv_cache_dtype
    )
    # The grouped planner derives its tail mask from the current position.
    # Later MTP steps can carry the first step's shorter selection.
    reuses_selection = (
        is_forward_context_available()
        and get_forward_context().additional_kwargs.get("qsa_reuses_mtp_selection")
    )
    if (
        reuses_selection
        and kv_cache_dtype == "fp8_e4m3"
        and q.shape[0] > 1
        and not envs.VLLM_FLASH_V100_E4M3_BATCH_XQA
    ):
        # Scalar XQA only accepts one row. Triton reads the retained indices.
        return None
    h4_draft_decode = (
        q.shape[1] == 4
        and is_forward_context_available()
        and get_forward_context().additional_kwargs.get("sm70_qsa_draft_decode")
    )
    if grouped_enabled and not reuses_selection and not h4_draft_decode:
        grouped_rows = (
            q.shape[0] // _SM70_QSA_GROUPED_PAGE4_QUERIES
        ) * _SM70_QSA_GROUPED_PAGE4_QUERIES
        if grouped_rows:
            _qsa_sparse_paged_attention_sm70_grouped_page4(
                q[:grouped_rows],
                k_cache,
                v_cache,
                logical_indices[:grouped_rows],
                block_table,
                token_to_req[:grouped_rows],
                query_positions[:grouped_rows],
                sequence_lengths,
                out[:grouped_rows],
                kv_cache_dtype,
                k_scale,
                v_scale,
                flash_attn_v100_cuda,
            )
        if grouped_rows == q.shape[0]:
            return out

        logger.info_once(
            "Splitting a non-grouped page4 batch across grouped/XQA routes "
            "(rows=%d, grouped_rows=%d, kv_cache_dtype=%s).",
            q.shape[0],
            grouped_rows,
            kv_cache_dtype,
        )
        _qsa_sparse_paged_attention_sm70_xqa_page4_batch(
            q[grouped_rows:],
            k_cache,
            v_cache,
            logical_indices[grouped_rows:],
            block_table,
            token_to_req[grouped_rows:],
            query_positions[grouped_rows:],
            sequence_lengths,
            out[grouped_rows:],
            kv_cache_dtype,
            k_scale,
            v_scale,
            flash_attn_v100_cuda,
        )
        return out

    if kv_cache_dtype == "fp8_e4m3" and q.shape[0] > 16:
        # The generic E4M3 XQA kernel accepts at most 16 query rows. Scheduler
        # iterations can mix a large prefill (or catch-up chunk) with decode
        # rows. If an older Flash-V100 build lacks the quantized grouped ABI,
        # retain correctness by slicing the work into supported XQA batches.
        # This avoids both an invalid B>16 launch and the larger Triton split-K
        # fallback workspace.
        logger.info_once(
            "Splitting an E4M3 page4 batch across supported XQA launches "
            "because this Flash-V100 build lacks the quantized grouped ABI "
            "(rows=%d).",
            q.shape[0],
        )
        for row_start in range(0, q.shape[0], 16):
            row_end = min(row_start + 16, q.shape[0])
            _qsa_sparse_paged_attention_sm70_xqa_page4_batch(
                q[row_start:row_end],
                k_cache,
                v_cache,
                logical_indices[row_start:row_end],
                block_table,
                token_to_req[row_start:row_end],
                query_positions[row_start:row_end],
                sequence_lengths,
                out[row_start:row_end],
                kv_cache_dtype,
                k_scale,
                v_scale,
                flash_attn_v100_cuda,
            )
        return out

    return _qsa_sparse_paged_attention_sm70_xqa_page4_batch(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        out,
        kv_cache_dtype,
        k_scale,
        v_scale,
        flash_attn_v100_cuda,
    )


def _use_sm70_qsa_resolved_indices(q, k_cache, indices, kv_cache_dtype):
    """Admit only the measured checkpoint-FP16 M1 TP4 cache geometry."""
    return bool(
        current_platform.is_device_capability(70)
        and q.shape == (1, 6, 256)
        and q.dtype == k_cache.dtype == torch.float16
        and k_cache.shape[1:] == (400, 1, 256)
        and k_cache.shape[0] * 400 < 2**31
        and indices.shape == (1, 2051)
        and indices.dtype == torch.int32
        and kv_cache_dtype in ("auto", "float16")
    )


def qsa_e4m3_capability_reason(dtype: torch.dtype) -> str | None:
    """Software E4M3 decode uses the tensor-core dtype of the query."""
    if not current_platform.is_cuda() or not current_platform.has_device_capability(70):
        return "requires CUDA tensor cores with compute capability at least 7.0"
    if dtype == torch.float16:
        return None
    if dtype == torch.bfloat16 and current_platform.has_device_capability(80):
        return None
    return "requires FP16 activations, or native BF16 tensor cores"


def nvfp4_plan_workspace(rows: int, group_heads: int) -> list[torch.Tensor]:
    """Use the runner's stream-local scratch, also reserved before graph capture."""
    from vllm.v1.worker.workspace import current_workspace_manager

    q_group = 16 if group_heads == 4 else 8
    groups = (rows + q_group - 1) // q_group
    # Up to 512 pages per row plus three tail tokens. An overflowed
    # remapped partial page can emit one mask per valid tail token.
    shape = (groups, q_group * 515)
    return current_workspace_manager().get_simultaneous(
        (shape, torch.int32),
        (shape, torch.int64 if q_group == 16 else torch.uint32),
        ((groups,), torch.int32),
    )


def qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor | None = None,
    output_gate: torch.Tensor | None = None,
    query_positions: torch.Tensor | None = None,
    sequence_lengths: torch.Tensor | None = None,
    kv_cache_dtype: str = "auto",
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    lse: torch.Tensor | None = None,
    k_scale_cache: torch.Tensor | None = None,
    v_scale_cache: torch.Tensor | None = None,
    compacted_indices: bool = False,
    single_row_requests: bool = False,
) -> torch.Tensor:
    """Run sparse GQA, optionally returning base-2 LSE for a cross-rank merge.

    LSE callers may supply FP32 output to avoid rounding each rank's partial
    result. Apply output gating after the cross-rank merge, not per rank.
    Compacted rows hold selected indices at the front, followed by -1 padding.
    """

    codec = resolve_kv_codec(kv_cache_dtype)
    if codec in _QSA_INT8_CODECS:
        from .qsa_int8 import sparse_attention

        return sparse_attention(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            out,
            output_gate,
            query_positions,
            sequence_lengths,
            k_scale_cache,
            v_scale_cache,
            lse,
            codec=codec,
            compacted_indices=compacted_indices,
            single_row_requests=single_row_requests,
        )

    if not q.is_cuda or not HAS_TRITON:
        raise RuntimeError("paged QSA sparse attention requires CUDA and Triton")
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA sparse attention received invalid Q/K/V shapes")
    if logical_indices.ndim != 2 or logical_indices.shape[0] != q.shape[0]:
        raise ValueError("QSA indices must have one row per query")
    if token_to_req.shape != (q.shape[0],) or block_table.ndim != 2:
        raise ValueError("QSA sparse attention metadata has invalid shapes")
    if not all(k_cache.shape[:3]) or not all(block_table.shape):
        raise ValueError("QSA sparse attention cache and block table must be nonempty")
    if logical_indices.shape[1] <= 0:
        raise ValueError("QSA sparse attention requires a positive selection width")
    k_head_dim = k_cache.shape[3] * (2 if kv_cache_dtype == "nvfp4" else 1)
    if q.shape[2] != k_head_dim or q.shape[1] % k_cache.shape[2]:
        raise ValueError("QSA sparse attention requires valid grouped-query heads")
    head_dim = q.shape[2]
    assert head_dim >= 16 and (head_dim & (head_dim - 1)) == 0
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("QSA sparse attention requires FP16 or BF16 queries")
    kv_e4m3 = kv_cache_dtype in ("fp8", "fp8_e4m3")
    if kv_e4m3:
        if k_cache.dtype != torch.uint8 or v_cache.dtype != torch.uint8:
            raise ValueError("QSA E4M3 K/V caches must use uint8 storage")
        if not math.isfinite(k_scale) or not math.isfinite(v_scale):
            raise ValueError("QSA E4M3 K/V scales must be finite")
        if k_scale <= 0.0 or v_scale <= 0.0:
            raise ValueError("QSA E4M3 K/V scales must be positive")
    elif kv_cache_dtype == "nvfp4":
        if k_cache.dtype != torch.uint8 or v_cache.dtype != torch.uint8:
            raise ValueError("QSA NVFP4 K/V caches must use uint8 storage")
    else:
        if kv_cache_dtype not in ("auto", "float16", "bfloat16"):
            raise ValueError(f"Unsupported QSA K/V cache dtype: {kv_cache_dtype}")
        if q.dtype != k_cache.dtype or q.dtype != v_cache.dtype:
            raise ValueError("QSA unquantized K/V caches must match query dtype")
    assert logical_indices.dtype == block_table.dtype == torch.int32
    assert token_to_req.dtype == torch.int32
    assert q.device == k_cache.device == v_cache.device
    assert q.device == logical_indices.device == block_table.device
    assert q.device == token_to_req.device
    assert q.stride(2) == k_cache.stride(3) == v_cache.stride(3) == 1
    assert logical_indices.stride(1) == block_table.stride(1) == 1
    assert token_to_req.stride(0) == 1
    if out is None:
        out = torch.empty_like(q)
    if out.shape != q.shape:
        raise ValueError("QSA sparse output must match its query")
    allowed_output_dtypes = (q.dtype, torch.float32) if lse is not None else (q.dtype,)
    assert out.dtype in allowed_output_dtypes and out.device == q.device
    assert out.stride(2) == 1
    if lse is not None:
        if (
            lse.shape != q.shape[:2]
            or lse.dtype != torch.float32
            or lse.device != q.device
            or not lse.is_contiguous()
        ):
            raise ValueError("QSA LSE requires contiguous FP32 [rows, heads] output")
        if output_gate is not None:
            raise ValueError(
                "QSA DCP must apply its gate after merging partial outputs"
            )
    output_gate_view = output_gate.view_as(q) if output_gate is not None else None
    if output_gate_view is not None:
        if output_gate_view.dtype != q.dtype or output_gate_view.device != q.device:
            raise ValueError("QSA output gate must match the query dtype and device")
        if output_gate_view.stride(2) != 1:
            raise ValueError("QSA output gate must be contiguous in head dimension")
    if not q.shape[0]:
        return out

    if kv_cache_dtype == "nvfp4":
        if (
            lse is not None
            or query_positions is None
            or sequence_lengths is None
            or logical_indices.shape[1] > 2052
        ):
            # The generic reader would treat 128 packed bytes as 256 values.
            raise NotImplementedError("NVFP4 requires the SM70 D256 page4 reader")
        if k_scale_cache is None or v_scale_cache is None:
            raise ValueError("QSA NVFP4 planar K/V caches require group scale views")
        group_heads = q.shape[1] // k_cache.shape[2]
        q_group = 16 if group_heads == 4 else 8
        m_orig = q.shape[0]
        pad_m = ((m_orig + q_group - 1) // q_group) * q_group
        q = q.contiguous()
        q_in = (
            q
            if pad_m == m_orig
            else torch.nn.functional.pad(q, (0, 0, 0, 0, 0, pad_m - m_orig))
        )
        idx_in = (
            logical_indices
            if pad_m == m_orig
            else torch.nn.functional.pad(
                logical_indices, (0, 0, 0, pad_m - m_orig), value=-1
            )
        )
        req_in = (
            token_to_req
            if pad_m == m_orig
            else torch.nn.functional.pad(token_to_req, (0, pad_m - m_orig), value=0)
        )
        pos_in = (
            query_positions
            if pad_m == m_orig
            else torch.nn.functional.pad(query_positions, (0, pad_m - m_orig), value=0)
        )
        out_buf = (
            out if pad_m == m_orig and out.is_contiguous() else torch.empty_like(q_in)
        )
        pages, masks, g_lens = nvfp4_plan_workspace(pad_m, group_heads)
        torch.ops.vllm_sm70_fn_prefill.qsa_sparse_page4_plan_sm70(
            idx_in,
            block_table,
            req_in,
            pos_in,
            sequence_lengths,
            pages,
            masks,
            g_lens,
            int(k_cache.shape[1]),
            int(k_cache.shape[0]),
            int(q_group),
            False,
        )
        torch.ops.vllm_sm70_fn_prefill.qsa_sparse_page4_fwd_d256_nvfp4_sm70(
            out_buf,
            q_in,
            k_cache,
            v_cache,
            k_scale_cache,
            v_scale_cache,
            pages,
            masks,
            g_lens,
            float(q.shape[2] ** -0.5),
        )
        if out_buf is not out:
            out.copy_(out_buf[:m_orig])
        if output_gate_view is not None:
            _qsa_output_gate(out, output_gate_view)
        return out

    if lse is None and _use_sm70_qsa_xqa_page4(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        query_positions,
        sequence_lengths,
    ):
        assert query_positions is not None and sequence_lengths is not None
        xqa_output = _qsa_sparse_paged_attention_sm70_xqa_page4(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            query_positions,
            sequence_lengths,
            out,
            "fp8_e4m3" if kv_e4m3 else "auto",
            k_scale,
            v_scale,
        )
        if xqa_output is not None:
            if output_gate_view is not None:
                _qsa_output_gate(xqa_output, output_gate_view)
            return xqa_output

    resolved_indices = _use_sm70_qsa_resolved_indices(
        q, k_cache, logical_indices, kv_cache_dtype
    )
    if resolved_indices:
        physical_indices = torch.empty_like(logical_indices)
        _qsa_resolve_physical_indices_kernel[(1, triton.cdiv(2051, 256))](
            logical_indices,
            block_table,
            token_to_req,
            physical_indices,
            logical_indices.stride(0),
            block_table.stride(0),
            k_cache.shape[0],
            block_table.shape[0],
            TOPK=2051,
            PAGE_SIZE=400,
            PAGE_TABLE_WIDTH=block_table.shape[1],
            BLOCK=256,
            num_warps=4,
        )
        logical_indices = physical_indices

    group_size = q.shape[1] // k_cache.shape[2]
    block_m = triton.next_power_of_2(group_size)
    base_programs = q.shape[0] * k_cache.shape[2]
    block_n, target_splits, partial_warps = _qsa_sparse_launch_profile(
        base_programs,
        block_m,
        not current_platform.has_device_capability(80),
    )

    if _use_sm70_qsa_two_warp_partial(q.shape[0], group_size, head_dim):
        # Exact Qwen4Exp TP4 decode family. Two warps preserve the existing
        # split/merge arithmetic and cut the partial-kernel time on V100.
        partial_warps = 2

    num_tiles = triton.cdiv(logical_indices.shape[1], block_n)
    # Avoid empty splits when the selection width is smaller than the profile.
    max_useful_splits = 1 << (num_tiles.bit_length() - 1)
    num_splits = min(max_useful_splits, target_splits)

    # Split=1 writes output directly and compiles out all workspace accesses.
    if num_splits == 1:
        partial_output = out
        partial_lse = out
    else:
        # FP32 partials preserve accuracy when merging independently normalized
        # splits.
        partial_output = torch.empty(
            (num_splits, *q.shape), dtype=torch.float32, device=q.device
        )
        partial_lse = torch.empty(
            (num_splits, q.shape[0], q.shape[1]),
            dtype=torch.float32,
            device=q.device,
        )

    partial_grid = (q.shape[0], k_cache.shape[2], num_splits)
    _qsa_sparse_paged_gqa_splitk_kernel[partial_grid](
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        partial_output,
        partial_lse,
        out,
        lse,
        output_gate_view,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        logical_indices.stride(0),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0) if output_gate_view is not None else 0,
        output_gate_view.stride(1) if output_gate_view is not None else 0,
        q.shape[0],
        k_cache.shape[0],
        block_table.shape[0],
        k_scale,
        v_scale,
        TOPK=logical_indices.shape[1],
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        NUM_TILES=num_tiles,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        KV_E4M3=kv_e4m3,
        RESOLVED_INDICES=resolved_indices,
        # Measured on V100 through eight K5 requests (48 query rows).
        SKIP_EMPTY_SPLITS=(
            compacted_indices
            and q.shape[0] <= 48
            and current_platform.is_device_capability(70)
        ),
        num_warps=partial_warps,
        num_stages=2,
    )
    if num_splits == 1:
        return out

    _qsa_merge_splitk_kernel[(q.shape[0], q.shape[1])](
        partial_output,
        partial_lse,
        out,
        lse,
        output_gate_view,
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0) if output_gate_view is not None else 0,
        output_gate_view.stride(1) if output_gate_view is not None else 0,
        q.shape[0],
        v_scale,
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        BLOCK_SPLITS=triton.next_power_of_2(num_splits),
        KV_E4M3=kv_e4m3,
        num_warps=2,
        num_stages=1,
    )
    return out


def _qsa_sparse_launch_profile(
    base_programs: int,
    block_m: int,
    is_pre_ampere: bool,
) -> tuple[int, int, int]:
    """Return BLOCK_N, target splits, and warps for sparse QSA."""
    small_profile_limit = 8 if block_m <= 8 else 4

    # Tuned on GB300 for the Qwen-Air TP1, TP2, and TP4 attention shapes.
    # Narrow tiles favor decode; wide tiles improve throughput for prefill.
    if base_programs <= small_profile_limit:
        block_n, target_splits, partial_warps = 16, 64, 4
    elif base_programs < 32:
        block_n, target_splits, partial_warps = 16, 32, 4
    elif base_programs <= 256:
        block_n, target_splits, partial_warps = 64, 8, 2
    elif base_programs <= 512:
        block_n, target_splits, partial_warps = 64, 4, 2
    else:
        block_n, target_splits, partial_warps = 64, 1, 2
    if is_pre_ampere and block_n == 64:
        # Pre-Ampere: the 64-column tile at D=256 does not fit Turing's
        # 64 KiB shared-memory limit (Triton OutOfResources -- the kernel
        # cannot launch on SM75 at all), and two warps serialize the D=256
        # tensor-core work on V100. A 16-column tile with four warps
        # launches on both and measured 1.16-2.6x faster than the best
        # previously runnable profile across the 64..2048-row prefill
        # regimes (V100-PCIE-32GB and Quadro RTX 8000, see #441).
        partial_warps = 4
        block_n = 16
    return block_n, target_splits, partial_warps


def sparse_splitk_workspace_bytes(
    rows: int, heads: int, *, head_dim: int = 256, width: int = 2051
) -> int:
    """Largest FP32 partial output and LSE ``qsa_sparse_paged_attention``
    allocates for a call of up to ``rows`` query rows of ``heads`` heads
    (the split-K route, e.g. DCP rows the grouped page4 reader does not
    take). No GPU needed.

    The split count falls as the programs (rows x KV heads) grow and one
    split writes the output directly, so the peak comes at some row count
    below the largest; one KV head (the most splits) and the pre-Ampere
    tile (the most tiles) bound every cache shape."""
    peak = 0
    for n in range(1, rows + 1):
        block_n, target_splits, _ = _qsa_sparse_launch_profile(
            n, 1 << (heads - 1).bit_length(), True
        )
        if target_splits == 1:
            # Fewer splits only beyond here.
            break
        tiles = -(-width // block_n)
        splits = min(1 << (tiles.bit_length() - 1), target_splits)
        if splits > 1:
            peak = max(peak, splits * n * heads * (head_dim + 1) * 4)
    return peak


def union_gather_memory_bytes(
    *,
    table_rows: int,
    table_tokens: int,
    max_tokens: int,
    max_requests: int,
    output_heads: int,
    head_dim: int,
    dcp_world_size: int = 1,
    output_itemsize: int = 2,
) -> dict[str, int]:
    """Peak per-worker device bytes for QSA union gather, shared across layers.

    ``table_tokens`` is the block table's logical capacity in rank-local
    tokens (``width * kernel_block_tokens``), ``table_rows`` its rows.
    Multi-window steps hold a temporary copy of the attention outputs (DCP:
    FP32 partial output and LSE of all gathered heads; otherwise the gated
    output rows); windows merge by row slice, so no ``where`` result is
    allocated. Grouped page4 calls with whole-batch shapes grow the
    reader's cached buffers and per-call row copies
    (``ops.qsa.page4_grouped_workspace_bytes``) and the DCP wrapper's FP16 slice
    output; they are billed here because the remap passes never reached
    them. Rows the page4 readers do not take run the split-K route, whose
    FP32 partials (``ops.qsa.sparse_splitk_workspace_bytes``) are
    billed beyond the grouped call's own transients. The ``passes`` arm
    allocates none of this.
    """
    if min(table_rows, table_tokens, max_tokens, max_requests, output_heads) < 1:
        raise ValueError("Invalid union-gather byte geometry")
    dcp = dcp_world_size > 1
    bill = {
        "microblock_table": 4 * table_rows * (table_tokens // 4),
        "union_scan": 4 * (max_tokens + 1),
        "union_counters": 8 * 4,
        "masked_requests": 4 * max_tokens,
        "request_classes": 4 * max_requests,
        "window_output": max_tokens
        * output_heads
        * head_dim
        * (4 if dcp else output_itemsize),
        "window_lse": 4 * max_tokens * output_heads if dcp else 0,
        "grouped_slice_output": (
            max_tokens * (output_heads // dcp_world_size) * head_dim * 2 if dcp else 0
        ),
        **page4_grouped_workspace_bytes(
            max_tokens,
            output_heads,
            dcp=dcp,
            head_dim=head_dim,
            output_itemsize=output_itemsize,
        ),
    }
    # Rows the page4 readers do not take (a call under their row floor, e.g.
    # a short main step, or the rows past the grouped reader's whole groups)
    # go to the split-K route, whose FP32 partials never coexist with the
    # grouped call's own transients: bill what they take beyond those. With
    # DCP the attention runs on the gathered heads.
    grouped_call = (
        bill["grouped_slice_output"]
        + bill["grouped_row_copies"]
        + bill["grouped_reorder"]
    )
    bill["splitk_partials"] = max(
        0,
        sparse_splitk_workspace_bytes(max_tokens, output_heads, head_dim=head_dim)
        - grouped_call,
    )
    return bill


def _use_sm70_qsa_two_warp_partial(
    num_query_tokens: int,
    group_size: int,
    head_dim: int,
) -> bool:
    """Gate the bitwise small-batch SM70 sparse-QSA launch policy."""
    return bool(
        0 < num_query_tokens <= 16
        and group_size == 6
        and head_dim == 256
        and current_platform.is_device_capability(70)
    )


def qsa_store_cache_rows(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    rows: torch.Tensor,
) -> None:
    """Store fixed-width rows in a QSA cache without boolean indexing."""

    if not cache.is_cuda or not HAS_TRITON:
        raise RuntimeError("QSA CUDA cache stores require Triton")
    if cache.ndim != 4 or cache.shape[2] != 1:
        raise ValueError("QSA cache must be [pages, page_size, 1, width]")
    if not all(cache.shape):
        raise ValueError("QSA cache dimensions must be nonzero")
    if rows.ndim == 3:
        if rows.shape[1] != 1:
            raise ValueError("QSA cache rows must have one head")
        rows = rows[:, 0]
    width = cache.shape[3] - (4 if cache.dtype == torch.int8 else 0)
    if rows.shape != (slot_mapping.numel(), width):
        raise ValueError("QSA cache rows and slots have incompatible shapes")
    if not rows.shape[0]:
        return
    _store_qsa_rows_kernel[(rows.shape[0],)](
        cache,
        slot_mapping,
        rows,
        cache.stride(0),
        cache.stride(1),
        cache.stride(3),
        rows.stride(0),
        rows.stride(1),
        rows.shape[0],
        cache.shape[0],
        PAGE_SIZE=cache.shape[1],
        WIDTH=width,
        BLOCK_D=triton.next_power_of_2(width),
        num_warps=4,
    )


def qsa_compress_groups_with_ratio(
    raw_keys: torch.Tensor,  # this step's raw key rows [rows, 1, head_size]
    raw_positions: torch.Tensor,  # this step's positions [rows, 1, 3] int64
    compressor_state_cache: torch.Tensor,
    compressor_state_block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    compress_ratio: int,
    rope_cache: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool completed groups from the compressor-state ring and raw token rows."""

    if not raw_keys.is_cuda or not HAS_TRITON:
        raise RuntimeError("QSA CUDA compression requires Triton")
    rows = token_to_req.numel()
    if compress_ratio <= 0:
        raise ValueError("QSA compression ratio must be positive")
    if raw_keys.ndim != 3 or raw_keys.shape[:2] != (rows, 1):
        raise ValueError("QSA raw keys must be [rows, 1, head_size]")
    if raw_positions.shape != (rows, 1, 3) or raw_positions.dtype != torch.int64:
        raise ValueError("QSA raw positions must be [rows, 1, 3] int64")
    if logical_positions.shape != (rows,) or compressed_slots.shape != (rows,):
        raise ValueError("QSA compression metadata must match token rows")
    if compressor_state_cache.ndim != 4 or compressor_state_cache.shape[2] != 1:
        raise ValueError("QSA compressor-state cache has an invalid shape")
    if (
        # The ring is wider than one group so speculative rows cannot alias
        # onto the committed keys of the group still being collected.
        compressor_state_cache.shape[1] < compress_ratio
        or compressor_state_cache.shape[3] != raw_keys.shape[2]
        or compressor_state_cache.dtype != raw_keys.dtype
    ):
        raise ValueError(
            "QSA compressor-state cache does not match the compression layout"
        )
    if (
        compressor_state_block_table.ndim != 2
        or compressor_state_block_table.shape[1] < 1
    ):
        raise ValueError(
            "QSA compressor-state block table must contain one block per request"
        )
    if query_start_loc.ndim != 1 or query_start_loc.shape[0] < 2:
        raise ValueError("QSA query starts must contain a terminal offset")
    num_requests = query_start_loc.shape[0] - 1
    if compressor_state_block_table.shape[0] < num_requests:
        raise ValueError("QSA compressor-state block table has too few request rows")
    if rope_cache is not None and (
        rope_cache.ndim != 4
        or rope_cache.shape[:3] != compressor_state_cache.shape[:3]
        or rope_cache.shape[3] != 3
        or rope_cache.dtype != torch.int64
    ):
        raise ValueError("QSA packed position view has an invalid shape or dtype")
    if rows and (
        not all(compressor_state_cache.shape)
        or not all(compressor_state_block_table.shape)
    ):
        raise ValueError("QSA compressor-state cache and block table must be nonempty")
    pooled = torch.empty(
        (rows, 1, raw_keys.shape[2]),
        dtype=raw_keys.dtype,
        device=raw_keys.device,
    )
    first_positions = torch.empty((rows, 3), dtype=torch.int64, device=raw_keys.device)
    if not rows:
        return pooled, first_positions
    if rope_cache is None:
        rope_cache = compressor_state_cache
        load_rope_positions = False
    else:
        load_rope_positions = True
    _compress_qsa_groups_kernel[(rows,)](
        raw_keys,
        raw_positions,
        compressor_state_cache,
        rope_cache,
        compressor_state_block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
        pooled,
        first_positions,
        raw_keys.stride(0),
        raw_keys.stride(2),
        raw_positions.stride(0),
        raw_positions.stride(2),
        compressor_state_cache.stride(0),
        compressor_state_cache.stride(1),
        compressor_state_cache.stride(3),
        rope_cache.stride(0),
        rope_cache.stride(1),
        rope_cache.stride(3),
        compressor_state_block_table.stride(0),
        pooled.stride(0),
        pooled.stride(2),
        first_positions.stride(0),
        first_positions.stride(1),
        rows,
        compressor_state_cache.shape[0],
        num_requests,
        COMPRESSOR_STATE_SIZE=compressor_state_cache.shape[1],
        COMPRESS_RATIO=compress_ratio,
        HEAD_DIM=raw_keys.shape[2],
        LOAD_ROPE_POSITIONS=load_rope_positions,
        BLOCK_D=triton.next_power_of_2(raw_keys.shape[2]),
        num_warps=4,
    )
    return pooled, first_positions


__all__ = [
    "expand_qsa_block_indices_cuda",
    "qsa_compress_groups_with_ratio",
    "qsa_mqa_paged",
    "qsa_select_paged_tokens",
    "qsa_sparse_paged_attention",
    "qsa_store_cache_rows",
]
