# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MRV2 GPU state migration for hybrid Mamba ``align`` prefix caching.

This is the narrow Model Runner V2 portion of upstream vLLM PR #42406.  It is
kept separate from :mod:`vllm.v1.worker.mamba_utils` because that module also
owns this tree's V1 DDTree state-selection compatibility path.
"""

import copy
from collections.abc import Callable
from typing import Any

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.core.kv_cache_utils import MambaStateGather
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.lane import pipeline as lane_pipeline
from vllm.v1.lane.scope import scoped_get
from vllm.v1.worker.mamba_utils import MambaSpecDecodeGPUContext

# Temporal states are much larger than conv states. Splitting their byte range
# keeps block-boundary copies from serializing on one CTA at small batch sizes.
_TEMPORAL_TILES = 16


@triton.jit
def _copy_mamba_state_block(
    state_idx,
    block_table_row,
    src_col,
    dst_col,
    token_bias,
    block_table_ptrs_ptr,
    block_table_stride_req,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    state_elem_sizes_ptr,
    state_inner_sizes_ptr,
    state_conv_widths_ptr,
    state_group_indices_ptr,
    tile_idx,
    COPY_BLOCK_SIZE: tl.constexpr,
    TEMPORAL_TILES: tl.constexpr,
    SPEC_STATE_REPLAY: tl.constexpr,
):
    """Copy one SD-layout conv or temporal state using V1 align semantics.

    Conv windows shift by ``token_bias`` within the block. A temporal state comes
    from speculative column ``src_col + token_bias``; with SPEC_STATE_REPLAY the
    replay already put the accepted state in ``src_col``, and a copy onto
    itself is skipped.
    """
    state_base_addr = tl.load(state_base_addrs_ptr + state_idx)
    state_block_stride = tl.load(state_block_strides_ptr + state_idx)
    state_elem_size = tl.load(state_elem_sizes_ptr + state_idx).to(tl.int64)
    state_inner_size = tl.load(state_inner_sizes_ptr + state_idx).to(tl.int64)
    conv_width = tl.load(state_conv_widths_ptr + state_idx)

    group_idx = tl.load(state_group_indices_ptr + state_idx).to(tl.int64)
    group_base_addr = tl.load(block_table_ptrs_ptr + group_idx)
    block_table = group_base_addr.to(tl.pointer_type(tl.int32))
    block_table += block_table_row * block_table_stride_req

    dst_block_id = tl.load(block_table + dst_col).to(tl.int64)
    dst_addr = state_base_addr + dst_block_id * state_block_stride
    is_conv_state = conv_width > 0

    if is_conv_state:
        # Conv states are small and may be shifted left within the same block.
        # One CTA owns the copy so a block-local barrier can make each chunk
        # memmove-safe before lower addresses overwrite overlapping input.
        if tile_idx > 0:
            return
        src_block_id = tl.load(block_table + src_col).to(tl.int64)
        token_bytes = state_inner_size * state_elem_size
        src_addr = (
            state_base_addr
            + src_block_id * state_block_stride
            + token_bias.to(tl.int64) * token_bytes
        )
        copy_size = (conv_width - token_bias).to(tl.int64) * token_bytes
        tile_start = copy_size * 0
        tile_end = copy_size
        is_left_overlap = (dst_addr < src_addr) & (dst_addr + copy_size > src_addr)
    else:
        # Temporal state chooses the accepted speculative column.
        if SPEC_STATE_REPLAY:
            if src_col == dst_col:
                return
            src_block_id = tl.load(block_table + src_col).to(tl.int64)
        else:
            src_block_id = tl.load(block_table + src_col + token_bias).to(tl.int64)
        src_addr = state_base_addr + src_block_id * state_block_stride
        copy_size = state_inner_size * state_elem_size
        bytes_per_tile = (copy_size + TEMPORAL_TILES - 1) // TEMPORAL_TILES
        tile_start = tile_idx.to(tl.int64) * bytes_per_tile
        tile_end = tl.minimum(tile_start + bytes_per_tile, copy_size)
        is_left_overlap = False

    offsets = tl.arange(0, COPY_BLOCK_SIZE)
    for chunk_start in range(tile_start, tile_end, COPY_BLOCK_SIZE):
        byte_offsets = chunk_start + offsets
        mask = byte_offsets < tile_end
        src = (src_addr + byte_offsets).to(tl.pointer_type(tl.uint8))
        dst = (dst_addr + byte_offsets).to(tl.pointer_type(tl.uint8))
        data = tl.load(src, mask=mask)
        if is_left_overlap:
            tl.debug_barrier()
        tl.store(dst, data, mask=mask)


@triton.jit(do_not_specialize=["num_reqs"])
def preprocess_mamba_align_fused_kernel(
    idx_mapping_ptr,
    state_idx_ptr,
    num_computed_tokens_ptr,
    query_start_loc_ptr,
    num_accepted_tokens_ptr,
    src_col_ptr,
    token_bias_ptr,
    num_reqs,
    BLOCK_SIZE: tl.constexpr,
    MAMBA_BLOCK_SIZE: tl.constexpr,
):
    """Advance running state columns and emit any required pre-copy inputs."""
    rows = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = rows < num_reqs
    req_indices = tl.load(idx_mapping_ptr + rows, mask=mask, other=0)

    state_idx = tl.load(state_idx_ptr + req_indices, mask=mask, other=-1)
    num_computed = tl.load(num_computed_tokens_ptr + req_indices, mask=mask, other=0)
    # A new request is seeded here, after the resolved MambaSpec is available.
    # cache_config.block_size can be smaller than the actual Mamba block when
    # an FP16 DFlash cache shares the hybrid page pool, so add_request cannot
    # derive the state column from the global cache block size.
    seeded_state_idx = (num_computed + MAMBA_BLOCK_SIZE - 1) // MAMBA_BLOCK_SIZE - 1
    state_idx = tl.where(state_idx == -2, seeded_state_idx, state_idx)
    num_accepted = tl.load(num_accepted_tokens_ptr + req_indices, mask=mask, other=1)
    token_bias = tl.maximum(num_accepted - 1, 0)
    tl.store(src_col_ptr + req_indices, state_idx, mask=mask)
    tl.store(token_bias_ptr + req_indices, token_bias, mask=mask)

    query_start = tl.load(query_start_loc_ptr + rows, mask=mask, other=0)
    query_end = tl.load(query_start_loc_ptr + rows + 1, mask=mask, other=0)
    computed_after = num_computed + query_end - query_start
    new_state_idx = (computed_after + MAMBA_BLOCK_SIZE - 1) // MAMBA_BLOCK_SIZE - 1
    tl.store(state_idx_ptr + req_indices, new_state_idx, mask=mask)
    crossed_boundary = (state_idx >= 0) & (state_idx != new_state_idx)
    # Ordinary one-token decode reads the canonical recurrent state. After a
    # speculative step, materialize the accepted slot there even if the request
    # stays in the same Mamba block; the non-spec kernels cannot select it.
    single_token_tail = (query_end - query_start == 1) & (token_bias > 0)
    tl.store(
        num_accepted_tokens_ptr + req_indices,
        1,
        mask=mask & (crossed_boundary | single_token_tail),
    )


# The request count changes every step. Do not specialize on it, or a new count
# class compiles a new variant during serving. A prefill lane's deferred
# precopy passes per-layer slices of the per-state arrays (layer_views), which
# are not 16-byte aligned unless the layer's first state is: keep their
# alignment out of the key, or each lane forward compiles another variant.
@triton.jit(
    do_not_specialize=["num_reqs"],
    do_not_specialize_on_alignment=[
        "state_base_addrs_ptr",
        "state_block_strides_ptr",
        "state_elem_sizes_ptr",
        "state_inner_sizes_ptr",
        "state_conv_widths_ptr",
        "state_group_indices_ptr",
    ],
)
def _precopy_mamba_align_kernel(
    state_idx_ptr,
    src_col_ptr,
    token_bias_ptr,
    block_table_ptrs_ptr,
    block_table_stride_req,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    state_elem_sizes_ptr,
    state_inner_sizes_ptr,
    state_conv_widths_ptr,
    state_group_indices_ptr,
    idx_mapping_ptr,
    query_start_loc_ptr,
    plain_pending_ptr,
    num_reqs,
    COPY_BLOCK_SIZE: tl.constexpr,
    TEMPORAL_TILES: tl.constexpr,
    SPEC_STATE_REPLAY: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    state_idx = tl.program_id(1)
    tile_idx = tl.program_id(2)
    if batch_idx >= num_reqs:
        return
    req_idx = tl.load(idx_mapping_ptr + batch_idx)
    if req_idx < 0:
        return

    src_col = tl.load(src_col_ptr + req_idx)
    dst_col = tl.load(state_idx_ptr + req_idx)
    token_bias = tl.load(token_bias_ptr + req_idx)
    query_start = tl.load(query_start_loc_ptr + batch_idx)
    query_end = tl.load(query_start_loc_ptr + batch_idx + 1)
    fold_history = query_end - query_start == 1 and token_bias > 0
    if plain_pending_ptr is not None:
        # A plain prefill does not select the speculative conv history offset.
        pending = tl.load(plain_pending_ptr + batch_idx) != 0
        fold_history |= pending and token_bias > 0
    if src_col < 0 or (src_col == dst_col and not fold_history):
        return
    _copy_mamba_state_block(
        state_idx,
        batch_idx,
        src_col,
        dst_col,
        token_bias,
        block_table_ptrs_ptr,
        block_table_stride_req,
        state_base_addrs_ptr,
        state_block_strides_ptr,
        state_elem_sizes_ptr,
        state_inner_sizes_ptr,
        state_conv_widths_ptr,
        state_group_indices_ptr,
        tile_idx,
        COPY_BLOCK_SIZE,
        TEMPORAL_TILES,
        SPEC_STATE_REPLAY,
    )


@triton.jit(do_not_specialize=["num_reqs"])
def _postprocess_mamba_align_kernel(
    num_accepted_snapshot_ptr,
    num_accepted_out_ptr,
    state_idx_ptr,
    new_num_computed_tokens_ptr,
    block_table_ptrs_ptr,
    block_table_stride_req,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    state_elem_sizes_ptr,
    state_inner_sizes_ptr,
    state_conv_widths_ptr,
    state_group_indices_ptr,
    idx_mapping_ptr,
    num_reqs,
    MAMBA_BLOCK_SIZE: tl.constexpr,
    COPY_BLOCK_SIZE: tl.constexpr,
    TEMPORAL_TILES: tl.constexpr,
    SPEC_STATE_REPLAY: tl.constexpr,
    DEFERRED_REPLAY: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    state_meta_idx = tl.program_id(1)
    tile_idx = tl.program_id(2)
    if batch_idx >= num_reqs:
        return
    req_idx = tl.load(idx_mapping_ptr + batch_idx)
    if req_idx < 0:
        return

    num_accepted = tl.load(num_accepted_snapshot_ptr + req_idx)
    src_col = tl.load(state_idx_ptr + req_idx)
    new_num_computed = tl.load(new_num_computed_tokens_ptr + req_idx)
    num_tokens_running_state = new_num_computed - num_accepted + 1
    aligned_new_computed = (new_num_computed // MAMBA_BLOCK_SIZE) * MAMBA_BLOCK_SIZE
    if aligned_new_computed < num_tokens_running_state:
        return

    token_bias = aligned_new_computed - num_tokens_running_state
    dst_col = aligned_new_computed // MAMBA_BLOCK_SIZE - 1
    if src_col == dst_col and state_meta_idx == 0 and tile_idx == 0:
        tl.store(num_accepted_out_ptr + req_idx, 1)
    if src_col == dst_col and token_bias == 0:
        return
    if SPEC_STATE_REPLAY:
        # The replay stored a boundary passed before the last accepted token;
        # only a boundary at that token is copied, from the running block.
        is_temporal = tl.load(state_conv_widths_ptr + state_meta_idx) <= 0
        if is_temporal and (DEFERRED_REPLAY or token_bias != num_accepted - 1):
            return

    _copy_mamba_state_block(
        state_meta_idx,
        batch_idx,
        src_col,
        dst_col,
        token_bias,
        block_table_ptrs_ptr,
        block_table_stride_req,
        state_base_addrs_ptr,
        state_block_strides_ptr,
        state_elem_sizes_ptr,
        state_inner_sizes_ptr,
        state_conv_widths_ptr,
        state_group_indices_ptr,
        tile_idx,
        COPY_BLOCK_SIZE,
        TEMPORAL_TILES,
        SPEC_STATE_REPLAY,
    )


def run_state_gathers(
    ctx: MambaSpecDecodeGPUContext,
    gathers: list[MambaStateGather],
    device: torch.device,
) -> None:
    """Fold finished replay conv windows; vLLM #67045 run_state_gathers.

    Explicit block IDs survive request-row reuse. Each group gets a tiny
    [dst, dst] table, using the existing overlap-safe precopy kernel.
    """
    tables = [
        torch.tensor(
            [[g.dst_block_ids[i], g.dst_block_ids[i]] for g in gathers],
            dtype=torch.int32,
            device=device,
        )
        for i in range(len(gathers[0].dst_block_ids))
    ]
    ptrs = torch.tensor(
        [t.data_ptr() for t in tables], dtype=torch.uint64, device=device
    )
    count = len(gathers)
    dst = torch.zeros(count, dtype=torch.int32, device=device)
    src = torch.ones(count, dtype=torch.int32, device=device)
    bias = torch.tensor([g.column for g in gathers], dtype=torch.int32, device=device)
    rows = torch.arange(count, dtype=torch.int32, device=device)
    query = torch.arange(count + 1, dtype=torch.int32, device=device)
    _precopy_mamba_align_kernel[(count, ctx.num_states, _TEMPORAL_TILES)](
        dst,
        src,
        bias,
        ptrs,
        2,
        ctx.state_base_addrs,
        ctx.state_block_strides,
        ctx.state_elem_sizes,
        ctx.state_inner_sizes,
        ctx.state_conv_widths,
        ctx.state_group_indices,
        rows,
        query,
        None,
        count,
        COPY_BLOCK_SIZE=1024,
        TEMPORAL_TILES=_TEMPORAL_TILES,
        SPEC_STATE_REPLAY=True,
    )


def run_mamba_align_precopy(
    ctx: MambaSpecDecodeGPUContext,
    num_reqs: int,
    state_idx: torch.Tensor,
    src_col: torch.Tensor,
    token_bias: torch.Tensor,
    idx_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    spec_state_replay: bool = False,
    plain_pending: torch.Tensor | None = None,
) -> None:
    if num_reqs == 0 or not ctx.is_initialized:
        return
    grid = (num_reqs, ctx.num_states, _TEMPORAL_TILES)
    _precopy_mamba_align_kernel[grid](
        state_idx,
        src_col,
        token_bias,
        ctx.block_table_ptrs,
        ctx.block_table_stride_req,
        ctx.state_base_addrs,
        ctx.state_block_strides,
        ctx.state_elem_sizes,
        ctx.state_inner_sizes,
        ctx.state_conv_widths,
        ctx.state_group_indices,
        idx_mapping,
        query_start_loc,
        plain_pending,
        num_reqs,
        COPY_BLOCK_SIZE=1024,
        TEMPORAL_TILES=_TEMPORAL_TILES,
        SPEC_STATE_REPLAY=spec_state_replay,
    )


def run_mamba_align_postprocess(
    ctx: MambaSpecDecodeGPUContext,
    num_reqs: int,
    num_accepted_tokens: torch.Tensor,
    state_idx: torch.Tensor,
    new_num_computed_tokens: torch.Tensor,
    idx_mapping: torch.Tensor,
    spec_state_replay: bool = False,
    deferred_replay: bool = False,
) -> None:
    if num_reqs == 0 or not ctx.is_initialized:
        return
    # Snapshot the decision array because one program may reset a request's
    # output count while programs copying other state tensors still read it.
    snapshot = ctx.num_accepted_tokens_out
    snapshot.copy_(num_accepted_tokens)
    grid = (num_reqs, ctx.num_states, _TEMPORAL_TILES)
    _postprocess_mamba_align_kernel[grid](
        snapshot,
        num_accepted_tokens,
        state_idx,
        new_num_computed_tokens,
        ctx.block_table_ptrs,
        ctx.block_table_stride_req,
        ctx.state_base_addrs,
        ctx.state_block_strides,
        ctx.state_elem_sizes,
        ctx.state_inner_sizes,
        ctx.state_conv_widths,
        ctx.state_group_indices,
        idx_mapping,
        num_reqs,
        MAMBA_BLOCK_SIZE=ctx.block_size,
        COPY_BLOCK_SIZE=1024,
        TEMPORAL_TILES=_TEMPORAL_TILES,
        SPEC_STATE_REPLAY=spec_state_replay,
        DEFERRED_REPLAY=deferred_replay,
    )


class _LayerPrecopy:
    """Key of the running runner's per-layer precopy (vllm.v1.lane.scope)."""


LAYER_PRECOPY = _LayerPrecopy()


def layer_state_ranges(
    kv_cache_config: KVCacheConfig,
    mamba_group_ids: list[int],
    forward_context: dict[str, Any],
) -> dict[str, tuple[int, int]]:
    """Each layer's states as [start, end) of the align state index, in the
    order MambaSpecDecodeGPUContext.initialize_from_forward_context lays
    them out."""
    ranges: dict[str, tuple[int, int]] = {}
    idx = 0
    for group_id in mamba_group_ids:
        for name in kv_cache_config.kv_cache_groups[group_id].layer_names:
            n = len(forward_context[name].kv_cache)
            ranges[name] = (idx, idx + n)
            idx += n
    return ranges


_PER_STATE = (
    "state_base_addrs",
    "state_block_strides",
    "state_elem_sizes",
    "state_inner_sizes",
    "state_conv_widths",
    "state_group_indices",
)


def layer_views(
    ctx: MambaSpecDecodeGPUContext, ranges: dict[str, tuple[int, int]]
) -> dict[str, MambaSpecDecodeGPUContext]:
    """``ctx`` restricted to each layer's states (``ranges``), for an
    initialized ``ctx``: its tensors change in place, the views with them."""
    assert sum(end - start for start, end in ranges.values()) == ctx.num_states
    views = {}
    for layer_name, (start, end) in ranges.items():
        view = copy.copy(ctx)
        view.num_states = end - start
        for name in _PER_STATE:
            setattr(view, name, getattr(ctx, name)[start:end])
        views[layer_name] = view
    return views


class DeferredPrecopy:
    """One forward's align precopy (``precopy(ctx)``), run per layer at that
    layer's first recurrent op (run_layer_precopy), once each, on the layer's
    view of ``ctx`` (layer_views; each state is copied on its own).
    ``pending()`` names the layers whose state no op has copied yet: a
    forward must end with none."""

    def __init__(
        self,
        precopy: Callable[[MambaSpecDecodeGPUContext], None],
        views: dict[str, MambaSpecDecodeGPUContext],
    ) -> None:
        self._precopy = precopy
        self._views = views
        self._done: set[str] = set()

    def __call__(self, layer_name: str) -> None:
        # A layer without align states (an MTP layer's) has none to copy.
        view = self._views.get(layer_name)
        if view is None or layer_name in self._done:
            return
        self._done.add(layer_name)
        self._precopy(view)

    def pending(self) -> list[str]:
        return [name for name in self._views if name not in self._done]


def run_layer_precopy(layer_name: str) -> None:
    """Before a recurrent layer reads its state: the running forward's
    deferred align precopy of that layer, if it has one (a prefill lane's
    pipelined chunks: MambaHybridModelState.defer_align_precopy)."""
    if not lane_pipeline.active:
        return
    lane_pipeline.enter_layer()
    hook = scoped_get(LAYER_PRECOPY, "hook")
    if hook is not None:
        hook(layer_name)
