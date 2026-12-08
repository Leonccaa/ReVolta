# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in fused checkpoint-FP16 HyperConnection decode route for SM70."""

from __future__ import annotations

from types import MethodType

import torch
from torch import nn

import vllm.envs as envs
from vllm.compilation.sm70_decode_graph import use_sm70_decode_graph_semantics
from vllm.config import get_current_vllm_config
from vllm.distributed.device_communicators.sm70_hc_ll import MAX_ROWS, get_tp_hc_ll
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.fp16_gemv_silu import Sm70Fp16GemvSiluKernel
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.worker.workspace import current_workspace_manager

from .sm70_fp16_gemv import (
    Qwen38SM70FP16LinearMethod,
    _batch_runtime_contract,
    _exact_runtime_contract,
)

logger = init_logger(__name__)

_HC_COUNT = 4
_HC_DIM = 2560
_HC_RANK = 320
_HC_HIDDEN = _HC_COUNT * _HC_DIM
_QWEN4_HC_DIM = 2048
_QWEN4_HC_RANK = 256
_QWEN4_HC_WIDTH = _QWEN4_HC_DIM * _HC_COUNT
_QWEN4_HC_DOWN_ROWS = _QWEN4_HC_RANK + 16
# Row capacity of the batched HC kernels (csrc/custom_all_reduce.cu): the
# Qwen4 replicated packs and the Flash-Next TP4 FP32 concurrent chain take up
# to 64 rows, the Flash-Next replicated packs up to 20.
_HC_BATCH_MAX_ROWS = 64
_QWEN38_HC_REPLICATED_MAX_ROWS = 20
# Largest batch the Flash-Next chain takes, from
# KernelConfig.sm70_hc_chain_max_rows when the HC modules are prepared.
_qwen38_chain_max_rows = 48
_HC_GEOMETRIES = ((_HC_DIM, _HC_RANK), (_QWEN4_HC_DIM, _QWEN4_HC_RANK))
_HC_RANK_BY_WIDTH = {dim * _HC_COUNT: rank for dim, rank in _HC_GEOMETRIES}
_HC_PREFILL_DOWN_SHAPES = {
    (rank + _HC_COUNT + 12, width) for width, rank in _HC_RANK_BY_WIDTH.items()
}


def _mtp_batch_runtime_contract(vllm_config=None) -> bool:
    if not _exact_runtime_contract(vllm_config) or envs.VLLM_BATCH_INVARIANT:
        return False
    config = vllm_config or get_current_vllm_config()
    speculative = config.speculative_config
    return bool(
        speculative is not None
        and getattr(speculative, "method", None) == "mtp"
        # M=5/10 arithmetic is checked at dispatch, independently of draft width.
        and not getattr(config.parallel_config, "use_ubatching", False)
    )


def _fused_hc_enabled(vllm_config, dtype: torch.dtype, ll_enabled: bool) -> bool:
    return (
        (ll_enabled or envs.VLLM_SM70_QWEN38_FUSED_HC_FP16)
        and not envs.VLLM_SM70_QWEN4_EXP_ONLINE_QPN8
        and dtype == torch.float16
        and current_platform.is_device_capability((7, 0))
        and _exact_runtime_contract(vllm_config)
    )


def _concurrent_hc_batch_enabled(vllm_config, mtp_batch: bool) -> bool:
    matmul = torch.backends.cuda.matmul
    return (
        envs.VLLM_SM70_QWEN38_BATCH_FASTPATH
        and _batch_runtime_contract(vllm_config)
        and (
            not mtp_batch
            or (
                envs.VLLM_SM70_MTP_HC_BATCH
                and not matmul.allow_fp16_reduced_precision_reduction
            )
        )
    )


def use_qwen4_hc_cpu_staging(vllm_config, dtype: torch.dtype) -> bool:
    return (
        _fused_hc_enabled(vllm_config, dtype, ll_enabled=False)
        and _concurrent_hc_batch_enabled(
            vllm_config, _mtp_batch_runtime_contract(vllm_config)
        )
        and _use_replicated_hc_batch()
    )


def _pack_hc_batch_weight(
    weight: torch.Tensor, role: str, rank: int | None
) -> torch.Tensor:
    """Pack checkpoint FP16 weights for the batch kernels."""
    if weight.dtype != torch.float16 or (rank is not None and not 0 <= rank < 4):
        raise ValueError("HC batch packing requires FP16 and a TP4 rank")
    weight = weight.detach()
    if rank is None:
        for dim, lora_rank in _HC_GEOMETRIES:
            width = dim * _HC_COUNT
            if role == "down" and weight.shape in (
                (lora_rank, width),
                (lora_rank + 16, width),
            ):
                # Final mixers have no injection rows. Their pack leaves those
                # rows zero and uses the same N32 tiles as the combined down.
                padded = weight.new_zeros((lora_rank + 32, width))
                padded[: weight.shape[0]].copy_(weight)
                return (
                    padded.reshape(-1, 32, width // 16, 2, 8)
                    .permute(0, 2, 3, 1, 4)
                    .contiguous()
                )
            if role == "up" and weight.shape == (width, lora_rank):
                return (
                    weight.reshape(_HC_COUNT, dim // 8, 8, lora_rank // 16, 2, 8)
                    .permute(1, 3, 4, 0, 2, 5)
                    .contiguous()
                )
        raise ValueError("Unsupported HC batch weight role/geometry")
    if role == "down" and weight.shape == (_HC_RANK, _HC_HIDDEN):
        # Final mixers have no injection rows; zero rows keep the HC LL layout.
        weight = torch.nn.functional.pad(weight, (0, 0, 0, 16))
    if role == "down" and weight.shape == (336, 10240):
        padded = weight.new_zeros((96, 10240))
        padded[:88].copy_(weight[rank * 80 : rank * 80 + 88])
        return padded.reshape(3, 32, 640, 2, 8).permute(0, 2, 3, 1, 4).contiguous()
    if role == "up" and weight.shape == (10240, 320):
        shard = weight.reshape(4, 2560, 320)
        shard = shard[:, rank * 640 : (rank + 1) * 640]
        return (
            shard.contiguous()
            .reshape(4, 80, 8, 20, 2, 8)
            .permute(1, 3, 4, 0, 2, 5)
            .contiguous()
        )
    raise ValueError("Unsupported HC batch weight role/geometry")


def _pack_qwen4_hc_ll_weight(
    weight: torch.Tensor, role: str, rank: int
) -> torch.Tensor:
    """Qwen4 H2048/R256 TP4 HC LL shard packs (1Cat-vLLM #1701)."""
    weight = weight.detach()
    width = _QWEN4_HC_DIM * _HC_COUNT
    if role == "down":
        if weight.shape == (_QWEN4_HC_RANK, width):
            # Final mixers have no injection rows; zero rows keep the LL layout.
            weight = torch.nn.functional.pad(weight, (0, 0, 0, 16))
        # 64 local low-rank rows, then rows 256..263 (injection) on rank 3.
        padded = weight.new_zeros((96, width))
        padded[:72].copy_(weight[rank * 64 : rank * 64 + 72])
        return padded.reshape(3, 32, 512, 2, 8).permute(0, 2, 3, 1, 4).contiguous()
    # Each rank owns 512 output columns of every stream.
    shard = weight.reshape(_HC_COUNT, _QWEN4_HC_DIM, _QWEN4_HC_RANK)
    shard = shard[:, rank * 512 : (rank + 1) * 512]
    return (
        shard.contiguous()
        .reshape(_HC_COUNT, 64, 8, 16, 2, 8)
        .permute(1, 3, 4, 0, 2, 5)
        .contiguous()
    )


def _use_replicated_hc_batch() -> bool:
    from vllm import _custom_ops as ops
    from vllm.distributed.parallel_state import get_tp_group

    # VLLM_SM70_QWEN38_HC_PREFER_REPLICATED selects the replicated packs even
    # when custom all-reduce is (force-)enabled as fully connected.
    # 1CatAI #900 is opt-in on this branch (VLLM_SM70_QWEN38_HC_REPLICATED=1).
    prefer = envs.VLLM_SM70_QWEN38_HC_PREFER_REPLICATED
    # An admitted HC LL owns the TP4 shard packs of both HC widths.
    if (
        get_tp_hc_ll() is not None
        or not (prefer or envs.VLLM_SM70_QWEN38_HC_REPLICATED)
        or torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    ):
        return False
    ca = getattr(get_tp_group().device_communicator, "ca_comm", None)
    return (
        prefer or not (ca is not None and not ca.disabled and ca.fully_connected)
    ) and ops.supports_sm70_qwen38_hc_replicated()


def _prepare_hc_batch_weight(layer: nn.Module) -> None:
    from vllm import _custom_ops as ops
    from vllm.distributed.parallel_state import get_tp_group

    weight = layer.weight
    # Staging is decided at construction from inputs fixed before the model
    # is built, so a staged layer always takes the replicated route here.
    staging_device = getattr(layer, "_hc_cpu_staging", None)
    if staging_device is not None:
        del layer._hc_cpu_staging
    elif not weight.is_cuda or weight.dtype != torch.float16:
        return
    if not ops.supports_sm70_qwen38_hc_batch():
        raise RuntimeError("Rebuild the SM70 extension for batched HC")
    rank: int | None = get_tp_group().rank_in_group
    if _use_replicated_hc_batch():
        if envs.VLLM_SM70_QWEN38_HC_PREFER_REPLICATED:
            logger.info_once(
                "SM70 batched HC: replicated FP32 packs preferred by "
                "VLLM_SM70_QWEN38_HC_PREFER_REPLICATED=1."
            )
        rank = None
    role = layer._sm70_qwen38_hc_batch_role
    if rank is not None and _QWEN4_HC_DIM * _HC_COUNT in weight.shape:
        packed = _pack_qwen4_hc_ll_weight(weight, role, rank)
    else:
        packed = _pack_hc_batch_weight(weight, role, rank)
    if staging_device is not None:
        packed = packed.to(staging_device)
        # Linear dispatch still needs the output size, dtype and device.
        layer.weight = nn.Parameter(
            weight.new_empty((weight.shape[0], 0), device=staging_device),
            requires_grad=False,
        )
        layer._sm70_hc_weight_released = True
        _qwen4_hc_weight_workspace()
    layer.register_buffer("_sm70_qwen38_hc_batch_packed", packed, persistent=False)
    layer.refresh_derived_weights = MethodType(refresh_hc_batch_weight, layer)


def refresh_hc_batch_weight(layer: nn.Module) -> None:
    """Repack after an in-place weight update, keeping the captured buffer."""
    if getattr(layer, "_sm70_hc_weight_released", False):
        raise NotImplementedError(
            "Weight reload and updates are not supported with single-copy SM70 "
            "Qwen4 HC; start with sm70_hc_single_copy off to reload in place."
        )
    packed = layer._sm70_qwen38_hc_batch_packed
    _prepare_hc_batch_weight(layer)
    packed.copy_(layer._sm70_qwen38_hc_batch_packed)
    layer._sm70_qwen38_hc_batch_packed = packed


def _qwen4_hc_weight_workspace() -> list[torch.Tensor]:
    # Both matrices may be live in a fused projection. Their slots can be
    # reused by the next op once the consumers on the current stream finish.
    return current_workspace_manager().get_simultaneous(
        ((_QWEN4_HC_DOWN_ROWS, _QWEN4_HC_WIDTH), torch.float16),
        ((_QWEN4_HC_WIDTH, _QWEN4_HC_RANK), torch.float16),
    )


def hc_weight_source(layer: nn.Module) -> torch.Tensor:
    if getattr(layer, "_sm70_hc_weight_released", False):
        return layer._sm70_qwen38_hc_batch_packed
    return layer.weight


def restore_qwen4_hc_weight(source: torch.Tensor, rows: int) -> torch.Tensor:
    """Use the row-major weight or unpack it into current-stream scratch."""
    if source.ndim == 2:
        return source
    down, up = _qwen4_hc_weight_workspace()
    if source.ndim == 6:
        up.view(_HC_COUNT, _QWEN4_HC_DIM // 8, 8, _QWEN4_HC_RANK // 16, 2, 8).copy_(
            source.permute(3, 0, 4, 1, 2, 5)
        )
        return up
    tiles = source.permute(0, 3, 1, 2, 4)
    full_tiles, tail_rows = divmod(rows, 32)
    tiled_rows = full_tiles * 32
    down[:tiled_rows].view(full_tiles, 32, _QWEN4_HC_WIDTH // 16, 2, 8).copy_(
        tiles[:full_tiles]
    )
    if tail_rows:
        down[tiled_rows:rows].view(tail_rows, _QWEN4_HC_WIDTH // 16, 2, 8).copy_(
            tiles[full_tiles, :tail_rows]
        )
    return down[:rows]


def _batch_rows_ok(rows: int, max_rows: int) -> bool:
    """Batch HC takes 2..max_rows rows, except an eager batch with prefill.

    Prefill rows outside a CUDA graph keep the prefill projection, whose
    fixed-order down result does not depend on the chunk size
    (sm70_hc_down_fixed_order). _batch_has_prefill() is false while a graph is
    captured, so the graphs of every admitted size take the batch kernels.
    """
    return 2 <= rows <= max_rows and not _batch_has_prefill()


def _batch_runtime_ok(x, packed_down, packed_up, concurrent_batch=False) -> bool:
    if x.ndim != 2:
        return False
    reduced = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    admitted = (
        envs.VLLM_SM70_QWEN38_BATCH_FASTPATH
        and not reduced
        and _batch_rows_ok(x.shape[0], _qwen38_chain_max_rows)
        if concurrent_batch
        else envs.VLLM_SM70_MTP_HC_BATCH and reduced and x.shape[0] in (5, 10)
    )

    return bool(
        admitted
        and not envs.VLLM_BATCH_INVARIANT
        and not torch.backends.cuda.matmul.allow_fp16_accumulation
        and x.shape[1] == _HC_HIDDEN
        and x.is_cuda
        and x.dtype == torch.float16
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and packed_down is not None
        and packed_up is not None
        and packed_down.shape == (3, 640, 2, 32, 8)
        and packed_up.shape == (80, 20, 2, 4, 8, 8)
        and all(
            w.device == x.device
            and w.dtype == x.dtype
            and w.is_contiguous()
            and w.data_ptr() % 16 == 0
            for w in (packed_down, packed_up)
        )
    )


def _replicated_runtime_ok(x, down, up, concurrent_batch):
    if x.ndim != 2:
        return False
    rows, width = x.shape
    rank = _HC_RANK_BY_WIDTH.get(width)
    return bool(
        concurrent_batch
        and envs.VLLM_SM70_QWEN38_BATCH_FASTPATH
        and not envs.VLLM_BATCH_INVARIANT
        and not torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
        and not torch.backends.cuda.matmul.allow_fp16_accumulation
        and x.is_cuda
        and _batch_rows_ok(
            rows,
            _HC_BATCH_MAX_ROWS
            if width == _QWEN4_HC_DIM * _HC_COUNT
            else _QWEN38_HC_REPLICATED_MAX_ROWS,
        )
        and rank is not None
        and x.dtype == torch.float16
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and down is not None
        and up is not None
        and down.shape == (rank // 32 + 1, width // 16, 2, 32, 8)
        and up.shape == (width // (_HC_COUNT * 8), rank // 16, 2, _HC_COUNT, 8, 8)
        and all(
            w.device == x.device
            and w.dtype == x.dtype
            and w.is_contiguous()
            and w.data_ptr() % 16 == 0
            for w in (down, up)
        )
    )


@triton.jit
def _qwen38_hc_down_silu_inject_kernel(
    x_ptr,
    weight_ptr,
    lora_ptr,
    injection_ptr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    RANK_VALUE: tl.constexpr,
    HC_COUNT: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for block_start in tl.static_range(0, K, BLOCK_K):
        indices = block_start + offsets
        mask = indices < K
        x = tl.load(
            x_ptr + indices,
            mask=mask,
            other=0.0,
            eviction_policy="evict_last",
        )
        weight = tl.load(
            weight_ptr + row * K + indices,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        )
        acc += x.to(tl.float32) * weight.to(tl.float32)

    # Preserve the baseline GEMV -> FP16 -> SiLU boundary.
    value = tl.sum(acc, axis=0).to(tl.float16).to(tl.float32)
    is_lora = row < RANK_VALUE
    scaled = value / HC_COUNT
    tl.store(lora_ptr + row, scaled * tl.sigmoid(scaled), mask=is_lora)
    tl.store(injection_ptr + row - RANK_VALUE, value, mask=~is_lora)


@triton.jit
def _qwen38_hc_down_local_shard_kernel(
    x_ptr,
    weight_ptr,
    output_ptr,
    TP_RANK: tl.constexpr,
):
    """Compute this TP rank's 80 low-rank rows and one injection row."""
    row = tl.program_id(0)
    active = row < 81
    checkpoint_row = tl.where(row < 80, TP_RANK * 80 + row, 320 + TP_RANK)
    offsets = tl.arange(0, 256)
    acc = tl.zeros((256,), dtype=tl.float32)
    for block_start in tl.static_range(0, 10240, 256):
        indices = block_start + offsets
        x = tl.load(
            x_ptr + indices,
            mask=active,
            other=0.0,
            eviction_policy="evict_last",
        )
        weight = tl.load(
            weight_ptr + checkpoint_row * 10240 + indices,
            mask=active,
            other=0.0,
            eviction_policy="evict_first",
        )
        acc += x.to(tl.float32) * weight.to(tl.float32)

    # Match the replicated projection's FP16 materialization before SiLU.
    value = tl.sum(acc, axis=0).to(tl.float16).to(tl.float32)
    scaled = value / 4
    value = tl.where(row < 80, scaled * tl.sigmoid(scaled), value)
    tl.store(output_ptr + row, value, mask=active)
    # Keep the 88-element communication packet aligned to 16 bytes. Padding
    # is canonical zero and is discarded after the rank-ordered gather.
    tl.store(output_ptr + row, 0.0, mask=~active)


@triton.jit
def _qwen38_hc_up_local_gate_kernel(
    lora_ptr,
    weight_ptr,
    gate_ptr,
    TP_RANK: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Compute the 2560 gate rows owned by this TP rank."""
    hidden = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    offsets = tl.arange(0, 512)
    hidden_mask = hidden < 2560
    k_mask = offsets < 320
    lora = tl.load(
        lora_ptr + offsets,
        mask=k_mask,
        other=0.0,
        eviction_policy="evict_last",
    ).to(tl.float32)
    checkpoint_row = TP_RANK * 2560 + hidden
    weight = tl.load(
        weight_ptr + checkpoint_row[:, None] * 320 + offsets[None, :],
        mask=hidden_mask[:, None] & k_mask[None, :],
        other=0.0,
        eviction_policy="evict_first",
    )
    gate = tl.sum(lora[None, :] * weight.to(tl.float32), axis=1)
    # The communication kernel applies the original FP16 gate boundary,
    # sigmoid, rank-ordered FP32 FMA, and final FP16 materialization.
    tl.store(gate_ptr + hidden, gate, mask=hidden_mask)


@triton.jit
def _qwen38_hc_up_hidden_shard_kernel(
    lora_ptr,
    weight_ptr,
    branches_ptr,
    out_ptr,
    TP_RANK: tl.constexpr,
):
    """Mix all four branches locally for two of this rank's 640 hidden rows."""
    rows = tl.arange(0, 8)
    hidden = tl.program_id(0) * 2 + rows // 4
    checkpoint_row = (rows % 4) * 2560 + TP_RANK * 640 + hidden
    offsets = tl.arange(0, 512)
    lora = tl.load(lora_ptr + offsets, offsets < 320, 0).to(tl.float32)
    weight = tl.load(
        weight_ptr + checkpoint_row[:, None] * 320 + offsets[None, :],
        offsets[None, :] < 320,
        0,
    )
    # Keep the existing two-K-warp reduction, FP16 gate boundary, and
    # branch-ordered FP32 FMA. Only row ownership changes; weights are neither
    # repacked nor duplicated, and prefill keeps its original layout.
    gate = tl.sum(lora[None, :] * weight.to(tl.float32), axis=1)
    gate = gate.to(tl.float16).to(tl.float32).reshape((2, 4))
    branches = tl.load(branches_ptr + checkpoint_row).to(tl.float32).reshape((2, 4))
    result = tl.full((2,), 0, tl.float32)
    for branch in tl.static_range(4):
        index = tl.full((2, 1), branch, tl.int32)
        g = tl.gather(gate, index, 1).reshape((2,))
        x = tl.gather(branches, index, 1).reshape((2,))
        result = tl.fma(tl.sigmoid(g), x, result)
    tl.store(out_ptr + tl.program_id(0) * 2 + tl.arange(0, 2), result / 4)


@triton.jit
def _qwen38_hc_up_gate_mix_kernel(
    lora_ptr,
    weight_ptr,
    x_ptr,
    out_ptr,
    K: tl.constexpr,
    HC_DIMENSION: tl.constexpr,
    HC_COUNT: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    hidden = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < K
    lora = tl.load(
        lora_ptr + offsets,
        mask=mask,
        other=0.0,
        eviction_policy="evict_last",
    ).to(tl.float32)

    result = 0.0
    for stream in tl.static_range(HC_COUNT):
        row = stream * HC_DIMENSION + hidden
        weight = tl.load(
            weight_ptr + row * K + offsets,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        )
        # Preserve the baseline GEMV -> FP16 gate -> sigmoid boundary.
        gate = tl.sum(lora * weight.to(tl.float32), axis=0)
        gate = gate.to(tl.float16).to(tl.float32)
        branch = tl.load(x_ptr + stream * HC_DIMENSION + hidden).to(tl.float32)
        result += tl.sigmoid(gate) * branch
    tl.store(out_ptr + hidden, result / HC_COUNT)


@triton.jit
def _qwen38_hc_up_gate_mix_row4_kernel(
    lora_ptr,
    weight_ptr,
    x_ptr,
    out_ptr,
    K: tl.constexpr,
    HC_DIMENSION: tl.constexpr,
    HC_COUNT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Reuse the low-rank input across four bitwise-equivalent output rows."""
    hidden = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    offsets = tl.arange(0, BLOCK_K)
    hidden_mask = hidden < HC_DIMENSION
    k_mask = offsets < K
    lora = tl.load(
        lora_ptr + offsets,
        mask=k_mask,
        other=0.0,
        eviction_policy="evict_last",
    ).to(tl.float32)

    result = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for stream in tl.static_range(HC_COUNT):
        row = stream * HC_DIMENSION + hidden
        weight = tl.load(
            weight_ptr + row[:, None] * K + offsets[None, :],
            mask=hidden_mask[:, None] & k_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )
        # Keep the established FP32 reduction and FP16 gate boundary. Row
        # tiling changes only work assignment and shares the lora read.
        gate = tl.sum(lora[None, :] * weight.to(tl.float32), axis=1)
        gate = gate.to(tl.float16).to(tl.float32)
        branch = tl.load(
            x_ptr + stream * HC_DIMENSION + hidden,
            mask=hidden_mask,
            other=0.0,
        ).to(tl.float32)
        result += tl.sigmoid(gate) * branch
    tl.store(out_ptr + hidden, result / HC_COUNT, mask=hidden_mask)


def _fused_hc_weights_match(down_weight: torch.Tensor, up_weight: torch.Tensor) -> bool:
    return any(
        down_weight.shape == (rank + _HC_COUNT + 12, dim * _HC_COUNT)
        and up_weight.shape == (dim * _HC_COUNT, rank)
        for dim, rank in _HC_GEOMETRIES
    )


def _runtime_ok(
    x: torch.Tensor, down_weight: torch.Tensor, up_weight: torch.Tensor
) -> bool:
    return bool(
        x.ndim == 2
        and _fused_hc_weights_match(down_weight, up_weight)
        and x.shape == (1, up_weight.shape[0])
        and x.dtype == torch.float16
        and down_weight.dtype == torch.float16
        and up_weight.dtype == torch.float16
        and x.is_cuda
        and down_weight.is_cuda
        and up_weight.is_cuda
        and x.is_contiguous()
        and down_weight.is_contiguous()
        and up_weight.is_contiguous()
        and x.device == down_weight.device == up_weight.device
    )


def _fixed_order_down_ok(x: torch.Tensor, down_weight: torch.Tensor) -> bool:
    """Fixed two-segment down projection (chunk-size independent rows)."""
    rank = _HC_RANK_BY_WIDTH.get(x.shape[-1])
    if not (
        x.ndim == 2
        and rank is not None
        and x.dtype == torch.float16
        and x.is_contiguous()
        and down_weight.dtype == torch.float16
        and down_weight.is_contiguous()
        and down_weight.shape
        in ((rank + _HC_COUNT, x.shape[1]), (rank + _HC_COUNT + 12, x.shape[1]))
    ):
        return False
    from vllm import _custom_ops as ops

    return ops.supports_sm70_hc_down_sk2()


def _batch_has_prefill() -> bool:
    """Live MRv2 batch phase; false while a CUDA graph is being captured."""
    return (
        is_forward_context_available()
        and get_forward_context().additional_kwargs.get("qsa_has_prefill", False)
        and not torch.cuda.is_current_stream_capturing()
    )


def _hc_down_silu_inject(
    x: torch.Tensor,
    down_weight: torch.Tensor,
    fixed_order_down: bool,
    rank: int = _HC_RANK,
) -> tuple[torch.Tensor, torch.Tensor]:
    """HC down projection + SiLU; fixed-order kernel only for prefill batches."""
    if (
        fixed_order_down
        and _batch_has_prefill()
        and _fixed_order_down_ok(x, down_weight)
    ):
        from vllm import _custom_ops as ops

        m = x.shape[0]
        lora = x.new_empty((m, rank))
        injection = x.new_empty((m, _HC_COUNT))
        partials = x.new_empty((2, m, rank + _HC_COUNT), dtype=torch.float32)
        ops.sm70_hc_down_sk2_silu_out(lora, injection, x, down_weight, partials)
        return lora, injection.contiguous()
    down_and_injection = torch.nn.functional.linear(x, down_weight)
    lora = torch.ops.vllm.qwen4_exp_hc_silu(down_and_injection[..., :rank], _HC_COUNT)
    return lora, down_and_injection[..., rank : rank + _HC_COUNT]


def _sm70_hc_prefill_down(
    x: torch.Tensor, down_weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    down_weight = restore_qwen4_hc_weight(down_weight, _QWEN4_HC_DOWN_ROWS)
    rank = _HC_RANK_BY_WIDTH[down_weight.shape[1]]
    lora, injection = _hc_down_silu_inject(x, down_weight, True, rank)
    # The cuBLAS fallback returns a strided slice; the fake declares contiguous.
    return lora, injection.contiguous()


def _sm70_hc_prefill_down_fake(
    x: torch.Tensor, down_weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    width = down_weight.shape[1] if down_weight.ndim == 2 else _QWEN4_HC_WIDTH
    return (
        x.new_empty((*x.shape[:-1], _HC_RANK_BY_WIDTH[width])),
        x.new_empty((*x.shape[:-1], _HC_COUNT)),
    )


direct_register_custom_op(
    op_name="sm70_hc_prefill_down",
    op_func=_sm70_hc_prefill_down,
    fake_impl=_sm70_hc_prefill_down_fake,
)


def _sm70_hc_prefill_project(
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    packed_down: torch.Tensor | None = None,
    packed_up: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    # The packs come only from a target whose PIECEWISE graphs replay decode
    # rows alone (see _sm70_hc_piecewise_batch). The replicated batch kernels
    # take those rows; a batch with prefill rows never passes _batch_rows_ok.
    if packed_down is not None:
        batch = _apply_replicated_hc_batch(x, packed_down, packed_up, True)
        if batch is not None:
            return batch
    lora, injection = _sm70_hc_prefill_down(x, down_weight)
    up_weight = restore_qwen4_hc_weight(up_weight, _QWEN4_HC_WIDTH)
    if (
        x.shape[0] >= 1536
        and x.dtype == torch.float16
        and x.is_contiguous()
        and up_weight.is_contiguous()
        and _batch_has_prefill()
        and hasattr(torch.ops._C, "sm70_hc_prefill_up_gate_mix_out")
    ):
        block = x.new_empty((x.shape[0], _QWEN4_HC_DIM))
        torch.ops._C.sm70_hc_prefill_up_gate_mix_out(block, x, lora, up_weight)
        logger.info_once("SM70 Qwen4 HC prefill fused up and gate mix enabled.")
    else:
        gate = torch.nn.functional.linear(lora, up_weight)
        block = torch.ops.vllm.qwen4_exp_hc_gate_mix(x, gate, _HC_COUNT)
    return block, injection


def _sm70_hc_prefill_project_fake(
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    packed_down: torch.Tensor | None = None,
    packed_up: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        x.new_empty((x.shape[0], _QWEN4_HC_DIM)),
        x.new_empty((x.shape[0], _HC_COUNT)),
    )


direct_register_custom_op(
    op_name="sm70_hc_prefill_project",
    op_func=_sm70_hc_prefill_project,
    fake_impl=_sm70_hc_prefill_project_fake,
)


def maybe_apply_sm70_hc_prefill_down(
    down_layer: nn.Module, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Prefill down projection for combine HC outside the fused decode op.

    Opaque so the prefill/decode decision is made per batch at run time.
    """
    if not getattr(down_layer, "_sm70_hc_down_fixed_order", False):
        return None
    weight = getattr(down_layer, "weight", None)
    if (
        weight is None
        or weight.dtype != torch.float16
        or (
            weight.shape not in _HC_PREFILL_DOWN_SHAPES
            and not getattr(down_layer, "_sm70_hc_weight_released", False)
        )
        or type(down_layer.quant_method)
        not in (UnquantizedLinearMethod, Qwen38SM70FP16LinearMethod)
    ):
        return None
    return torch.ops.vllm.sm70_hc_prefill_down(x, hc_weight_source(down_layer))


def _qwen4_replicated_hc_workspace(rows: int) -> list[torch.Tensor]:
    # The down and up kernels run consecutively on the current stream.
    return current_workspace_manager().get_simultaneous(
        (
            (_QWEN4_HC_DIM * _HC_COUNT // 512, rows, _QWEN4_HC_RANK + 32),
            torch.float32,
        ),
        ((rows, _QWEN4_HC_RANK), torch.float16),
    )


def _qwen38_batch_hc_workspace(rows: int) -> list[torch.Tensor]:
    # Consumed by the three consecutive batch HC launches on this stream.
    return current_workspace_manager().get_simultaneous(
        ((20, rows, 96), torch.float32),
        ((rows, _HC_RANK), torch.float16),
        ((rows, _HC_DIM // _HC_COUNT), torch.float16),
    )


def _apply_replicated_hc_batch(
    x: torch.Tensor,
    packed_down: torch.Tensor | None,
    packed_up: torch.Tensor | None,
    concurrent_batch: bool,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not _replicated_runtime_ok(x, packed_down, packed_up, concurrent_batch):
        return None
    from vllm import _custom_ops as ops

    if not ops.supports_sm70_qwen38_hc_replicated():
        return None
    m, width = x.shape
    rank = _HC_RANK_BY_WIDTH[width]
    if width == _QWEN4_HC_DIM * _HC_COUNT and m > 16:
        partials, lora = _qwen4_replicated_hc_workspace(m)
    else:
        partials = x.new_empty((width // 512, m, rank + 32), dtype=torch.float32)
        lora = x.new_empty((m, rank))
    block = x.new_empty((m, width // _HC_COUNT))
    injection = x.new_empty((m, _HC_COUNT))
    ops.sm70_qwen38_hc_replicated(
        x, packed_down, packed_up, partials, lora, block, injection
    )
    logger.info_once("SM70 batched HC uses replicated FP32 MMA without TP transport.")
    return block, injection


def _qwen38_sm70_fp16_fused_hc(
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    packed_down: torch.Tensor | None = None,
    packed_up: torch.Tensor | None = None,
    concurrent_batch: bool = False,
    reassociated_down: bool = False,
    ll_enabled: bool = False,
    fixed_order_down: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    ll = get_tp_hc_ll() if ll_enabled else None
    if (
        ll is not None
        and x.ndim == 2
        and 1 <= x.shape[0] <= MAX_ROWS
        and packed_down is not None
        and packed_up is not None
    ):
        return ll.project(x.contiguous(), packed_down, packed_up)

    replicated = _apply_replicated_hc_batch(x, packed_down, packed_up, concurrent_batch)
    if replicated is not None:
        return replicated
    if _batch_runtime_ok(x, packed_down, packed_up, concurrent_batch):
        from vllm.distributed.parallel_state import get_tp_group

        custom_ar = getattr(get_tp_group().device_communicator, "ca_comm", None)
        if custom_ar is not None and custom_ar.can_sm70_qwen38_hc_batch(x):
            m = x.shape[0]
            if m > 16:
                partials, lora, local_block = _qwen38_batch_hc_workspace(m)
            else:
                partials = x.new_empty((20, m, 96), dtype=torch.float32)
                lora, local_block = (x.new_empty((m, n)) for n in (320, 640))
            block, injection = (x.new_empty((m, n)) for n in (2560, 4))
            custom_ar.sm70_qwen38_hc_batch(
                x,
                packed_down,
                packed_up,
                partials,
                lora,
                local_block,
                block,
                injection,
                round_down_partials=not concurrent_batch,
                cooperative=not concurrent_batch and envs.VLLM_SM70_MTP_HC_COOPERATIVE,
                full_unroll=not concurrent_batch and envs.VLLM_SM70_MTP_HC_FULL_UNROLL,
                fused_chain=concurrent_batch,
            )
            logger.info_once(
                "SM70 TP4 batched HC enabled (FP32 concurrent partials=%s).",
                concurrent_batch,
            )
            return block, injection
        # Local MMA does not require a fully-connected IPC topology. For the
        # FP32-partial policy, transport disjoint Half output rows through the
        # TP group's admitted collective (including the verified-edge ring).
        # Each element has one contributor, preserving its Half value without
        # narrowing a sum of live contributions.
        from vllm import _custom_ops as ops

        group = get_tp_group()
        # The local+collective screen regressed M10. Keep it as a reference;
        # automatic non-mesh preparation uses the replicated FP32 route.
        if (
            envs.VLLM_SM70_QWEN38_HC_REPLICATED
            and concurrent_batch
            and group.world_size == 4
            and x.shape[0] == 5
        ):
            if ops.supports_sm70_qwen38_hc_local():
                m = x.shape[0]
                partials = x.new_empty((20, m, 96), dtype=torch.float32)
                local_down = x.new_empty((m, 336))
                ops.sm70_qwen38_hc_down_local(
                    x, packed_down, partials, local_down, group.rank_in_group
                )
                gathered = group.all_reduce(local_down)
                lora = gathered[:, :320].contiguous()
                local_block = x.new_empty((m, 2560))
                ops.sm70_qwen38_hc_up_local(
                    lora, packed_up, x, local_block, group.rank_in_group
                )
                block = group.all_reduce(local_block)
                logger.info_once(
                    "SM70 TP4 batch HC uses local FP32 MMA and the admitted "
                    "TP collective; fully-connected IPC is unavailable."
                )
                return block, gathered[:, 320:324].contiguous()
            logger.warning_once(
                "SM70 TP4 local batch HC unavailable: packaged local operators "
                "missing; retaining dense HC projections."
            )
    width = x.shape[-1]
    dim = width // _HC_COUNT
    rank = _QWEN4_HC_RANK if dim == _QWEN4_HC_DIM else _HC_RANK
    if dim == _QWEN4_HC_DIM:
        down_weight = restore_qwen4_hc_weight(down_weight, _QWEN4_HC_DOWN_ROWS)
        up_weight = restore_qwen4_hc_weight(up_weight, _QWEN4_HC_WIDTH)
    if not _runtime_ok(x, down_weight, up_weight):
        # Preserve the ordinary projection and FP16 materialization boundaries
        # for prefill and any unsupported runtime shape. This fallback lives
        # inside the opaque op so a prefill-first dynamic compile cannot bake
        # the M > 1 decision into subsequent decode graphs.
        if fixed_order_down and dim == _QWEN4_HC_DIM and _batch_has_prefill():
            return _sm70_hc_prefill_project(x, down_weight, up_weight)
        lora, injection = _hc_down_silu_inject(x, down_weight, fixed_order_down, rank)
        gate = torch.nn.functional.linear(lora, up_weight)
        block = torch.ops.vllm.qwen4_exp_hc_gate_mix(x, gate, _HC_COUNT)
        return block, injection.contiguous()
    custom_ar = None
    if dim == _HC_DIM:
        try:
            from vllm.distributed.parallel_state import get_tp_group

            device_communicator = get_tp_group().device_communicator
            custom_ar = getattr(device_communicator, "ca_comm", None)
        except (AssertionError, AttributeError, RuntimeError, ValueError):
            pass

    if custom_ar is not None and custom_ar.can_sm70_qwen38_hc_shard(x):
        tp_rank = int(custom_ar.rank)
        local_down = x.new_empty((1, 88))
        gathered_down = x.new_empty((1, 336))
        block = x.new_empty((1, _HC_DIM))
        if reassociated_down and Sm70Fp16GemvSiluKernel.can_implement(
            x, down_weight, local_down, 81, 80, tp_rank * 80, 320 + tp_rank, 4.0
        ):
            Sm70Fp16GemvSiluKernel.apply_out(
                x,
                down_weight,
                local_down,
                81,
                80,
                prefix_start=tp_rank * 80,
                suffix_start=320 + tp_rank,
                divisor=4.0,
            )
        else:
            _qwen38_hc_down_local_shard_kernel[(88,)](
                x,
                down_weight,
                local_down,
                TP_RANK=tp_rank,
                num_warps=4,
            )
        custom_ar.sm70_qwen38_hc_down_allgather(local_down, gathered_down)
        if custom_ar.supports_sm70_qwen38_hc_up_mix_allgather():
            custom_ar.sm70_qwen38_hc_up_mix_allgather(
                gathered_down, up_weight, x, block
            )
            logger.info_once(
                "SM70 Qwen3.8 exact TP4 fused FP16 HC up/mix/gather enabled."
            )
            return block, gathered_down[..., _HC_RANK : _HC_RANK + _HC_COUNT]
        if custom_ar.supports_sm70_qwen38_hc_output_allgather():
            local_block = x.new_empty((1, _HC_DIM // _HC_COUNT))
            _qwen38_hc_up_hidden_shard_kernel[(320,)](
                gathered_down,
                up_weight,
                x,
                local_block,
                TP_RANK=tp_rank,
                num_warps=8,
            )
            custom_ar.sm70_qwen38_hc_output_allgather(local_block, block)
            logger.info_once(
                "SM70 Qwen3.8 exact TP4 hidden-sharded FP16 HC route enabled."
            )
            return block, gathered_down[..., _HC_RANK : _HC_RANK + _HC_COUNT]

        # An older wheel/sidecar can still use the established gate-sharded
        # route. Never pass its opaque communicator to a different DSO.
        local_gate = x.new_empty((1, _HC_DIM))
        _qwen38_hc_up_local_gate_kernel[(triton.cdiv(_HC_DIM, 8),)](
            gathered_down,
            up_weight,
            local_gate,
            TP_RANK=tp_rank,
            BLOCK_N=8,
            num_warps=8,
        )
        custom_ar.sm70_qwen38_hc_gate_mix(local_gate, x, block)
        logger.info_once(
            "SM70 Qwen3.8 exact TP4-sharded checkpoint-FP16 HC route enabled."
        )
        return block, gathered_down[..., _HC_RANK : _HC_RANK + _HC_COUNT]

    lora = x.new_empty((1, rank))
    injection = x.new_empty((1, _HC_COUNT))
    block = x.new_empty((1, dim))
    if reassociated_down:
        projected = x.new_empty((1, rank + _HC_COUNT))
        Sm70Fp16GemvSiluKernel.apply_out(
            x,
            down_weight,
            projected,
            rank + _HC_COUNT,
            rank,
            suffix_start=rank,
            divisor=float(_HC_COUNT),
        )
        lora, injection = projected[:, :rank], projected[:, rank:]
    else:
        _qwen38_hc_down_silu_inject_kernel[(rank + _HC_COUNT,)](
            x,
            down_weight,
            lora,
            injection,
            K=width,
            BLOCK_K=256,
            RANK_VALUE=rank,
            HC_COUNT=_HC_COUNT,
            num_warps=4,
        )
    _qwen38_hc_up_gate_mix_row4_kernel[(triton.cdiv(dim, 4),)](
        lora,
        up_weight,
        x,
        block,
        K=rank,
        HC_DIMENSION=dim,
        HC_COUNT=_HC_COUNT,
        BLOCK_N=4,
        BLOCK_K=triton.next_power_of_2(rank),
        num_warps=8 if dim == _HC_DIM else 4,
    )
    if dim == _HC_DIM:
        logger.info_once("SM70 Qwen3.8 fused checkpoint-FP16 HC M=1 route enabled.")
    else:
        logger.info_once("SM70 Qwen4 fused checkpoint-FP16 HC M=1 route enabled.")
    return block, injection


def _qwen38_sm70_fp16_fused_hc_fake(
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    packed_down: torch.Tensor | None = None,
    packed_up: torch.Tensor | None = None,
    concurrent_batch: bool = False,
    reassociated_down: bool = False,
    ll_enabled: bool = False,
    fixed_order_down: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    del down_weight, up_weight, packed_down, packed_up
    return (
        x.new_empty((*x.shape[:-1], x.shape[-1] // _HC_COUNT)),
        x.new_empty((*x.shape[:-1], _HC_COUNT)),
    )


direct_register_custom_op(
    op_name="qwen38_sm70_fp16_fused_hc",
    op_func=_qwen38_sm70_fp16_fused_hc,
    fake_impl=_qwen38_sm70_fp16_fused_hc_fake,
)


def maybe_apply_qwen38_sm70_fp16_fused_hc(
    down_layer: nn.Module,
    up_layer: nn.Module,
    x: torch.Tensor,
    enabled: bool,
    *,
    allow_tp_ll: bool = True,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not enabled:
        return None
    prefill_graph = not use_sm70_decode_graph_semantics()
    fixed_order_down = getattr(down_layer, "_sm70_hc_down_fixed_order", False)
    if prefill_graph and not fixed_order_down:
        return None
    # LoRA wrappers and quantized methods must retain their own forward path.
    # Enabling unrelated FP16 projections must never bypass adapter updates.
    if not all(
        isinstance(layer, LinearBase)
        and type(layer.quant_method)
        in (UnquantizedLinearMethod, Qwen38SM70FP16LinearMethod)
        for layer in (down_layer, up_layer)
    ):
        return None
    down_weight = getattr(down_layer, "weight", None)
    up_weight = getattr(up_layer, "weight", None)
    if down_weight is None or up_weight is None:
        return None
    if down_weight.dtype != torch.float16 or up_weight.dtype != torch.float16:
        return None
    released = getattr(down_layer, "_sm70_hc_weight_released", False)
    if not released and not _fused_hc_weights_match(down_weight, up_weight):
        return None
    down_source = hc_weight_source(down_layer)
    up_source = hc_weight_source(up_layer)
    if prefill_graph:
        if not released and down_weight.shape[1] != _QWEN4_HC_WIDTH:
            return None
        packed_down = packed_up = None
        if getattr(down_layer, "_sm70_hc_piecewise_batch", False):
            packed_down = getattr(down_layer, "_sm70_qwen38_hc_batch_packed", None)
            packed_up = getattr(up_layer, "_sm70_qwen38_hc_batch_packed", None)
        return torch.ops.vllm.sm70_hc_prefill_project(
            x, down_source, up_source, packed_down, packed_up
        )
    return torch.ops.vllm.qwen38_sm70_fp16_fused_hc(
        x,
        down_source,
        up_source,
        getattr(down_layer, "_sm70_qwen38_hc_batch_packed", None),
        getattr(up_layer, "_sm70_qwen38_hc_batch_packed", None),
        getattr(down_layer, "_sm70_qwen38_hc_batch_concurrent", False),
        getattr(down_layer, "_sm70_fp16_gemv_silu_ranges", False),
        allow_tp_ll and getattr(down_layer, "_sm70_hc_ll_enabled", False),
        fixed_order_down,
    )


def enable_qwen38_sm70_fp16_fused_hc(
    module: nn.Module, dtype: torch.dtype, vllm_config=None
) -> None:
    """Mark exact base-model HC modules for the fused projection routes."""
    ll_enabled = get_tp_hc_ll() is not None
    if not _fused_hc_enabled(vllm_config, dtype, ll_enabled):
        return

    enabled_count = 0
    config = vllm_config or get_current_vllm_config()
    global _qwen38_chain_max_rows
    _qwen38_chain_max_rows = config.kernel_config.sm70_hc_chain_max_rows
    tp_size = config.parallel_config.tensor_parallel_size
    tp4 = tp_size == 4
    mtp_batch = _mtp_batch_runtime_contract(config)
    # The concurrent schedule does not depend on the TP size: the Qwen4
    # replicated packs need no TP transport. The TP4 shard packs, HC LL and the
    # Qwen3.8 chain are built as four shards and stay TP4-only below.
    concurrent_batch = _concurrent_hc_batch_enabled(config, mtp_batch)
    qwen4_count = 0
    qwen4_batch = False
    qwen38_batch = False
    for child in module.modules():
        dim = getattr(child, "hidden_size", None)
        rank = getattr(child, "lora_rank", None)
        if (
            ll_enabled
            and not getattr(child, "use_combine", True)
            and rank == _HC_RANK
            and getattr(child, "hc_count", None) == _HC_COUNT
            and dim == _HC_DIM
            and hasattr(child, "input_mix_weight_down")
            and hasattr(child, "input_mix_weight_up")
        ):
            # 1Cat v1.5.4 runs final mixers through the same HC LL fused
            # down+up schedule, with the down weight padded by 16 zero rows.
            for role, layer in (
                ("down", child.input_mix_weight_down),
                ("up", child.input_mix_weight_up),
            ):
                layer.quant_method = Qwen38SM70FP16LinearMethod()
                layer._sm70_qwen38_hc_batch_role = role
            child._sm70_qwen38_fp16_fused_hc_no_combine = True
            enabled_count += 1
            continue
        if (dim, rank) not in _HC_GEOMETRIES or (
            getattr(child, "hc_count", None) != _HC_COUNT
            or not hasattr(child, "input_mix_weight_up")
        ):
            continue
        down = getattr(child, "input_mix_weight_down_block_inject", None)
        combined = getattr(child, "use_combine", True)
        if dim == _QWEN4_HC_DIM:
            # HC LL shard packs replace the replicated packs (1Cat #1701).
            packed = ll_enabled or (concurrent_batch and _use_replicated_hc_batch())
            if combined and down is not None:
                child._sm70_qwen38_fp16_fused_hc = True
                down._sm70_hc_down_fixed_order = (
                    config.kernel_config.sm70_hc_down_fixed_order
                )
                down._sm70_hc_ll_enabled = ll_enabled
                # With the fixed-order down, the MRv2 target runner sends
                # batches with prefill rows to the NONE dispatch, so its
                # PIECEWISE graphs replay decode rows only and may take the
                # replicated batch kernels. A drafter's do not.
                down._sm70_hc_piecewise_batch = (
                    packed
                    and not ll_enabled
                    and config.kernel_config.sm70_hc_down_fixed_order is True
                    and not config.is_speculative_draft
                )
                qwen4_count += 1
                if not packed:
                    continue
            elif not combined and hasattr(child, "input_mix_weight_down") and packed:
                down = child.input_mix_weight_down
                child._sm70_qwen38_fp16_fused_hc_no_combine = True
                qwen4_count += 1
            else:
                continue
            qwen4_batch = qwen4_batch or not ll_enabled
        else:
            if not combined or down is None:
                continue
            child._sm70_qwen38_fp16_fused_hc = True
            if ll_enabled:
                down._sm70_hc_ll_enabled = True
            # Use the reassociated GEMV only for the established no-spec policy.
            down._sm70_fp16_gemv_silu_ranges = (
                config.speculative_config is None and not envs.VLLM_BATCH_INVARIANT
            )
            down._sm70_hc_down_fixed_order = (
                config.kernel_config.sm70_hc_down_fixed_order
            )
            enabled_count += 1
            if not tp4 or not (
                ll_enabled
                or concurrent_batch
                or (envs.VLLM_SM70_MTP_HC_BATCH and mtp_batch)
            ):
                continue
        for role, layer in (("down", down), ("up", child.input_mix_weight_up)):
            if type(layer.quant_method) is UnquantizedLinearMethod:
                layer.quant_method = Qwen38SM70FP16LinearMethod()
            if not isinstance(layer.quant_method, Qwen38SM70FP16LinearMethod):
                raise RuntimeError("Batched HC requires checkpoint-FP16 linears")
            layer._sm70_qwen38_hc_batch_role = role
            layer._sm70_qwen38_hc_batch_concurrent = concurrent_batch
        qwen38_batch |= dim == _HC_DIM and concurrent_batch and not ll_enabled

    if qwen4_batch:
        _qwen4_replicated_hc_workspace(_HC_BATCH_MAX_ROWS)
    if qwen38_batch:
        _qwen38_batch_hc_workspace(_qwen38_chain_max_rows)

    if enabled_count:
        logger.info_once(
            "Prepared %d Qwen3.8 SM70 fused checkpoint-FP16 HC modules.",
            enabled_count,
        )
    if qwen4_count:
        logger.info_once(
            "Prepared %d Qwen4 SM70 fused checkpoint-FP16 HC modules "
            "(HC LL shard packs: %s).",
            qwen4_count,
            ll_enabled,
        )


def maybe_apply_qwen38_sm70_fp16_fused_hc_no_combine(
    down_layer: nn.Module, up_layer: nn.Module, x: torch.Tensor, enabled: bool
) -> torch.Tensor | None:
    if not enabled or not use_sm70_decode_graph_semantics():
        return None
    # LoRA wrappers keep their own forward so adapter updates still apply.
    if not (isinstance(down_layer, LinearBase) and isinstance(up_layer, LinearBase)):
        return None
    return torch.ops.vllm.qwen38_sm70_fp16_fused_hc_no_combine(
        x,
        hc_weight_source(down_layer),
        hc_weight_source(up_layer),
        down_layer._sm70_qwen38_hc_batch_packed,
        up_layer._sm70_qwen38_hc_batch_packed,
    )


def _qwen38_sm70_fp16_fused_hc_no_combine(
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    packed_down: torch.Tensor,
    packed_up: torch.Tensor,
) -> torch.Tensor:
    ll = get_tp_hc_ll()
    if ll is not None and x.shape[0] <= MAX_ROWS:
        return ll.project(x.contiguous(), packed_down, packed_up)[0]
    if x.shape[-1] != _HC_HIDDEN:
        replicated = _apply_replicated_hc_batch(x, packed_down, packed_up, True)
        if replicated is not None:
            return replicated[0]
        down_weight = restore_qwen4_hc_weight(down_weight, _QWEN4_HC_RANK)
        up_weight = restore_qwen4_hc_weight(up_weight, _QWEN4_HC_WIDTH)
        if x.shape[0] == 1 and x.is_contiguous():
            # MTP follow-up drafts: the M=1 combine route's two Triton kernels.
            # Grid RANK leaves the injection store masked off.
            width = x.shape[1]
            dim = width // _HC_COUNT
            rank = _HC_RANK_BY_WIDTH[width]
            lora = x.new_empty((1, rank))
            block = x.new_empty((1, dim))
            _qwen38_hc_down_silu_inject_kernel[(rank,)](
                x,
                down_weight,
                lora,
                lora,
                K=width,
                BLOCK_K=256,
                RANK_VALUE=rank,
                HC_COUNT=_HC_COUNT,
                num_warps=4,
            )
            _qwen38_hc_up_gate_mix_row4_kernel[(triton.cdiv(dim, 4),)](
                lora,
                up_weight,
                x,
                block,
                K=rank,
                HC_DIMENSION=dim,
                HC_COUNT=_HC_COUNT,
                BLOCK_N=4,
                BLOCK_K=triton.next_power_of_2(rank),
                num_warps=4,
            )
            return block
    lora = torch.ops.vllm.qwen4_exp_hc_silu(
        torch.nn.functional.linear(x, down_weight), _HC_COUNT
    )
    gate = torch.nn.functional.linear(lora, up_weight)
    return torch.ops.vllm.qwen4_exp_hc_gate_mix(x, gate, _HC_COUNT)


def _qwen38_sm70_fp16_fused_hc_no_combine_fake(
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    packed_down: torch.Tensor,
    packed_up: torch.Tensor,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], x.shape[-1] // _HC_COUNT))


direct_register_custom_op(
    op_name="qwen38_sm70_fp16_fused_hc_no_combine",
    op_func=_qwen38_sm70_fp16_fused_hc_no_combine,
    fake_impl=_qwen38_sm70_fp16_fused_hc_no_combine_fake,
)


__all__ = [
    "_qwen38_hc_down_local_shard_kernel",
    "_qwen38_hc_up_local_gate_kernel",
    "enable_qwen38_sm70_fp16_fused_hc",
    "maybe_apply_qwen38_sm70_fp16_fused_hc",
    "maybe_apply_qwen38_sm70_fp16_fused_hc_no_combine",
    "maybe_apply_sm70_hc_prefill_down",
]
