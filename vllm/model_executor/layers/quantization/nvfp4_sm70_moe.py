# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native SM70 TurboMind NVFP4 MoE for validated expert shapes.

The route keeps ModelOpt W4A16_NVFP4 expert weights packed. It combines the
checkpoint's FP8 block scales with its explicit ModelOpt global scales once at
load time, repacks both tensors for TurboMind, and never materializes an FP16
expert-weight copy.
"""

from __future__ import annotations

import os
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, ClassVar, Final, Literal

import torch
from torch.nn import Parameter

from vllm import _custom_ops as ops
from vllm import _sm70_ops as sm70_ops
from vllm import envs
from vllm.config.vllm import get_current_vllm_config_or_none
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import (
    FusedMoEConfig,
    FusedMoEMethodBase,
    FusedMoEQuantConfig,
    MoEActivation,
    RoutedExperts,
    SharedExperts,
)
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptNvFp4Config,
    ModelOptNvFp4FusedMoE,
)
from vllm.model_executor.layers.quantization.sm70_turbomind import (
    NVFP4_GROUP_SIZE,
    is_exact_sm70_cuda,
)
from vllm.model_executor.layers.quantization.utils.sm70_layer_workspaces import (
    workspace_pool,
)
from vllm.triton_utils import tl, triton
from vllm.v1.lane.scope import in_lane, scoped_buffer, scoped_get, scoped_set

logger = init_logger(__name__)

_DEBUG_DFLASH_NVFP4_TRACE = bool(
    int(os.getenv("VLLM_DFLASH_DEBUG_TARGET_LAYER_TRACE", "0"))
)
_DFLASH_NVFP4_TRACE_ARMED = False


def arm_dflash_nvfp4_trace() -> None:
    global _DFLASH_NVFP4_TRACE_ARMED
    if _DEBUG_DFLASH_NVFP4_TRACE:
        _DFLASH_NVFP4_TRACE_ARMED = True


_SUPPORTED_CONTRACTS: Final = {
    # (hidden size, global expert intermediate size, experts, top-k)
    (2048, 512, 256, 8),  # Qwen3.6-35B-A3B
    (2560, 640, 512, 10),  # Qwen3.8-Flash-Next
    (4096, 2048, 288, 8),  # GLM-5.3-Flash
}
_SUPPORTED_TP_SIZES: Final = (1, 2, 4)
_GRAPH_SAFE_MAX_TOKENS: Final = 18
_GROUPED_DECODE_MAX_TOKENS: Final = 64
_RAW_GROUPED_WIDE_MIN_TOKENS: Final = 41
_RAW_GROUPED_NARROW_MAX_TOKENS: Final = 5
_COMPACT_GROUPED_MAX_SLOTS: Final = 80
# V100 real-shape M=1 tuning favors 16 warps. This retains checkpoint NVFP4,
# FP32 MMA accumulation, and the FP16 W13 output boundary; only the order in
# which the FP32 K partitions are joined changes from the former split-8 plan.
_QWEN38_QPN_M1_W13_SPLIT_K: Final = 16
_QWEN38_QPN_M1_W2_SPLIT_K: Final = 1
_QWEN38_INDEXED_PREFILL_MIN_TOKENS: Final = 128
_QFN_PREFILL_GEOMETRY: Final = (512, 2560, 160, 10)
_QWEN4_PREFILL_GEOMETRY: Final = (256, 2048, 128, 8)
_INDEXED_PREFILL_GEOMETRIES: Final = (_QFN_PREFILL_GEOMETRY, _QWEN4_PREFILL_GEOMETRY)
_QWEN38_QPN_MTP5_W13_SPLIT_K: Final = 4
# Split choices retained by the per-width performance screen. The direct
# kernel is deterministic, but TurboMind's grouped baseline can autotune to a
# different reduction order in a new process; quality admission therefore
# uses an independent FP32 oracle and endpoint datasets, not baseline bitwise
# identity alone.
_QWEN38_QPN_BATCH_W13_SPLIT_K: Final = {2: 10, 4: 5, 8: 4, 16: 1}
_QWEN38_DYNAMIC_QPN_BATCH_W13_SPLIT_K: Final = {
    2: 10,
    3: 8,
    4: 5,
    5: 4,
    6: 8,
    7: 8,
    8: 4,
    9: 4,
    10: 4,
    11: 4,
    12: 4,
    13: 5,
    14: 5,
    15: 4,
    16: 1,
}
_QWEN38_QPN_BATCH_FUSED_W13_TOKENS: Final = frozenset((4, 8, 16))
_QWEN38_RAW_SCALE_WORKSPACE_ELEMENTS: Final = 512 * 160 * 320
_qwen38_raw_scale_workspaces: dict[int, torch.Tensor] = {}
_nvfp4_decode_scratch_workspaces: dict[tuple[int, ...], dict[str, torch.Tensor]] = {}


def clear_sm70_nvfp4_moe_workspaces() -> None:
    """Release Qwen3.8 raw-scale and NVFP4 decode scratch workspace ownership."""
    _qwen38_raw_scale_workspaces.clear()
    workspace_pool("nvfp4_moe_decode_scratch", _nvfp4_decode_scratch_workspaces).clear()


def _raw_scales_match_prepared(
    workspace: torch.Tensor,
    codes: torch.Tensor,
    globals_: torch.Tensor,
    prepared: torch.Tensor,
    interleaved: bool,
) -> bool:
    """Admit both prefill scales and the effective QPN decode scales."""
    sm70_ops.nvfp4_expand_raw_scales_sm70_out(
        workspace, codes, globals_, interleaved, False
    )
    if not torch.equal(workspace, prepared):
        return False
    sm70_ops.nvfp4_expand_raw_scales_sm70_out(
        workspace, codes, globals_, interleaved, True
    )
    return torch.equal(workspace, prepared * 16384.0)


def _get_qwen38_raw_scale_workspace(device: torch.device) -> torch.Tensor:
    # The persistent views below share one expansion buffer across layers.
    # Concurrent microbatches could overwrite it before a GEMM consumes it.
    # Reject at load time, without adding synchronization to decode.
    config = get_current_vllm_config_or_none()
    if config is not None and config.parallel_config.use_ubatching:
        raise NotImplementedError(
            "SM70 raw-scale storage uses a shared expansion workspace and "
            "cannot be combined with DBO or microbatching. Disable "
            "VLLM_SM70_NVFP4_QWEN38_MOE_RAW_SCALE to use prepared scales."
        )
    device_index = device.index
    if device_index is None:
        device_index = torch.accelerator.current_device_index()
    workspace = _qwen38_raw_scale_workspaces.get(device_index)
    if workspace is None:
        workspace = torch.empty(
            _QWEN38_RAW_SCALE_WORKSPACE_ELEMENTS,
            dtype=torch.float16,
            device=device,
        )
        _qwen38_raw_scale_workspaces[device_index] = workspace
    return workspace


_RAW_SCALE_LANE_ATTRS = (
    "w13_tm_scales",
    "w2_tm_scales",
    "w13_strided_ptrs_s",
    "w2_strided_ptrs_s",
    "w13_head_strided_ptrs_s",
    "w13_tail_strided_ptrs_s",
)


def _shift_strided_ptrs(table: torch.Tensor, delta: int) -> torch.Tensor:
    """Copy of a StridedPtr table with every pointer moved by ``delta`` bytes.

    Entries are 16 bytes: an 8-byte (pointer | tag) word, then an int stride
    and padding. Only the pointer word changes; ``delta`` must be a multiple
    of 16 so the low tag bits survive.
    """
    assert delta % 16 == 0, "workspaces are allocator-aligned"
    entries = table.detach().view(torch.int64).view(-1, 2).clone()
    entries[:, 0] += delta
    return entries.view(torch.uint8).view(-1)


def _raw_scale_tables(layer: RoutedExperts, raw_scale: bool) -> Any:
    """Scale views and scale pointer tables for the running forward.

    With raw-scale storage every layer expands its scales into one shared
    workspace, and the GEMM pointer tables point into it. The main runner uses
    the layer's own attributes. A prefill lane (vllm.v1.lane.scope) gets its
    own workspace, the same views on it, and copies of the scale pointer
    tables shifted to it; the weight pointer tables are shared unchanged.
    """
    if not raw_scale or not in_lane():
        return layer
    tables = scoped_get(layer, "_sm70_raw_scale_lane_tables")
    if tables is not None:
        return tables
    main = _get_qwen38_raw_scale_workspace(layer.w13_tm_scales.device)
    lane = scoped_buffer(main, "nvfp4_raw_scale_workspace", main)
    delta = lane.data_ptr() - main.data_ptr()
    tables = SimpleNamespace()
    for name in _RAW_SCALE_LANE_ATTRS:
        src = getattr(layer, name, None)
        if src is None:
            continue
        if name.endswith("_tm_scales"):
            # Same geometry on the lane workspace.
            setattr(
                tables,
                name,
                lane.as_strided(src.size(), src.stride(), src.storage_offset()),
            )
        else:
            setattr(tables, name, _shift_strided_ptrs(src, delta))
    scoped_set(layer, "_sm70_raw_scale_lane_tables", tables)
    return tables


def _use_qwen38_raw_grouped_decode(
    layer: RoutedExperts, x: torch.Tensor, topk_ids: torch.Tensor
) -> bool:
    """Row-independent math also admits MTP verify; no GPU metadata readback.

    Layer flag is established after exact-SM70 preparation, RAW_SCALE
    validation and native-op availability checks. apply checks SM70 again.
    """
    return bool(
        getattr(layer, "sm70_nvfp4_raw_grouped_decode", False)
        and getattr(layer, "sm70_nvfp4_qwen38_raw_scale", False)
        and int(layer.moe_config.tp_size) == 4
        and (
            layer.sm70_nvfp4_num_experts,
            layer.sm70_nvfp4_hidden_size,
            layer.sm70_nvfp4_intermediate_size,
            layer.sm70_nvfp4_top_k,
        )
        == (512, 2560, 160, 10)
        and layer.swiglu_limit is None
        and x.ndim == 2
        and 2 <= x.shape[0] <= 40
        and x.shape[1] == 2560
        and x.dtype == torch.float16
        and x.is_contiguous()
        and topk_ids.shape == (x.shape[0], 10)
        and topk_ids.dtype == torch.int32
        and topk_ids.is_contiguous()
    )


def _use_qwen38_qpn_m1_decode(
    layer: RoutedExperts,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
) -> bool:
    """Admit only the exact validated Qwen3.8 TP4 single-token route."""
    return bool(
        envs.VLLM_SM70_NVFP4_QWEN38_MOE_QPN_M1_DECODE
        and x.shape == (1, 2560)
        and x.dtype == torch.float16
        and x.is_contiguous()
        and topk_ids.shape == (1, 10)
        and topk_ids.dtype == torch.int32
        and topk_ids.is_contiguous()
        and int(layer.moe_config.tp_size) == 4
        and int(layer.sm70_nvfp4_num_experts) == 512
        and int(layer.sm70_nvfp4_hidden_size) == 2560
        and int(layer.sm70_nvfp4_intermediate_size) == 160
        and int(layer.sm70_nvfp4_top_k) == 10
    )


def _use_glm53_qpn_w13_q8(
    layer: RoutedExperts,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    fused_permute: bool,
) -> bool:
    """Admit the exact GLM-5.3 TP8 eight-token W13 route."""
    return bool(
        fused_permute
        and getattr(layer, "sm70_glm53_qpn_w13_q8", False)
        and x.shape == (8, 4096)
        and x.dtype == torch.float16
        and x.is_contiguous()
        and topk_ids.shape == (8, 8)
        and topk_ids.dtype == torch.int32
        and topk_ids.is_contiguous()
        and int(layer.moe_config.tp_size) == 8
        and int(layer.sm70_nvfp4_num_experts) == 288
        and int(layer.sm70_nvfp4_hidden_size) == 4096
        and int(layer.sm70_nvfp4_intermediate_size) == 256
        and int(layer.sm70_nvfp4_top_k) == 8
    )


def _use_qwen38_indexed_prefill(
    layer: RoutedExperts,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
) -> bool:
    """Admit long TP4 W13 prefill batches for the supported expert layouts."""
    geometry = (
        layer.sm70_nvfp4_num_experts,
        layer.sm70_nvfp4_hidden_size,
        layer.sm70_nvfp4_intermediate_size,
        layer.sm70_nvfp4_top_k,
    )
    return bool(
        getattr(
            layer,
            "sm70_nvfp4_qwen38_indexed_prefill",
            envs.VLLM_SM70_NVFP4_QWEN38_MOE_INDEXED_PREFILL,
        )
        and envs.VLLM_SM70_NVFP4_MOE_GROUPED_PREFILL
        and x.ndim == 2
        and x.shape[0] >= _QWEN38_INDEXED_PREFILL_MIN_TOKENS
        and x.shape[1] == layer.sm70_nvfp4_hidden_size
        and x.dtype == torch.float16
        and x.is_contiguous()
        and topk_ids.shape == (x.shape[0], layer.sm70_nvfp4_top_k)
        and topk_ids.dtype == torch.int32
        and topk_ids.is_contiguous()
        and int(layer.moe_config.tp_size) == 4
        and geometry in _INDEXED_PREFILL_GEOMETRIES
    )


def _use_qwen38_qpn_batch_decode(
    layer: RoutedExperts,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
) -> bool:
    """Admit the screened Qwen3.8 TP4 no-MTP CUDA Graph batch widths."""
    tokens = x.shape[0]
    split_table = (
        _QWEN38_DYNAMIC_QPN_BATCH_W13_SPLIT_K
        if envs.VLLM_SM70_NVFP4_QWEN38_MOE_QPN_DYNAMIC_DECODE
        else _QWEN38_QPN_BATCH_W13_SPLIT_K
    )
    return bool(
        envs.VLLM_SM70_NVFP4_QWEN38_MOE_QPN_BATCH_DECODE
        and tokens in split_table
        and x.shape == (tokens, 2560)
        and x.dtype == torch.float16
        and x.is_contiguous()
        and topk_ids.shape == (tokens, 10)
        and topk_ids.dtype == torch.int32
        and topk_ids.is_contiguous()
        and int(layer.moe_config.tp_size) == 4
        and int(layer.sm70_nvfp4_num_experts) == 512
        and int(layer.sm70_nvfp4_hidden_size) == 2560
        and int(layer.sm70_nvfp4_intermediate_size) == 160
        and int(layer.sm70_nvfp4_top_k) == 10
    )


def _use_qwen38_qpn_batch_fused_w13(
    layer: RoutedExperts,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
) -> bool:
    """Admit the retained split-preserving W13+SwiGLU fusion widths."""
    return bool(
        envs.VLLM_SM70_NVFP4_QWEN38_MOE_QPN_BATCH_FUSED_W13
        and x.shape[0] in _QWEN38_QPN_BATCH_FUSED_W13_TOKENS
        and layer.swiglu_limit is None
        and sm70_ops.has_nvfp4_qpn_w13_swiglu_batch_dispatch()
        and _use_qwen38_qpn_batch_decode(layer, x, topk_ids)
    )


def _grouped_decode_context_ok() -> bool:
    """Use CPU metadata, never GPU readback, to exclude prefill and verify."""
    if not is_forward_context_available():
        return False
    context = get_forward_context()
    metadata = context.attn_metadata
    # DBO/list metadata needs per-microbatch ownership, not a shared decision.
    if not isinstance(metadata, dict) or not metadata:
        return False
    key = "sm70_grouped_moe_decode"
    if key not in context.additional_kwargs:
        seen_decode = False
        allowed = True
        for meta in metadata.values():
            prefills = getattr(meta, "num_prefills", 0)
            prefill_tokens = getattr(meta, "num_prefill_tokens", 0)
            if (
                not isinstance(prefills, int)
                or not isinstance(prefill_tokens, int)
                or prefills != 0
                or prefill_tokens != 0
            ):
                allowed = False
                break
            max_query = getattr(meta, "max_query_len", None)
            if max_query is not None:
                if not isinstance(max_query, int) or max_query != 1:
                    allowed = False
                    break
                seen_decode = True
            num_decodes = getattr(meta, "num_decodes", None)
            if num_decodes is not None:
                decode_tokens = getattr(meta, "num_decode_tokens", None)
                if (
                    not isinstance(num_decodes, int)
                    or not isinstance(decode_tokens, int)
                    or decode_tokens != num_decodes
                ):
                    allowed = False
                    break
                seen_decode |= num_decodes > 0
        context.additional_kwargs[key] = bool(allowed and seen_decode)
    return bool(context.additional_kwargs[key])


def _use_grouped_decode(layer, x: torch.Tensor, topk_ids: torch.Tensor) -> bool:
    """Local operator contract only; no TP/KV/scheduler/model-name binding."""
    return bool(
        getattr(layer, "sm70_nvfp4_grouped_decode", False)
        and x.ndim == 2
        and x.shape[0] in (8, 16)
        and x.shape[1] == 2560
        and x.dtype == torch.float16
        and x.is_contiguous()
        and topk_ids.shape == (x.shape[0], 10)
        and topk_ids.dtype == torch.int32
        and topk_ids.is_contiguous()
        and _grouped_decode_context_ok()
    )


def _use_grouped_decode_v154(
    layer: RoutedExperts,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> bool:
    # apply() has already checked SM70, activation dtype and routing shapes.
    return bool(
        getattr(layer, "sm70_nvfp4_grouped_decode_v154", False)
        and 2 <= x.shape[0] <= _GROUPED_DECODE_MAX_TOKENS
        and x.is_contiguous()
        and topk_ids.dtype == torch.int32
        and topk_ids.is_contiguous()
        and topk_weights.is_contiguous()
        and is_forward_context_available()
        and get_forward_context().additional_kwargs.get("sm70_nvfp4_decode_only")
    )


def _use_qwen38_qpn_batch_fused_w2(
    layer: RoutedExperts,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
) -> bool:
    """Admit the fixed-order parallel W2 reduction for direct batch QPN."""
    return bool(
        envs.VLLM_SM70_NVFP4_QWEN38_MOE_QPN_BATCH_FUSED_W2
        and sm70_ops.has_nvfp4_qpn_w2_reduce_dispatch()
        and _use_qwen38_qpn_batch_decode(layer, x, topk_ids)
    )


def _use_qwen38_qpn_mtp5_decode(
    layer: RoutedExperts,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
) -> bool:
    """Admit only the exact Qwen3.8 TP4 MTP4 verifier route."""
    return bool(
        envs.VLLM_SM70_NVFP4_QWEN38_MOE_QPN_MTP5_DECODE
        and x.shape == (5, 2560)
        and x.dtype == torch.float16
        and x.is_contiguous()
        and topk_ids.shape == (5, 10)
        and topk_ids.dtype == torch.int32
        and topk_ids.is_contiguous()
        and int(layer.moe_config.tp_size) == 4
        and int(layer.sm70_nvfp4_num_experts) == 512
        and int(layer.sm70_nvfp4_hidden_size) == 2560
        and int(layer.sm70_nvfp4_intermediate_size) == 160
        and int(layer.sm70_nvfp4_top_k) == 10
    )


def _use_grouped_mtp5(layer, x: torch.Tensor, topk_ids: torch.Tensor) -> bool:
    """Keep MTP's admitted split4 arithmetic while sharing expert weights."""
    return bool(
        getattr(layer, "sm70_nvfp4_grouped_mtp5", False)
        and _use_qwen38_qpn_mtp5_decode(layer, x, topk_ids)
    )


@triton.jit
def _prepare_single_token_slots_kernel(
    input_ptr,
    topk_ids_ptr,
    expanded_input_ptr,
    active_expert_ids_ptr,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    slot = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < HIDDEN
    values = tl.load(input_ptr + offsets, mask=mask, other=0.0)
    tl.store(expanded_input_ptr + slot * HIDDEN + offsets, values, mask=mask)
    expert_id = tl.load(topk_ids_ptr + slot)
    tl.store(active_expert_ids_ptr + slot, expert_id.to(tl.int32))


def _prepare_single_token_slots(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    expanded_input: torch.Tensor,
    active_expert_ids: torch.Tensor,
) -> None:
    top_k = topk_ids.numel()
    hidden = x.shape[1]
    if x.shape[0] != 1 or tuple(topk_ids.shape) != (1, top_k):
        raise ValueError("SM70 NVFP4 direct routing requires one input token.")
    if tuple(expanded_input.shape) != (top_k, hidden):
        raise ValueError("SM70 NVFP4 direct routing buffer shape mismatch.")
    if active_expert_ids.numel() != top_k:
        raise ValueError("SM70 NVFP4 direct expert-ID buffer shape mismatch.")
    _prepare_single_token_slots_kernel[(top_k,)](
        x,
        topk_ids,
        expanded_input,
        active_expert_ids,
        HIDDEN=hidden,
        BLOCK=triton.next_power_of_2(hidden),
        num_warps=8,
    )


@triton.jit
def _single_token_weighted_reduce_kernel(
    expert_output_ptr,
    topk_weights_ptr,
    output_ptr,
    HIDDEN: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < HIDDEN
    acc = tl.zeros((BLOCK,), tl.float32)
    for slot in tl.static_range(0, TOP_K):
        values = tl.load(
            expert_output_ptr + slot * HIDDEN + offsets,
            mask=mask,
            other=0.0,
        )
        weight = tl.load(topk_weights_ptr + slot)
        acc += values.to(tl.float32) * weight
    tl.store(output_ptr + offsets, acc, mask=mask)


def _single_token_weighted_reduce(
    expert_output: torch.Tensor,
    topk_weights: torch.Tensor,
    output: torch.Tensor,
) -> None:
    top_k, hidden = expert_output.shape
    if tuple(topk_weights.shape) != (1, top_k) or tuple(output.shape) != (1, hidden):
        raise ValueError("SM70 NVFP4 direct weighted-reduce shape mismatch.")
    block = 256
    _single_token_weighted_reduce_kernel[(triton.cdiv(hidden, block),)](
        expert_output,
        topk_weights,
        output,
        HIDDEN=hidden,
        TOP_K=top_k,
        BLOCK=block,
        num_warps=4,
    )


@triton.jit
def _mtp_weighted_reduce_kernel(
    expert_output_ptr,
    topk_weights_ptr,
    output_ptr,
    HIDDEN: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < HIDDEN
    acc = tl.zeros((BLOCK,), tl.float32)
    for slot in tl.static_range(0, TOP_K):
        route = token * TOP_K + slot
        values = tl.load(
            expert_output_ptr + route * HIDDEN + offsets,
            mask=mask,
            other=0.0,
        )
        weight = tl.load(topk_weights_ptr + route)
        acc += values.to(tl.float32) * weight
    tl.store(output_ptr + token * HIDDEN + offsets, acc, mask=mask)


def _mtp_weighted_reduce(
    expert_output: torch.Tensor,
    topk_weights: torch.Tensor,
    output: torch.Tensor,
) -> None:
    tokens, top_k = topk_weights.shape
    hidden = expert_output.shape[1]
    if tuple(expert_output.shape) != (tokens * top_k, hidden):
        raise ValueError("SM70 NVFP4 MTP direct expert-output shape mismatch.")
    if tuple(output.shape) != (tokens, hidden):
        raise ValueError("SM70 NVFP4 MTP direct weighted-reduce shape mismatch.")
    block = 256
    _mtp_weighted_reduce_kernel[(tokens, triton.cdiv(hidden, block))](
        expert_output,
        topk_weights,
        output,
        HIDDEN=hidden,
        TOP_K=top_k,
        BLOCK=block,
        num_warps=4,
    )


@triton.jit
def _prepare_compact_slot_groups_kernel(
    sorted_expert_ids_ptr,
    compact_offsets_ptr,
    active_expert_ids_ptr,
    TOTAL_SLOTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK)
    valid = offsets < TOTAL_SLOTS
    expert_ids = tl.load(
        sorted_expert_ids_ptr + offsets,
        mask=valid,
        other=-1,
    )
    tl.store(
        compact_offsets_ptr + offsets,
        offsets,
        mask=offsets <= TOTAL_SLOTS,
    )
    tl.store(
        active_expert_ids_ptr + offsets,
        expert_ids,
        mask=valid,
    )


def _prepare_compact_slot_groups(
    sorted_expert_ids: torch.Tensor,
    compact_offsets: torch.Tensor,
    active_expert_ids: torch.Tensor,
) -> None:
    total_slots = sorted_expert_ids.numel()
    if not (0 < total_slots <= _COMPACT_GROUPED_MAX_SLOTS):
        raise ValueError(f"Unsupported SM70 NVFP4 active-expert slots: {total_slots}")
    block = triton.next_power_of_2(total_slots + 1)
    # TurboMind's compact grouped dispatch forces one row per group. Keep each
    # routed slot independent even when adjacent slots select the same expert;
    # coalescing duplicate expert IDs would make the forced one-row scheduler
    # silently skip or miscompute the additional rows.
    _prepare_compact_slot_groups_kernel[(1,)](
        sorted_expert_ids,
        compact_offsets,
        active_expert_ids,
        TOTAL_SLOTS=total_slots,
        BLOCK=block,
        num_warps=1,
    )


@triton.jit
def _prepare_compact_expert_groups_kernel(
    sorted_expert_ids_ptr,
    compact_offsets_ptr,
    active_expert_ids_ptr,
    TOTAL_SLOTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK)
    valid = offsets < TOTAL_SLOTS
    expert_ids = tl.load(
        sorted_expert_ids_ptr + offsets,
        mask=valid,
        other=-1,
    )
    previous_ids = tl.load(
        sorted_expert_ids_ptr + offsets - 1,
        mask=valid & (offsets > 0),
        other=-2,
    )
    is_boundary = valid & ((offsets == 0) | (expert_ids != previous_ids))
    active_indices = tl.cumsum(is_boundary.to(tl.int32), axis=0) - 1

    tl.store(
        compact_offsets_ptr + offsets,
        TOTAL_SLOTS,
        mask=offsets <= TOTAL_SLOTS,
    )
    tl.store(
        active_expert_ids_ptr + offsets,
        0,
        mask=valid,
    )
    tl.store(
        compact_offsets_ptr + active_indices,
        offsets,
        mask=is_boundary,
    )
    tl.store(
        active_expert_ids_ptr + active_indices,
        expert_ids,
        mask=is_boundary,
    )


def _prepare_compact_expert_groups(
    sorted_expert_ids: torch.Tensor,
    compact_offsets: torch.Tensor,
    active_expert_ids: torch.Tensor,
) -> None:
    total_slots = sorted_expert_ids.numel()
    max_slots = _COMPACT_GROUPED_MAX_SLOTS
    if not (0 < total_slots <= max_slots):
        raise ValueError(f"Unsupported SM70 NVFP4 active-expert slots: {total_slots}")
    block = triton.next_power_of_2(total_slots + 1)
    _prepare_compact_expert_groups_kernel[(1,)](
        sorted_expert_ids,
        compact_offsets,
        active_expert_ids,
        TOTAL_SLOTS=total_slots,
        BLOCK=block,
        num_warps=1,
    )


def _use_glm53_grouped_expert_rows(
    layer: RoutedExperts,
    num_tokens: int,
) -> bool:
    return bool(
        envs.VLLM_SM70_NVFP4_MOE_GROUPED_EXPERT_ROWS
        and num_tokens > 1
        and _use_compact_grouped(num_tokens, int(layer.sm70_nvfp4_top_k))
        and int(layer.moe_config.tp_size) in (4, 8)
        and int(layer.sm70_nvfp4_num_experts) == 288
        and int(layer.sm70_nvfp4_hidden_size) == 4096
        and int(layer.sm70_nvfp4_intermediate_size) in (256, 512)
        and int(layer.sm70_nvfp4_top_k) == 8
    )


def _use_glm53_fused_permute_q8(
    layer: RoutedExperts,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
) -> bool:
    return bool(
        getattr(layer, "sm70_glm53_fused_permute_q8", False)
        and _use_glm53_grouped_expert_rows(layer, x.shape[0])
        and tuple(x.shape) == (8, 4096)
        and x.is_contiguous()
        and tuple(topk_ids.shape) == (8, 8)
        and topk_ids.dtype == torch.int32
        and topk_ids.is_contiguous()
        and topk_ids.device == x.device
    )


def _use_compact_grouped(num_tokens: int, top_k: int) -> bool:
    """Bound compact dispatch by its routed-row workload, not batch size."""
    total_slots = num_tokens * top_k
    return 0 < total_slots <= _COMPACT_GROUPED_MAX_SLOTS


def validate_nvfp4_sm70_moe_contract(moe: FusedMoEConfig) -> None:
    """Reject every topology outside the validated SM70 NVFP4 contract."""
    local_intermediate = moe.intermediate_size_per_partition
    global_intermediate = local_intermediate * max(moe.tp_size, 1)
    contract = (
        moe.hidden_dim,
        global_intermediate,
        moe.num_experts,
        moe.experts_per_token,
    )
    glm53_tp8 = moe.tp_size == 8 and contract == (4096, 2048, 288, 8)
    # The cropped HYV4 Flash validation checkpoint uses the same experts at TP1.
    hy4_flash = moe.tp_size in (1, 4) and contract == (1536, 1536, 512, 16)
    if moe.tp_size not in _SUPPORTED_TP_SIZES and not glm53_tp8:
        raise NotImplementedError(
            "SM70 TurboMind NVFP4 MoE currently supports tensor parallel "
            f"sizes {_SUPPORTED_TP_SIZES}, plus GLM-5.3 TP8; got {moe.tp_size}."
        )
    if local_intermediate <= 0 or local_intermediate % NVFP4_GROUP_SIZE:
        raise NotImplementedError(
            "SM70 TurboMind NVFP4 MoE requires a positive local intermediate "
            f"size divisible by {NVFP4_GROUP_SIZE}, got {local_intermediate}."
        )
    if contract not in _SUPPORTED_CONTRACTS and not hy4_flash:
        raise NotImplementedError(
            "SM70 TurboMind NVFP4 MoE shape is not validated: "
            f"hidden={moe.hidden_dim}, intermediate={global_intermediate}, "
            f"experts={moe.num_experts}, top_k={moe.experts_per_token}. "
            f"Supported contracts: {sorted(_SUPPORTED_CONTRACTS)}, "
            "plus HYV4 Flash TP1/TP4."
        )
    if moe.moe_parallel_config.use_all2all_kernels:
        raise NotImplementedError(
            "SM70 TurboMind NVFP4 MoE does not support DP+EP all-to-all."
        )


_CheckpointFormat = Literal["modelopt", "compressed-tensors"]
_CHECKPOINT_FIELDS: Final = {
    "modelopt": (
        "w13_weight",
        "w2_weight",
        "w13_weight_scale_2",
        "w2_weight_scale_2",
        "w13_input_scale",
        "w2_input_scale",
    ),
    "compressed-tensors": (
        "w13_weight_packed",
        "w2_weight_packed",
        "w13_weight_global_scale",
        "w2_weight_global_scale",
        "w13_input_global_scale",
        "w2_input_global_scale",
    ),
}


def _validate_weight_layout(
    layer: RoutedExperts, *, checkpoint_format: _CheckpointFormat
) -> None:
    w13_weight, w2_weight, w13_global, w2_global, *_ = _CHECKPOINT_FIELDS[
        checkpoint_format
    ]
    local_experts = int(layer.local_num_experts)
    hidden = int(layer.moe_config.hidden_dim)
    intermediate = int(layer.moe_config.intermediate_size_per_partition)
    expected = {
        w13_weight: (local_experts, 2 * intermediate, hidden // 2),
        "w13_weight_scale": (
            local_experts,
            2 * intermediate,
            hidden // NVFP4_GROUP_SIZE,
        ),
        w13_global: (local_experts, 2),
        w2_weight: (local_experts, hidden, intermediate // 2),
        "w2_weight_scale": (
            local_experts,
            hidden,
            intermediate // NVFP4_GROUP_SIZE,
        ),
        w2_global: (local_experts,),
    }
    tensors = {name: getattr(layer, name) for name in expected}
    for name, shape in expected.items():
        if tuple(tensors[name].shape) != shape:
            raise ValueError(
                f"SM70 NVFP4 MoE layout mismatch for {name}: "
                f"expected {shape}, got {tuple(tensors[name].shape)}."
            )
    if any(tensors[name].dtype != torch.uint8 for name in (w13_weight, w2_weight)):
        raise TypeError("SM70 NVFP4 MoE requires packed uint8 expert weights.")
    if (
        layer.w13_weight_scale.dtype != torch.float8_e4m3fn
        or layer.w2_weight_scale.dtype != torch.float8_e4m3fn
    ):
        raise TypeError("SM70 NVFP4 MoE requires FP8 E4M3 block scales.")


class NvFp4SM70MoEMethod(FusedMoEMethodBase):
    """Prepare and run native SM70 experts from loaded NVFP4 tensors."""

    _checkpoint_format: ClassVar[_CheckpointFormat] = "modelopt"

    def __init__(self, moe_config: FusedMoEConfig) -> None:
        FusedMoEMethodBase.__init__(self, moe_config)
        self.use_a16 = True
        self.use_global_sf = False
        validate_nvfp4_sm70_moe_contract(moe_config)

    @property
    def supports_eplb(self) -> bool:
        return False

    def maybe_make_prepare_finalize(
        self,
        routing_tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        # This method owns routing, TurboMind expert GEMMs, and unpermutation.
        # Do not wrap it in the generic modular-kernel path.
        del routing_tables
        return None

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        required_ops = (
            "nvfp4_sm70_prepare",
            "nvfp4_moe_dense_stage_sm70_out",
            "awq_moe_build_strided_ptrs",
        )
        missing = [name for name in required_ops if not hasattr(torch.ops._C, name)]
        if (
            envs.VLLM_SM70_NVFP4_QWEN38_MOE_QPN_M1_DECODE
            or envs.VLLM_SM70_NVFP4_QWEN38_MOE_QPN_BATCH_DECODE
        ) and not sm70_ops.has_nvfp4_qpn_m1_dispatch():
            missing.append("nvfp4_moe_qpn_m1_sm70_out")
        w2_direct_reduce_requested = bool(
            envs.VLLM_SM70_NVFP4_QWEN38_MOE_W2_DIRECT_REDUCE
        )
        w2_direct_reduce_available = sm70_ops.has_nvfp4_qwen38_w2_direct_reduce()
        w2_direct_reduce_explicit = (
            "VLLM_SM70_NVFP4_QWEN38_MOE_W2_DIRECT_REDUCE" in os.environ
        )
        if (
            w2_direct_reduce_requested
            and not w2_direct_reduce_available
            and w2_direct_reduce_explicit
        ):
            missing.append("nvfp4_qwen38_w2_direct_reduce_out")
        elif w2_direct_reduce_requested and not w2_direct_reduce_available:
            logger.warning_once(
                "The default SM70 Qwen3.8 W2 direct-reduce op is absent from "
                "the loaded extension; retaining separate W2 and weighted "
                "reduce kernels. Explicit opt-in fails closed."
            )
        if (
            envs.VLLM_SM70_NVFP4_QWEN38_MOE_QPN_MTP5_DECODE
            and not sm70_ops.has_nvfp4_qpn_mtp5_dispatch()
        ):
            missing.append("nvfp4_moe_qpn_mtp5_sm70_out")
        indexed_prefill_ops = {
            "nvfp4_moe_indexed_dense_stage_sm70_out": hasattr(
                torch.ops._C, "nvfp4_moe_indexed_dense_stage_sm70_out"
            ),
            "moe_permute_metadata_with_scratch": hasattr(
                torch.ops._moe_C, "moe_permute_metadata_with_scratch"
            ),
        }
        indexed_prefill_requested = bool(
            envs.VLLM_SM70_NVFP4_QWEN38_MOE_INDEXED_PREFILL
        )
        indexed_prefill_available = all(indexed_prefill_ops.values())
        indexed_prefill_explicit = (
            "VLLM_SM70_NVFP4_QWEN38_MOE_INDEXED_PREFILL" in os.environ
        )
        if (
            indexed_prefill_requested
            and not indexed_prefill_available
            and indexed_prefill_explicit
        ):
            missing.extend(
                name for name, available in indexed_prefill_ops.items() if not available
            )
        elif indexed_prefill_requested and not indexed_prefill_available:
            logger.warning_once(
                "The default SM70 Qwen3.8 indexed-A prefill route is not "
                "present in the loaded extension; falling back to the "
                "materialized-input route. Explicitly setting "
                "VLLM_SM70_NVFP4_QWEN38_MOE_INDEXED_PREFILL=1 fails closed."
            )
        if missing:
            raise RuntimeError(
                "SM70 NVFP4 MoE requires the TurboMind extension "
                "with " + ", ".join(missing) + "."
            )
        if not hasattr(torch.ops._moe_C, "moe_permute_with_scratch"):
            raise RuntimeError("SM70 NVFP4 MoE requires graph-safe MoE permute ops.")
        if self.moe.has_bias:
            raise NotImplementedError("SM70 NVFP4 MoE does not support expert bias.")
        if layer.activation != MoEActivation.SILU:
            raise NotImplementedError(
                "SM70 NVFP4 MoE currently supports SwiGLU/SILU only."
            )
        if layer.apply_router_weight_on_input:
            raise NotImplementedError(
                "SM70 NVFP4 MoE does not support router weights on input."
            )
        if layer.expert_map is not None:
            raise NotImplementedError(
                "SM70 NVFP4 MoE currently requires fully replicated experts."
            )
        if layer.local_num_experts != layer.global_num_experts:
            raise NotImplementedError(
                "SM70 NVFP4 MoE currently requires local and global experts to match."
            )

        validate_nvfp4_sm70_moe_contract(layer.moe_config)
        checkpoint_format = self._checkpoint_format
        _validate_weight_layout(layer, checkpoint_format=checkpoint_format)
        checkpoint_fields = _CHECKPOINT_FIELDS[checkpoint_format]
        w13_name, w2_name, w13_global_name, w2_global_name, *_ = checkpoint_fields
        w13_weight = getattr(layer, w13_name).data
        w2_weight = getattr(layer, w2_name).data
        w13_globals = getattr(layer, w13_global_name).data.float()
        w2_globals = getattr(layer, w2_global_name).data.float()
        if checkpoint_format == "compressed-tensors":
            # Compressed-tensors stores the inverse dequantization multiplier.
            w13_globals = w13_globals.reciprocal()
            w2_globals = w2_globals.reciprocal()
        num_experts = int(layer.local_num_experts)
        hidden = int(layer.moe_config.hidden_dim)
        intermediate = int(layer.moe_config.intermediate_size_per_partition)
        prefill_geometry = (
            num_experts,
            hidden,
            intermediate,
            int(layer.moe_config.experts_per_token),
        )
        qfn_prefill = prefill_geometry == _QFN_PREFILL_GEOMETRY
        fused_swiglu_requested = bool(
            envs.VLLM_SM70_NVFP4_QWEN38_MOE_FUSED_SWIGLU_PREFILL
            and int(layer.moe_config.tp_size) == 4
            and prefill_geometry in _INDEXED_PREFILL_GEOMETRIES
            and layer.swiglu_limit is None
        )
        fused_swiglu_available = hasattr(
            torch.ops._C, "nvfp4_moe_indexed_fused_swiglu_sm70_out"
        )
        fused_swiglu_explicit = (
            "VLLM_SM70_NVFP4_QWEN38_MOE_FUSED_SWIGLU_PREFILL" in os.environ
        )
        if (
            fused_swiglu_requested
            and not fused_swiglu_available
            and fused_swiglu_explicit
        ):
            raise RuntimeError(
                "SM70 NVFP4 fused-SwiGLU prefill requires the TurboMind "
                "extension with nvfp4_moe_indexed_fused_swiglu_sm70_out."
            )
        if fused_swiglu_requested and not fused_swiglu_available:
            logger.warning_once(
                "The default SM70 NVFP4 fused-SwiGLU prefill op is absent "
                "from the loaded extension; retaining the standalone "
                "activation route. Explicit opt-in fails closed."
            )
        fused_swiglu_prefill = bool(fused_swiglu_requested and fused_swiglu_available)
        fused_swiglu_decode = bool(
            envs.VLLM_SM70_NVFP4_QWEN38_MOE_QPN_M1_DECODE
            and qfn_prefill
            and fused_swiglu_prefill
            and sm70_ops.has_nvfp4_qwen38_w13_fused_swiglu()
        )
        if (
            envs.VLLM_SM70_NVFP4_QWEN38_MOE_QPN_M1_DECODE
            and qfn_prefill
            and fused_swiglu_prefill
            and not fused_swiglu_decode
        ):
            logger.warning_once(
                "The SM70 Qwen3.8 fused W13/SwiGLU decode op is absent; "
                "retaining separate exact W13 and activation kernels."
            )
        fast_prefill = bool(
            qfn_prefill
            and fused_swiglu_prefill
            and envs.VLLM_SM70_NVFP4_QWEN38_MOE_FAST_PREFILL
        )
        raw_scale_requested = bool(
            envs.VLLM_SM70_NVFP4_QWEN38_MOE_RAW_SCALE
            and int(layer.moe_config.tp_size) == 4
            and num_experts == 512
            and hidden == 2560
            and intermediate == 160
            and int(layer.moe_config.experts_per_token) == 10
        )
        raw_scale_available = sm70_ops.has_nvfp4_qpn_raw_scale_dispatch()
        raw_scale_explicit = "VLLM_SM70_NVFP4_QWEN38_MOE_RAW_SCALE" in os.environ
        if raw_scale_requested and not raw_scale_available and raw_scale_explicit:
            raise RuntimeError(
                "SM70 Qwen3.8 raw E4M3 scale storage requires the matching "
                "QPN decode and prefill-expansion operators."
            )
        if raw_scale_requested and not raw_scale_available:
            logger.warning_once(
                "The default SM70 Qwen3.8 raw E4M3 scale operators are not "
                "present; retaining persistent FP16 prepared scales. An "
                "explicit opt-in fails closed."
            )
        raw_scale = bool(raw_scale_requested and raw_scale_available)

        glm53_fused_permute_requested = bool(
            envs.VLLM_SM70_GLM53_MOE_FUSED_PERMUTE_Q8
            and int(layer.moe_config.tp_size) in (4, 8)
            and num_experts == 288
            and hidden == 4096
            and intermediate in (256, 512)
            and int(layer.moe_config.experts_per_token) == 8
        )
        glm53_fused_permute_available = hasattr(
            torch.ops._C, "sm70_glm53_moe_permute_q8_out"
        )
        glm53_fused_permute_explicit = (
            "VLLM_SM70_GLM53_MOE_FUSED_PERMUTE_Q8" in os.environ
        )
        if (
            glm53_fused_permute_requested
            and not glm53_fused_permute_available
            and glm53_fused_permute_explicit
        ):
            raise RuntimeError(
                "SM70 GLM-5.3 fused q8 MoE permute requires the TurboMind "
                "extension with sm70_glm53_moe_permute_q8_out."
            )
        if glm53_fused_permute_requested and not glm53_fused_permute_available:
            logger.warning_once(
                "The default SM70 GLM-5.3 fused q8 MoE permute op is absent "
                "from the loaded extension; retaining the generic graph-safe "
                "permute route. Explicit opt-in fails closed."
            )
        glm53_fused_permute_q8 = bool(
            glm53_fused_permute_requested and glm53_fused_permute_available
        )
        glm53_qpn_w13_requested = bool(
            envs.VLLM_SM70_GLM53_MOE_QPN_W13_Q8
            and glm53_fused_permute_q8
            and int(layer.moe_config.tp_size) == 8
            and num_experts == 288
            and hidden == 4096
            and intermediate == 256
            and int(layer.moe_config.experts_per_token) == 8
        )
        glm53_qpn_w13_available = hasattr(
            torch.ops._C, "nvfp4_glm53_moe_q8_qpn_sm70_out"
        )
        glm53_qpn_w13_explicit = "VLLM_SM70_GLM53_MOE_QPN_W13_Q8" in os.environ
        if (
            glm53_qpn_w13_requested
            and not glm53_qpn_w13_available
            and glm53_qpn_w13_explicit
        ):
            raise RuntimeError(
                "SM70 GLM-5.3 TP8 q8 W13 QPN requires the TurboMind extension "
                "with nvfp4_glm53_moe_q8_qpn_sm70_out."
            )
        if glm53_qpn_w13_requested and not glm53_qpn_w13_available:
            logger.warning_once(
                "The default SM70 GLM-5.3 TP8 q8 W13 QPN op is absent; "
                "retaining the exact TurboMind split-3 path. Explicit opt-in "
                "fails closed."
            )
        glm53_qpn_w13_q8 = bool(glm53_qpn_w13_requested and glm53_qpn_w13_available)

        w13_tm_weights: list[torch.Tensor] = []
        w13_tm_scales: list[torch.Tensor] = []
        w13_meta: list[torch.Tensor] = []
        w2_tm_weights: list[torch.Tensor] = []
        w2_tm_scales: list[torch.Tensor] = []
        w2_meta: list[torch.Tensor] = []

        # Batch the 4-bit unpack and scale multiplication across expert
        # chunks to avoid launching one tiny op per expert per layer during
        # load, while keeping temporary device memory bounded. The
        # per-expert TurboMind repack below is elementwise on identical
        # inputs, so the prepared tensors stay bitwise equal to the
        # per-expert loop this replaces.
        chunk_size = 64
        for start in range(0, num_experts, chunk_size):
            end = min(start + chunk_size, num_experts)

            w13_chunk = w13_weight[start:end]
            w13_unpacked = (
                torch.stack(
                    (
                        (w13_chunk & 15).to(torch.uint8),
                        ((w13_chunk >> 4) & 15).to(torch.uint8),
                    ),
                    dim=-1,
                )
                .flatten(-2)
                .transpose(-1, -2)
                .contiguous()
            )
            w13_scales_chunk = layer.w13_weight_scale[start:end].float().clone()
            w13_global_chunk = w13_globals[start:end]
            w13_scales_chunk[:, :intermediate].mul_(w13_global_chunk[:, 0:1, None])
            w13_scales_chunk[:, intermediate:].mul_(w13_global_chunk[:, 1:2, None])
            w13_scales_half = w13_scales_chunk.half().transpose(-1, -2).contiguous()

            w2_chunk = w2_weight[start:end]
            w2_unpacked = (
                torch.stack(
                    (
                        (w2_chunk & 15).to(torch.uint8),
                        ((w2_chunk >> 4) & 15).to(torch.uint8),
                    ),
                    dim=-1,
                )
                .flatten(-2)
                .transpose(-1, -2)
                .contiguous()
            )
            w2_global_chunk = w2_globals[start:end].reshape(end - start, 1, 1)
            w2_scales_half = (
                (layer.w2_weight_scale[start:end].float() * w2_global_chunk)
                .half()
                .transpose(-1, -2)
                .contiguous()
            )

            for i in range(end - start):
                prepared_w13 = sm70_ops.nvfp4_sm70_prepare(
                    w13_unpacked[i],
                    w13_scales_half[i],
                    NVFP4_GROUP_SIZE,
                    interleave_gated_silu=fused_swiglu_prefill,
                )
                w13_tm_weights.append(prepared_w13[0])
                w13_tm_scales.append(prepared_w13[1])
                if not w13_meta:
                    w13_meta.append(prepared_w13[2])

                prepared_w2 = sm70_ops.nvfp4_sm70_prepare(
                    w2_unpacked[i],
                    w2_scales_half[i],
                    NVFP4_GROUP_SIZE,
                )
                w2_tm_weights.append(prepared_w2[0])
                w2_tm_scales.append(prepared_w2[1])
                if not w2_meta:
                    w2_meta.append(prepared_w2[2])

        layer.w13_tm_weight = Parameter(
            torch.stack(w13_tm_weights), requires_grad=False
        )
        layer.w2_tm_weight = Parameter(torch.stack(w2_tm_weights), requires_grad=False)
        prepared_w13_scales = torch.stack(w13_tm_scales)
        prepared_w2_scales = torch.stack(w2_tm_scales)
        w13_k_ld = int(w13_meta[0][0].item())
        w13_q_ld = int(w13_meta[0][1].item())
        w2_k_ld = int(w2_meta[0][0].item())
        w2_q_ld = int(w2_meta[0][1].item())
        # Free the per-expert prepare outputs before the persistent per-layer
        # tables below are allocated. Otherwise those small tables land between
        # the per-expert blocks and pin mostly empty pages once they are freed.
        del w13_tm_weights, w13_tm_scales, w13_meta, prepared_w13
        del w2_tm_weights, w2_tm_scales, w2_meta, prepared_w2
        del w13_unpacked, w13_scales_chunk, w13_scales_half, w2_unpacked, w2_scales_half
        if raw_scale:
            # Extract the raw E4M3 scale codes once per layer from the
            # stacked prepared scales instead of once per expert.
            raw_w13_globals = w13_globals.contiguous()
            if fused_swiglu_prefill:
                physical_global = raw_w13_globals.repeat(1, intermediate)
            else:
                physical_global = raw_w13_globals.repeat_interleave(intermediate, dim=1)
            raw_w13_codes = (
                (prepared_w13_scales.float() / physical_global[:, None, :])
                .to(torch.float8_e4m3fn)
                .view(torch.uint8)
                .contiguous()
            )
            del physical_global
            raw_w2_globals = w2_globals.reshape(num_experts, 1).contiguous()
            raw_w2_codes = (
                (prepared_w2_scales.float() / raw_w2_globals[:, :, None])
                .to(torch.float8_e4m3fn)
                .view(torch.uint8)
                .contiguous()
            )
            scale_workspace = _get_qwen38_raw_scale_workspace(
                layer.w13_tm_weight.device
            )
            w13_workspace = scale_workspace.view(512, 160, 320)
            w2_workspace = scale_workspace[: 512 * 10 * 2560].view(512, 10, 2560)
            w13_exact = _raw_scales_match_prepared(
                w13_workspace,
                raw_w13_codes,
                raw_w13_globals,
                prepared_w13_scales,
                fused_swiglu_prefill,
            )
            w2_exact = _raw_scales_match_prepared(
                w2_workspace,
                raw_w2_codes,
                raw_w2_globals,
                prepared_w2_scales,
                False,
            )
            if not (w13_exact and w2_exact):
                if raw_scale_explicit:
                    raise RuntimeError(
                        "SM70 Qwen3.8 raw E4M3 scale reconstruction is not "
                        "bitwise equal to the prepared FP16 checkpoint scales."
                    )
                logger.warning_once(
                    "SM70 Qwen3.8 raw E4M3 scale reconstruction did not match "
                    "the prepared checkpoint scales; retaining the FP16 scale "
                    "representation."
                )
                raw_scale = False

        if raw_scale:
            layer.w13_raw_scale_codes = Parameter(raw_w13_codes, requires_grad=False)
            layer.w13_raw_global_scales = Parameter(
                raw_w13_globals, requires_grad=False
            )
            layer.w2_raw_scale_codes = Parameter(raw_w2_codes, requires_grad=False)
            layer.w2_raw_global_scales = Parameter(raw_w2_globals, requires_grad=False)
            layer.w13_tm_scales = w13_workspace
            layer.w2_tm_scales = w2_workspace
        else:
            layer.w13_tm_scales = Parameter(prepared_w13_scales, requires_grad=False)
            layer.w2_tm_scales = Parameter(prepared_w2_scales, requires_grad=False)

        w13_ptrs = sm70_ops.awq_moe_build_strided_ptrs(
            layer.w13_tm_weight,
            layer.w13_tm_scales,
            w13_k_ld,
            w13_q_ld,
            num_experts,
        )
        w2_ptrs = sm70_ops.awq_moe_build_strided_ptrs(
            layer.w2_tm_weight,
            layer.w2_tm_scales,
            w2_k_ld,
            w2_q_ld,
            num_experts,
        )
        if fast_prefill:
            # TurboMind packs this exact N320 weight as five contiguous N64
            # tiles per expert. The N256/N64 views therefore partition the
            # existing allocation without copying it. Scales remain a strided
            # N320 view, so both subprojections retain the original q_ld.
            w13_flat = layer.w13_tm_weight.view(num_experts, -1)
            head_words = hidden * 256 // 8
            w13_head_ptrs = sm70_ops.awq_moe_build_strided_ptrs(
                w13_flat[:, :head_words],
                layer.w13_tm_scales[:, :, :256],
                w13_k_ld,
                w13_q_ld,
                num_experts,
            )
            w13_tail_ptrs = sm70_ops.awq_moe_build_strided_ptrs(
                w13_flat[:, head_words:],
                layer.w13_tm_scales[:, :, 256:],
                w13_k_ld,
                w13_q_ld,
                num_experts,
            )
            layer.w13_head_strided_ptrs_w = Parameter(
                w13_head_ptrs[0], requires_grad=False
            )
            layer.w13_head_strided_ptrs_s = Parameter(
                w13_head_ptrs[1], requires_grad=False
            )
            layer.w13_tail_strided_ptrs_w = Parameter(
                w13_tail_ptrs[0], requires_grad=False
            )
            layer.w13_tail_strided_ptrs_s = Parameter(
                w13_tail_ptrs[1], requires_grad=False
            )
        layer.w13_strided_ptrs_w = Parameter(w13_ptrs[0], requires_grad=False)
        layer.w13_strided_ptrs_s = Parameter(w13_ptrs[1], requires_grad=False)
        layer.w2_strided_ptrs_w = Parameter(w2_ptrs[0], requires_grad=False)
        layer.w2_strided_ptrs_s = Parameter(w2_ptrs[1], requires_grad=False)

        layer.sm70_nvfp4_moe = True
        layer.sm70_nvfp4_num_experts = num_experts
        layer.sm70_nvfp4_hidden_size = hidden
        layer.sm70_nvfp4_intermediate_size = intermediate
        layer.sm70_nvfp4_top_k = int(layer.moe_config.experts_per_token)
        layer.sm70_nvfp4_w13_k_dim = hidden
        layer.sm70_nvfp4_w13_n_dim = 2 * intermediate
        layer.sm70_nvfp4_w2_k_dim = intermediate
        layer.sm70_nvfp4_w2_n_dim = hidden
        layer.sm70_nvfp4_group_size = NVFP4_GROUP_SIZE
        layer.sm70_nvfp4_qwen38_indexed_prefill = bool(
            indexed_prefill_requested and indexed_prefill_available
        )
        layer.sm70_nvfp4_qwen38_fused_swiglu_prefill = fused_swiglu_prefill
        layer.sm70_nvfp4_qwen38_fused_swiglu_decode = fused_swiglu_decode
        layer.sm70_nvfp4_qwen38_fast_prefill = fast_prefill
        layer.sm70_nvfp4_qwen38_raw_scale = raw_scale
        layer.sm70_nvfp4_qwen38_w2_direct_reduce = bool(
            w2_direct_reduce_requested and w2_direct_reduce_available
        )

        layer.sm70_glm53_fused_permute_q8 = glm53_fused_permute_q8
        layer.sm70_glm53_qpn_w13_q8 = glm53_qpn_w13_q8
        layer.sm70_nvfp4_graph_safe_max_tokens = _GRAPH_SAFE_MAX_TOKENS
        layer.sm70_nvfp4_compact_grouped_max_slots = _COMPACT_GROUPED_MAX_SLOTS
        self._prepare_grouped_decode(layer)
        self._prepare_raw_grouped_decode(layer)
        self._allocate_graph_safe_decode_buffers(layer)

        del w13_weight, w2_weight
        for name in (*checkpoint_fields, "w13_weight_scale", "w2_weight_scale"):
            delattr(layer, name)
        # Release unused conversion blocks when allocator slack grows large
        # instead of synchronizing the device on every layer.
        if layer.w13_tm_weight.is_cuda:
            mem_stats = torch.accelerator.memory_stats(layer.w13_tm_weight.device)
            slack = mem_stats.get("reserved_bytes.all.current", 0) - mem_stats.get(
                "allocated_bytes.all.current", 0
            )
            if slack > 512 * 1024 * 1024:
                torch.accelerator.empty_cache()
        logger.info_once(
            "SM70 NVFP4 TurboMind MoE path enabled "
            "(hidden=%d, local_intermediate=%d, local_experts=%d, top_k=%d, "
            "graph_safe_decode=B1-B%d, compact_grouped_decode<=%d routed rows).",
            hidden,
            intermediate,
            num_experts,
            layer.sm70_nvfp4_top_k,
            _GRAPH_SAFE_MAX_TOKENS,
            _COMPACT_GROUPED_MAX_SLOTS,
        )
        if raw_scale:
            logger.info_once(
                "SM70 Qwen3.8 raw E4M3 expert-scale storage enabled; "
                "generic and prefill routes share one FP16 expansion workspace."
            )
        if fused_swiglu_prefill:
            logger.info_once(
                "SM70 %s indexed-A fused-SwiGLU prefill candidate "
                "enabled (interleaved W13, exact FP16 epilogue arithmetic).",
                "Qwen3.8" if qfn_prefill else "Qwen4-35B-A3B",
            )
        if fused_swiglu_decode:
            logger.info_once(
                "SM70 Qwen3.8 fused W13/SwiGLU decode route enabled "
                "(split16, exact FP16 rounding and activation arithmetic)."
            )
        if fast_prefill:
            logger.info_once(
                "SM70 Qwen3.8 NVFP4 fast grouped prefill enabled "
                "(zero-copy W13 N256+N64, cached-B W2)."
            )
        if glm53_fused_permute_q8:
            logger.info_once(
                "SM70 GLM-5.3 exact fused q8 MoE permute enabled "
                "(M8/K8/E288 stable sort and materialized expert rows)."
            )

    @staticmethod
    def _prepare_raw_grouped_decode(layer: RoutedExperts) -> None:
        hidden = layer.sm70_nvfp4_hidden_size
        intermediate = layer.sm70_nvfp4_intermediate_size
        top_k = layer.sm70_nvfp4_top_k
        raw_grouped = bool(
            envs.VLLM_SM70_NVFP4_QWEN38_MOE_RAW_GROUPED_DECODE
            and layer.sm70_nvfp4_qwen38_raw_scale
            and int(layer.moe_config.tp_size) == 4
            and (layer.sm70_nvfp4_num_experts, hidden, intermediate, top_k)
            == (512, 2560, 160, 10)
            and layer.swiglu_limit is None
        )
        layer.sm70_nvfp4_raw_grouped_decode = raw_grouped
        layer._nvfp4_raw_grouped_m48_plan = None
        layer._nvfp4_raw_grouped_narrow_plan = None
        if not raw_grouped:
            return
        if not sm70_ops.has_nvfp4_raw_grouped_decode_dispatch():
            raise RuntimeError(
                "SM70 raw grouped NVFP4 decode requires a matching native build."
            )

        m48_requested = envs.VLLM_SM70_NVFP4_RAW_GROUPED_M48_V154
        narrow_requested = envs.VLLM_SM70_NVFP4_RAW_GROUPED_NARROW_V154
        use_v154 = False
        if (
            (m48_requested or narrow_requested)
            and layer.sm70_nvfp4_qwen38_fused_swiglu_prefill
            # MoE TP can include ranks from DP and prefill context parallelism.
            and layer.moe_config.dp_size == layer.moe_config.pcp_size == 1
        ):
            # v154 loads one global per projection warp. The interleaved
            # bank can be reused only if gate/up global scales match bitwise.
            bits = layer.w13_raw_global_scales.view(torch.int32)
            use_v154 = torch.equal(bits[:, 0], bits[:, 1])

        use_m48 = m48_requested and use_v154
        device = layer.w13_tm_weight.device
        rows = _GROUPED_DECODE_MAX_TOKENS if use_m48 else 40
        routes = rows * top_k
        layer._nvfp4_raw_grouped_output = torch.empty(
            rows, hidden, dtype=torch.float16, device=device
        )
        layer._nvfp4_raw_grouped_intermediate = torch.empty(
            routes, intermediate, dtype=torch.float16, device=device
        )
        layer._nvfp4_raw_grouped_plan = torch.empty(
            sm70_ops.NVFP4_RAW_GROUPED_PLAN_INTS, dtype=torch.int32, device=device
        )
        if narrow_requested and use_v154:
            # The two dispatches use this layer's plan buffer serially.
            narrow_routes = _RAW_GROUPED_NARROW_MAX_TOKENS * top_k
            plan_sizes = (8 * narrow_routes, narrow_routes, narrow_routes, 1)
            row_plan, experts, sizes, total = layer._nvfp4_raw_grouped_plan[
                : sum(plan_sizes)
            ].split(plan_sizes)
            layer._nvfp4_raw_grouped_narrow_plan = (
                row_plan.view(narrow_routes, 8),
                experts,
                sizes,
                total,
            )
        if use_m48:
            layer._nvfp4_raw_grouped_m48_plan = (
                torch.empty((routes, 8), dtype=torch.int32, device=device),
                torch.empty(routes, dtype=torch.int32, device=device),
                torch.empty(routes, dtype=torch.int32, device=device),
                torch.empty(1, dtype=torch.int32, device=device),
            )
            logger.info_once(
                "Prepared SM70 raw grouped M41-M64 v154 decode with equal "
                "gate/up globals."
            )
        logger.info_once(
            "Experimental SM70 raw-E4M3 grouped NVFP4 enabled "
            "(TP4/E512/H2560/I160/K10, M2-M40, split4, graph-safe)."
        )

    @staticmethod
    def _prepare_grouped_decode(layer: RoutedExperts) -> None:
        num_experts = layer.sm70_nvfp4_num_experts
        hidden = layer.sm70_nvfp4_hidden_size
        intermediate = layer.sm70_nvfp4_intermediate_size
        raw_scale = layer.sm70_nvfp4_qwen38_raw_scale
        grouped_supported = bool(
            (num_experts, hidden, intermediate, layer.sm70_nvfp4_top_k)
            == (512, 2560, 160, 10)
            and not raw_scale
            and layer.swiglu_limit is None
        )
        grouped_requested = bool(
            envs.VLLM_SM70_NVFP4_MOE_GROUPED_DECODE and grouped_supported
        )
        grouped_mtp5 = bool(
            envs.VLLM_SM70_NVFP4_MOE_GROUPED_MTP5
            and envs.VLLM_SM70_NVFP4_QWEN38_MOE_QPN_MTP5_DECODE
            and int(layer.moe_config.tp_size) == 4
            and grouped_supported
        )
        if (grouped_requested or grouped_mtp5) and (
            not sm70_ops.has_nvfp4_grouped_decode_dispatch()
            or (grouped_mtp5 and not sm70_ops.has_nvfp4_grouped_batch_reduce_dispatch())
        ):
            raise RuntimeError(
                "SM70 grouped MoE decode requires a matching native build."
            )
        layer.sm70_nvfp4_grouped_decode = grouped_requested
        layer.sm70_nvfp4_grouped_mtp5 = grouped_mtp5
        config = get_current_vllm_config_or_none()
        tp_size = layer.moe_config.tp_size
        layer.sm70_nvfp4_grouped_decode_v154 = bool(
            envs.VLLM_SM70_NVFP4_MOE_GROUPED_DECODE
            and (num_experts, hidden, intermediate * tp_size, layer.sm70_nvfp4_top_k)
            == (512, 2560, 640, 10)
            and tp_size in _SUPPORTED_TP_SIZES
            and not raw_scale
            and layer.swiglu_limit is None
            and (config is None or not config.parallel_config.use_ubatching)
        )
        if grouped_requested or grouped_mtp5 or layer.sm70_nvfp4_grouped_decode_v154:
            device = layer.w13_tm_weight.device
            slots = (
                _GROUPED_DECODE_MAX_TOKENS * layer.sm70_nvfp4_top_k
                if layer.sm70_nvfp4_grouped_decode_v154
                else 160
            )
            layer._nvfp4_grouped_rows = torch.empty(
                slots, 8, dtype=torch.int32, device=device
            )
            layer._nvfp4_grouped_experts = torch.empty(
                slots, dtype=torch.int32, device=device
            )
            layer._nvfp4_grouped_sizes = torch.empty(
                slots, dtype=torch.int32, device=device
            )
            layer._nvfp4_grouped_total = torch.empty(
                1, dtype=torch.int32, device=device
            )

    def _allocate_graph_safe_decode_buffers(self, layer: RoutedExperts) -> None:
        device = layer.w13_tm_weight.device
        top_k = int(layer.sm70_nvfp4_top_k)
        experts = int(layer.sm70_nvfp4_num_experts)
        hidden = int(layer.sm70_nvfp4_hidden_size)
        intermediate = int(layer.sm70_nvfp4_intermediate_size)
        global_experts = int(layer.global_num_experts)
        grouped = bool(getattr(layer, "sm70_nvfp4_grouped_decode_v154", False))
        output_tokens = (
            _GROUPED_DECODE_MAX_TOKENS if grouped else _GRAPH_SAFE_MAX_TOKENS
        )

        from vllm.distributed.device_communicators.custom_all_reduce import (
            sm70_custom_ar_ipc_safe_allocation,
        )

        # Reuse the FP8 allocation policy for the resident sum2 input.
        allocation = (
            sm70_custom_ar_ipc_safe_allocation()
            if (hidden, intermediate, experts, top_k) == (2048, 128, 256, 8)
            else nullcontext()
        )
        with allocation:
            layer._nvfp4_sm70_output = torch.empty(
                output_tokens, hidden, dtype=torch.float16, device=device
            )
        config = get_current_vllm_config_or_none()
        share_scratch = device.type == "cuda" and (
            config is None or not config.parallel_config.use_ubatching
        )
        if share_scratch:
            device_index = device.index
            if device_index is None:
                device_index = torch.accelerator.current_device_index()
            pool = workspace_pool(
                "nvfp4_moe_decode_scratch", _nvfp4_decode_scratch_workspaces
            )
            key = (
                device_index,
                top_k,
                experts,
                hidden,
                intermediate,
                global_experts,
                output_tokens,
            )
            scratch = pool.get(key)
            if scratch is None:
                scratch = self._build_decode_scratch(
                    device,
                    top_k,
                    experts,
                    hidden,
                    intermediate,
                    global_experts,
                    output_tokens,
                )
                pool[key] = scratch
        else:
            scratch = self._build_decode_scratch(
                device,
                top_k,
                experts,
                hidden,
                intermediate,
                global_experts,
                output_tokens,
            )
        for name, buf in scratch.items():
            setattr(layer, f"_nvfp4_sm70_{name}", buf)

    @staticmethod
    def _build_decode_scratch(
        device: torch.device,
        top_k: int,
        experts: int,
        hidden: int,
        intermediate: int,
        global_experts: int,
        output_tokens: int = _GRAPH_SAFE_MAX_TOKENS,
    ) -> dict[str, torch.Tensor]:
        max_slots = _GRAPH_SAFE_MAX_TOKENS * top_k
        grouped_slots = output_tokens * top_k
        workspace_size = torch.ops._moe_C.moe_permute_sort_workspace_size(
            max_slots, global_experts
        )
        return {
            "permuted_input": torch.empty(
                max_slots, hidden, dtype=torch.float16, device=device
            ),
            "input_row_indices": torch.empty(
                max_slots, dtype=torch.int32, device=device
            ),
            "gate_up": torch.empty(
                max_slots, 2 * intermediate, dtype=torch.float16, device=device
            ),
            "intermediate": torch.empty(
                grouped_slots, intermediate, dtype=torch.float16, device=device
            ),
            # I160 uses fused W2 reduction, which does not write routed rows.
            "sorted_output": torch.empty(
                max_slots if intermediate == 160 else grouped_slots,
                hidden,
                dtype=torch.float16,
                device=device,
            ),
            "expert_offsets": torch.empty(
                experts + 1, dtype=torch.int32, device=device
            ),
            "expert_offsets64": torch.empty(
                experts + 1, dtype=torch.int64, device=device
            ),
            "inv_permuted_idx": torch.empty(
                _GRAPH_SAFE_MAX_TOKENS, top_k, dtype=torch.int32, device=device
            ),
            "topk_ids": torch.empty(
                _GRAPH_SAFE_MAX_TOKENS, top_k, dtype=torch.int32, device=device
            ),
            "token_expert_indices": torch.arange(
                max_slots, dtype=torch.int32, device=device
            ).view(_GRAPH_SAFE_MAX_TOKENS, top_k),
            "permuted_idx": torch.empty(max_slots, dtype=torch.int32, device=device),
            "permuted_experts_id": torch.empty(
                max_slots, dtype=torch.int32, device=device
            ),
            "sorted_row_idx": torch.empty(max_slots, dtype=torch.int32, device=device),
            "topk_ids_for_sort": torch.empty(
                max_slots, dtype=torch.int32, device=device
            ),
            "sort_workspace": torch.empty(
                workspace_size, dtype=torch.int8, device=device
            ),
            "dense_expert_ids": torch.arange(experts, dtype=torch.int32, device=device),
            "compact_offsets": torch.arange(
                max_slots + 1, dtype=torch.int32, device=device
            ),
            "active_expert_ids": torch.empty(
                max_slots, dtype=torch.int32, device=device
            ),
        }

    @staticmethod
    def _persistent_buffers(
        layer: RoutedExperts, num_tokens: int
    ) -> dict[str, torch.Tensor]:
        slots = num_tokens * int(layer.sm70_nvfp4_top_k)
        return {
            "output": layer._nvfp4_sm70_output[:num_tokens],
            "permuted_input": layer._nvfp4_sm70_permuted_input[:slots],
            "input_row_indices": layer._nvfp4_sm70_input_row_indices[:slots],
            "gate_up": layer._nvfp4_sm70_gate_up[:slots],
            "intermediate": layer._nvfp4_sm70_intermediate[:slots],
            "sorted_output": layer._nvfp4_sm70_sorted_output[:slots],
            "expert_offsets": layer._nvfp4_sm70_expert_offsets,
            "expert_offsets64": layer._nvfp4_sm70_expert_offsets64,
            "inv_permuted_idx": layer._nvfp4_sm70_inv_permuted_idx[:num_tokens],
            "topk_ids": layer._nvfp4_sm70_topk_ids[:num_tokens],
            "token_expert_indices": (
                layer._nvfp4_sm70_token_expert_indices[:num_tokens]
            ),
            "permuted_idx": layer._nvfp4_sm70_permuted_idx[:slots],
            "sort_workspace": layer._nvfp4_sm70_sort_workspace,
            "permuted_experts_id": layer._nvfp4_sm70_permuted_experts_id[:slots],
            "sorted_row_idx": layer._nvfp4_sm70_sorted_row_idx[:slots],
            "topk_ids_for_sort": layer._nvfp4_sm70_topk_ids_for_sort[:slots],
            "dense_expert_ids": layer._nvfp4_sm70_dense_expert_ids,
            "compact_offsets": layer._nvfp4_sm70_compact_offsets[: slots + 1],
            "active_expert_ids": layer._nvfp4_sm70_active_expert_ids[:slots],
        }

    @staticmethod
    def _eager_buffers(
        layer: RoutedExperts, num_tokens: int, indexed_w13: bool, fused_w13: bool
    ) -> dict[str, torch.Tensor]:
        device = layer.w13_tm_weight.device
        top_k = int(layer.sm70_nvfp4_top_k)
        slots = num_tokens * top_k
        experts = int(layer.sm70_nvfp4_num_experts)
        hidden = int(layer.sm70_nvfp4_hidden_size)
        intermediate = int(layer.sm70_nvfp4_intermediate_size)
        workspace_size = torch.ops._moe_C.moe_permute_sort_workspace_size(
            slots, layer.global_num_experts
        )
        return {
            "output": torch.empty(
                num_tokens, hidden, dtype=torch.float16, device=device
            ),
            "permuted_input": (
                torch.empty(0, hidden, dtype=torch.float16, device=device)
                if indexed_w13
                else torch.empty(slots, hidden, dtype=torch.float16, device=device)
            ),
            "input_row_indices": (
                torch.empty(slots, dtype=torch.int32, device=device)
                if indexed_w13
                else torch.empty(0, dtype=torch.int32, device=device)
            ),
            # The fused-SwiGLU W13 routes write the intermediate directly.
            "gate_up": torch.empty(
                0 if fused_w13 else slots,
                2 * intermediate,
                dtype=torch.float16,
                device=device,
            ),
            "intermediate": torch.empty(
                slots, intermediate, dtype=torch.float16, device=device
            ),
            "sorted_output": torch.empty(
                slots, hidden, dtype=torch.float16, device=device
            ),
            "expert_offsets": torch.empty(
                experts + 1, dtype=torch.int32, device=device
            ),
            "expert_offsets64": torch.empty(
                experts + 1, dtype=torch.int64, device=device
            ),
            "inv_permuted_idx": torch.empty(
                num_tokens, top_k, dtype=torch.int32, device=device
            ),
            "topk_ids": torch.empty(
                num_tokens, top_k, dtype=torch.int32, device=device
            ),
            "token_expert_indices": torch.arange(
                slots, dtype=torch.int32, device=device
            ).view(num_tokens, top_k),
            "permuted_idx": torch.empty(slots, dtype=torch.int32, device=device),
            "sort_workspace": torch.empty(
                workspace_size, dtype=torch.int8, device=device
            ),
            "permuted_experts_id": torch.empty(slots, dtype=torch.int32, device=device),
            "sorted_row_idx": torch.empty(slots, dtype=torch.int32, device=device),
            "topk_ids_for_sort": torch.empty(slots, dtype=torch.int32, device=device),
            "dense_expert_ids": layer._nvfp4_sm70_dense_expert_ids,
            "compact_offsets": torch.arange(
                slots + 1, dtype=torch.int32, device=device
            ),
            "active_expert_ids": torch.empty(slots, dtype=torch.int32, device=device),
        }

    def _get_buffers(
        self,
        layer: RoutedExperts,
        num_tokens: int,
        indexed_w13: bool,
        fused_w13: bool,
    ) -> dict[str, torch.Tensor]:
        if 0 < num_tokens <= _GRAPH_SAFE_MAX_TOKENS:
            return self._persistent_buffers(layer, num_tokens)
        return self._eager_buffers(layer, num_tokens, indexed_w13, fused_w13)

    @staticmethod
    def _apply_swiglu(
        layer: RoutedExperts,
        out: torch.Tensor,
        gate_up: torch.Tensor,
        *,
        interleaved: bool = False,
    ) -> None:
        if interleaved:
            if layer.swiglu_limit is not None:
                raise RuntimeError(
                    "Interleaved SM70 NVFP4 SwiGLU does not support clamping."
                )
            torch.ops._C.silu_and_mul_interleaved(out, gate_up)
            return
        if layer.swiglu_limit is None:
            torch.ops._C.silu_and_mul(out, gate_up)
        else:
            torch.ops._C.silu_and_mul_with_clamp(
                out, gate_up, float(layer.swiglu_limit)
            )

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        del shared_experts, shared_experts_input
        if not x.is_cuda or x.dtype != torch.float16 or x.ndim != 2:
            raise TypeError("SM70 NVFP4 MoE requires CUDA FP16 activations [M, H].")
        if not is_exact_sm70_cuda(x, enabled=True):
            raise RuntimeError("SM70 NVFP4 MoE dispatch is restricted to CUDA SM70.")
        hidden = int(layer.sm70_nvfp4_hidden_size)
        top_k = int(layer.sm70_nvfp4_top_k)
        if x.shape[1] != hidden:
            raise ValueError(
                "SM70 NVFP4 MoE activation hidden size mismatch: expected "
                f"{hidden}, got {x.shape[1]}."
            )
        if tuple(topk_ids.shape) != (x.shape[0], top_k):
            raise ValueError(
                "SM70 NVFP4 MoE top-k ID shape mismatch: expected "
                f"{(x.shape[0], top_k)}, got {tuple(topk_ids.shape)}."
            )
        if tuple(topk_weights.shape) != tuple(topk_ids.shape):
            raise ValueError("SM70 NVFP4 MoE top-k weights and IDs must share shape.")
        if topk_weights.dtype != torch.float32:
            raise TypeError("SM70 NVFP4 MoE requires float32 top-k weights.")

        num_tokens = x.shape[0]
        if num_tokens == 0:
            return x.new_empty((0, hidden))
        plan = None
        if _RAW_GROUPED_WIDE_MIN_TOKENS <= num_tokens <= _GROUPED_DECODE_MAX_TOKENS:
            plan = layer._nvfp4_raw_grouped_m48_plan
        elif 3 <= num_tokens <= _RAW_GROUPED_NARROW_MAX_TOKENS:
            plan = layer._nvfp4_raw_grouped_narrow_plan
        if (
            plan is not None
            and x.is_contiguous()
            and x.storage_offset() % 8 == 0
            and topk_ids.dtype == torch.int32
            and topk_ids.is_contiguous()
            and topk_weights.is_contiguous()
            and is_forward_context_available()
            and get_forward_context().additional_kwargs.get("sm70_nvfp4_decode_only")
        ):
            rows, experts, sizes, total = plan
            output = layer._nvfp4_raw_grouped_output[:num_tokens]
            intermediate = layer._nvfp4_raw_grouped_intermediate[: num_tokens * top_k]
            ops.nvfp4_grouped_w13_raw_sm70_v154_out(
                intermediate,
                x,
                layer.w13_tm_weight,
                layer.w13_raw_scale_codes,
                layer.w13_raw_global_scales,
                topk_ids,
                rows,
                experts,
                sizes,
                total,
                4,
                True,
            )
            # Batch reduction uses shared memory for its routed values.
            ops.nvfp4_grouped_w2_batch_reduce_raw_sm70_v154_out(
                output,
                intermediate[:0],
                intermediate,
                layer.w2_tm_weight,
                layer.w2_raw_scale_codes,
                layer.w2_raw_global_scales,
                topk_weights,
                rows,
                experts,
                sizes,
                total,
            )
            return output
        if (
            _use_qwen38_raw_grouped_decode(layer, x, topk_ids)
            and topk_weights.is_contiguous()
        ):
            output = layer._nvfp4_raw_grouped_output[:num_tokens]
            sm70_ops.nvfp4_raw_grouped_decode_sm70_out(
                output,
                layer._nvfp4_raw_grouped_intermediate[: num_tokens * top_k],
                layer._nvfp4_raw_grouped_plan,
                x,
                layer.w13_tm_weight,
                layer.w13_raw_scale_codes,
                layer.w13_raw_global_scales,
                layer.w2_tm_weight,
                layer.w2_raw_scale_codes,
                layer.w2_raw_global_scales,
                topk_ids,
                topk_weights,
                4,
                bool(getattr(layer, "sm70_nvfp4_qwen38_fused_swiglu_prefill", False)),
            )
            return output
        interleaved_w13 = bool(
            getattr(layer, "sm70_nvfp4_qwen38_fused_swiglu_prefill", False)
        )
        slots = num_tokens * top_k
        grouped_mtp5 = _use_grouped_mtp5(layer, x, topk_ids)
        grouped_legacy = grouped_mtp5 or _use_grouped_decode(layer, x, topk_ids)
        grouped_v154 = not grouped_legacy and _use_grouped_decode_v154(
            layer, x, topk_ids, topk_weights
        )
        if grouped_legacy or grouped_v154:
            output = layer._nvfp4_sm70_output[:num_tokens]
            intermediate = layer._nvfp4_sm70_intermediate[:slots]
            routed = layer._nvfp4_sm70_sorted_output[:slots]
            if grouped_v154:
                w13_op = ops.nvfp4_grouped_w13_sm70_v154_out
                split = 8 if 6 <= num_tokens <= 8 else 4
                w2_op = (
                    ops.nvfp4_grouped_w2_batch_reduce_sm70_v154_out
                    if layer.sm70_nvfp4_intermediate_size == 160
                    else ops.nvfp4_grouped_w2_sm70_v154_out
                )
            else:
                w13_op = sm70_ops.nvfp4_grouped_w13_sm70_out
                split = 4 if grouped_mtp5 or num_tokens == 8 else 8
                w2_op = (
                    sm70_ops.nvfp4_grouped_w2_batch_reduce_sm70_out
                    if grouped_mtp5
                    else sm70_ops.nvfp4_grouped_w2_sm70_out
                )
            w13_op(
                intermediate,
                x,
                layer.w13_tm_weight,
                layer.w13_tm_scales,
                topk_ids.view(-1),
                layer._nvfp4_grouped_rows,
                layer._nvfp4_grouped_experts,
                layer._nvfp4_grouped_sizes,
                layer._nvfp4_grouped_total,
                split,
                interleaved_w13,
            )
            w2_op(
                output,
                routed,
                intermediate,
                layer.w2_tm_weight,
                layer.w2_tm_scales,
                topk_weights,
                layer._nvfp4_grouped_rows,
                layer._nvfp4_grouped_experts,
                layer._nvfp4_grouped_sizes,
                layer._nvfp4_grouped_total,
            )
            logger.info_once(
                "Experimental SM70 grouped native-NVFP4 decode selected "
                "(tokens=%d, local_intermediate=%d, split=%d, v154=%s).",
                num_tokens,
                layer.sm70_nvfp4_intermediate_size,
                split,
                grouped_v154,
            )
            return output
        indexed_w13 = _use_qwen38_indexed_prefill(layer, x, topk_ids)
        fused_indexed_w13 = indexed_w13 and interleaved_w13
        split_fused_indexed_w13 = fused_indexed_w13 and bool(
            getattr(layer, "sm70_nvfp4_qwen38_fast_prefill", False)
        )
        raw_scale = bool(getattr(layer, "sm70_nvfp4_qwen38_raw_scale", False))
        raw_prefill = (
            split_fused_indexed_w13
            and raw_scale
            and layer.expert_map is None
            and not (
                is_forward_context_available()
                and get_forward_context().additional_kwargs.get(
                    "sm70_nvfp4_decode_only"
                )
            )
        )
        # Below 512 rows the kernels switch to code that expects another layout.
        if (
            raw_prefill
            and num_tokens >= 512
            and (native := sm70_ops.onecat_sm70(x.get_device())) is not None
        ):
            logger.info_once("SM70 Qwen3.8 NVFP4 1CatRT expert prefill enabled.")
            return native.nvfp4_prefill(
                x,
                topk_ids,
                topk_weights.contiguous(),
                layer.w13_tm_weight,
                layer.w13_raw_scale_codes,
                layer.w13_raw_global_scales,
                layer.w2_tm_weight,
                layer.w2_raw_scale_codes,
                layer.w2_raw_global_scales,
            )
        use_m64_w13 = raw_prefill and num_tokens >= 1536
        glm53_fused_permute_q8 = _use_glm53_fused_permute_q8(layer, x, topk_ids)
        glm53_qpn_w13_q8 = _use_glm53_qpn_w13_q8(
            layer, x, topk_ids, fused_permute=glm53_fused_permute_q8
        )
        buffers = self._get_buffers(layer, num_tokens, indexed_w13, fused_indexed_w13)
        output = buffers["output"]
        direct_single_token = num_tokens == 1
        direct_qpn_m1 = _use_qwen38_qpn_m1_decode(layer, x, topk_ids)
        direct_qpn_batch = _use_qwen38_qpn_batch_decode(layer, x, topk_ids)
        direct_qpn_mtp5 = _use_qwen38_qpn_mtp5_decode(layer, x, topk_ids)
        if os.getenv("VLLM_SM70_QWEN38_QPN_ROUTE_DEBUG") == "1" and num_tokens <= 16:
            logger.warning_once(
                "SM70 Qwen3.8 QPN route debug: tokens=%d x_shape=%s "
                "x_stride=%s x_dtype=%s x_contiguous=%s ids_shape=%s "
                "ids_stride=%s ids_dtype=%s ids_contiguous=%s tp=%s "
                "experts=%s hidden=%s intermediate=%s top_k=%s "
                "m1=%s batch=%s mtp5=%s compiling=%s capturing=%s.",
                num_tokens,
                tuple(x.shape),
                tuple(x.stride()),
                x.dtype,
                x.is_contiguous(),
                tuple(topk_ids.shape),
                tuple(topk_ids.stride()),
                topk_ids.dtype,
                topk_ids.is_contiguous(),
                layer.moe_config.tp_size,
                layer.sm70_nvfp4_num_experts,
                layer.sm70_nvfp4_hidden_size,
                layer.sm70_nvfp4_intermediate_size,
                layer.sm70_nvfp4_top_k,
                direct_qpn_m1,
                direct_qpn_batch,
                direct_qpn_mtp5,
                torch.compiler.is_compiling(),
                torch.cuda.is_current_stream_capturing(),
            )
        if direct_qpn_m1 or direct_qpn_batch or direct_qpn_mtp5:
            if direct_qpn_m1:
                w13_split_k = _QWEN38_QPN_M1_W13_SPLIT_K
            elif direct_qpn_batch:
                split_table = (
                    _QWEN38_DYNAMIC_QPN_BATCH_W13_SPLIT_K
                    if envs.VLLM_SM70_NVFP4_QWEN38_MOE_QPN_DYNAMIC_DECODE
                    else _QWEN38_QPN_BATCH_W13_SPLIT_K
                )
                w13_split_k = split_table[num_tokens]
            else:
                w13_split_k = _QWEN38_QPN_MTP5_W13_SPLIT_K
            logger.info_once(
                "SM70 Qwen3.8 NVFP4 direct expert path enabled "
                "(TP4, E512/K10, tokens=%d, W13 split%d, W2 split1).",
                num_tokens,
                w13_split_k,
            )
            route_ids = topk_ids.view(-1)
            direct_op = (
                sm70_ops.nvfp4_moe_qpn_mtp5_sm70_out
                if direct_qpn_mtp5
                else sm70_ops.nvfp4_moe_qpn_m1_sm70_out
            )
            fused_batch_w13 = _use_qwen38_qpn_batch_fused_w13(layer, x, topk_ids)
            fused_w13_decode = bool(
                direct_qpn_m1
                and not raw_scale
                and interleaved_w13
                and getattr(layer, "sm70_nvfp4_qwen38_fused_swiglu_decode", False)
            )
            if fused_w13_decode:
                sm70_ops.nvfp4_qwen38_w13_fused_swiglu_out(
                    buffers["intermediate"],
                    x,
                    layer.w13_tm_weight,
                    layer.w13_tm_scales,
                    route_ids,
                )
            elif fused_batch_w13:
                logger.info_once(
                    "SM70 Qwen3.8 NVFP4 direct W13+SwiGLU fusion enabled (tokens=%d).",
                    num_tokens,
                )
                if raw_scale:
                    sm70_ops.nvfp4_moe_qpn_raw_w13_swiglu_batch_sm70_out(
                        buffers["intermediate"],
                        x,
                        layer.w13_tm_weight,
                        layer.w13_raw_scale_codes,
                        layer.w13_raw_global_scales,
                        route_ids,
                        interleaved_w13,
                    )
                else:
                    sm70_ops.nvfp4_moe_qpn_w13_swiglu_batch_sm70_out(
                        buffers["intermediate"],
                        x,
                        layer.w13_tm_weight,
                        layer.w13_tm_scales,
                        route_ids,
                        interleaved_w13,
                    )
            else:
                if raw_scale:
                    sm70_ops.nvfp4_moe_qpn_raw_scale_sm70_out(
                        buffers["gate_up"],
                        x,
                        layer.w13_tm_weight,
                        layer.w13_raw_scale_codes,
                        layer.w13_raw_global_scales,
                        route_ids,
                        True,
                        interleaved_w13,
                        w13_split_k,
                    )
                else:
                    direct_op(
                        buffers["gate_up"],
                        x,
                        layer.w13_tm_weight,
                        layer.w13_tm_scales,
                        route_ids,
                        True,
                        w13_split_k,
                    )
                self._apply_swiglu(
                    layer,
                    buffers["intermediate"],
                    buffers["gate_up"],
                    interleaved=interleaved_w13,
                )
            if (
                direct_qpn_m1
                and not raw_scale
                and getattr(layer, "sm70_nvfp4_qwen38_w2_direct_reduce", False)
            ):
                sm70_ops.nvfp4_qwen38_w2_direct_reduce_out(
                    output,
                    buffers["intermediate"],
                    layer.w2_tm_weight,
                    layer.w2_tm_scales,
                    route_ids,
                    topk_weights,
                )
                return output
            if _use_qwen38_qpn_batch_fused_w2(layer, x, topk_ids):
                logger.info_once(
                    "SM70 Qwen3.8 NVFP4 direct W2+weighted-reduce fusion "
                    "enabled (tokens=%d).",
                    num_tokens,
                )
                if raw_scale:
                    sm70_ops.nvfp4_moe_qpn_raw_w2_reduce_sm70_out(
                        output,
                        buffers["intermediate"],
                        layer.w2_tm_weight,
                        layer.w2_raw_scale_codes,
                        layer.w2_raw_global_scales,
                        route_ids,
                        topk_weights,
                    )
                else:
                    sm70_ops.nvfp4_moe_qpn_w2_reduce_sm70_out(
                        output,
                        buffers["intermediate"],
                        layer.w2_tm_weight,
                        layer.w2_tm_scales,
                        route_ids,
                        topk_weights,
                    )
                return output
            if raw_scale:
                sm70_ops.nvfp4_moe_qpn_raw_scale_sm70_out(
                    buffers["sorted_output"],
                    buffers["intermediate"],
                    layer.w2_tm_weight,
                    layer.w2_raw_scale_codes,
                    layer.w2_raw_global_scales,
                    route_ids,
                    False,
                    False,
                    _QWEN38_QPN_M1_W2_SPLIT_K,
                )
            else:
                direct_op(
                    buffers["sorted_output"],
                    buffers["intermediate"],
                    layer.w2_tm_weight,
                    layer.w2_tm_scales,
                    route_ids,
                    False,
                    _QWEN38_QPN_M1_W2_SPLIT_K,
                )
            if direct_qpn_m1:
                _single_token_weighted_reduce(
                    buffers["sorted_output"], topk_weights, output
                )
            else:
                _mtp_weighted_reduce(buffers["sorted_output"], topk_weights, output)
            return output
        qwen4_batched_tp = (
            hidden == 2048 and layer.sm70_nvfp4_intermediate_size == 128 and top_k == 8
        )
        dense_permute = (
            qwen4_batched_tp
            and _COMPACT_GROUPED_MAX_SLOTS < slots <= 16 * top_k
            and x.is_contiguous()
            and topk_ids.is_contiguous()
            and hasattr(torch.ops._C, "qwen38_moe_permute_dense_sm70_out")
        )
        if direct_single_token:
            _prepare_single_token_slots(
                x,
                topk_ids,
                buffers["permuted_input"],
                buffers["active_expert_ids"],
            )
            stage_offsets = buffers["compact_offsets"]
            stage_expert_ids = buffers["active_expert_ids"]
            stage_experts = top_k
        elif dense_permute:
            torch.ops._C.qwen38_moe_permute_dense_sm70_out(
                x,
                topk_ids,
                buffers["permuted_input"],
                buffers["expert_offsets"],
                buffers["sorted_row_idx"],
                buffers["inv_permuted_idx"],
            )
            logger.info_once("SM70 Qwen4 NVFP4 fused dense MoE permute enabled.")
        elif glm53_fused_permute_q8:
            sm70_ops.sm70_glm53_moe_permute_q8_out(
                x,
                topk_ids,
                buffers["permuted_input"],
                buffers["sorted_row_idx"],
                buffers["inv_permuted_idx"],
                buffers["compact_offsets"],
                buffers["active_expert_ids"],
            )
            stage_offsets = buffers["compact_offsets"]
            stage_expert_ids = buffers["active_expert_ids"]
            stage_experts = slots
        elif not use_m64_w13:
            if not qwen4_batched_tp:
                output.zero_()
                buffers["permuted_idx"].fill_(slots)
            topk_ids_i32 = topk_ids
            if not (
                qwen4_batched_tp
                and topk_ids.dtype == torch.int32
                and topk_ids.is_contiguous()
            ):
                topk_ids_i32 = buffers["topk_ids"]
                topk_ids_i32.copy_(topk_ids, non_blocking=True)
            if indexed_w13:
                torch.ops._moe_C.moe_permute_metadata_with_scratch(
                    x,
                    topk_ids_i32,
                    buffers["token_expert_indices"],
                    layer.expert_map,
                    layer.global_num_experts,
                    layer.local_num_experts,
                    top_k,
                    buffers["expert_offsets64"],
                    buffers["inv_permuted_idx"],
                    buffers["permuted_idx"],
                    buffers["input_row_indices"],
                    buffers["sort_workspace"],
                    buffers["permuted_experts_id"],
                    buffers["sorted_row_idx"],
                    buffers["topk_ids_for_sort"],
                )
            else:
                torch.ops._moe_C.moe_permute_with_scratch(
                    x,
                    topk_ids_i32,
                    buffers["token_expert_indices"],
                    layer.expert_map,
                    layer.global_num_experts,
                    layer.local_num_experts,
                    top_k,
                    buffers["permuted_input"],
                    buffers["expert_offsets64"],
                    buffers["inv_permuted_idx"],
                    buffers["permuted_idx"],
                    buffers["sort_workspace"],
                    buffers["permuted_experts_id"],
                    buffers["sorted_row_idx"],
                    buffers["topk_ids_for_sort"],
                )
            buffers["expert_offsets"].copy_(
                buffers["expert_offsets64"], non_blocking=True
            )

        if (
            not direct_single_token
            and not glm53_fused_permute_q8
            and not use_m64_w13
            and _use_compact_grouped(num_tokens, top_k)
        ):
            prepare_groups = (
                _prepare_compact_expert_groups
                if _use_glm53_grouped_expert_rows(layer, num_tokens)
                else _prepare_compact_slot_groups
            )
            prepare_groups(
                buffers["permuted_experts_id"],
                buffers["compact_offsets"],
                buffers["active_expert_ids"],
            )
            stage_offsets = buffers["compact_offsets"]
            stage_expert_ids = buffers["active_expert_ids"]
            stage_experts = slots
        elif not direct_single_token and not glm53_fused_permute_q8:
            stage_offsets = buffers["expert_offsets"]
            stage_expert_ids = buffers["dense_expert_ids"]
            stage_experts = int(layer.sm70_nvfp4_num_experts)

        # The main runner reads the layer's own tables; a prefill lane gets
        # its own raw-scale workspace and scale pointer tables.
        scales = _raw_scale_tables(layer, raw_scale)
        if raw_scale and not use_m64_w13:
            sm70_ops.nvfp4_expand_raw_scales_sm70_out(
                scales.w13_tm_scales,
                layer.w13_raw_scale_codes,
                layer.w13_raw_global_scales,
                interleaved_w13,
            )

        if use_m64_w13:
            torch.ops._C.nvfp4_prefill_m64_w13_sm70_out(
                buffers["intermediate"],
                buffers["expert_offsets"],
                buffers["inv_permuted_idx"],
                buffers["input_row_indices"],
                x,
                topk_ids,
                layer.w13_tm_weight,
                layer.w13_raw_scale_codes,
                layer.w13_raw_global_scales,
            )
            buffers["expert_offsets64"].copy_(
                buffers["expert_offsets"], non_blocking=True
            )
        elif split_fused_indexed_w13:
            logger.info_once(
                "SM70 Qwen3.8 NVFP4 indexed-A fused-SwiGLU split-W13 "
                "prefill route enabled (N256+N64)."
            )
            for intermediate, ptrs_w, ptrs_s, n in (
                (
                    buffers["intermediate"][:, :128],
                    layer.w13_head_strided_ptrs_w,
                    scales.w13_head_strided_ptrs_s,
                    256,
                ),
                (
                    buffers["intermediate"][:, 128:],
                    layer.w13_tail_strided_ptrs_w,
                    scales.w13_tail_strided_ptrs_s,
                    64,
                ),
            ):
                sm70_ops.nvfp4_moe_indexed_fused_swiglu_sm70_out(
                    intermediate,
                    x,
                    buffers["input_row_indices"],
                    stage_offsets,
                    stage_expert_ids,
                    ptrs_w,
                    ptrs_s,
                    stage_experts,
                    layer.sm70_nvfp4_w13_k_dim,
                    n,
                    layer.sm70_nvfp4_group_size,
                )
        elif fused_indexed_w13:
            logger.info_once(
                "SM70 %s NVFP4 indexed-A fused-SwiGLU W13 prefill candidate enabled.",
                "Qwen4-35B-A3B" if hidden == 2048 else "Qwen3.8",
            )
            sm70_ops.nvfp4_moe_indexed_fused_swiglu_sm70_out(
                buffers["intermediate"],
                x,
                buffers["input_row_indices"],
                stage_offsets,
                stage_expert_ids,
                layer.w13_strided_ptrs_w,
                scales.w13_strided_ptrs_s,
                stage_experts,
                layer.sm70_nvfp4_w13_k_dim,
                layer.sm70_nvfp4_w13_n_dim,
                layer.sm70_nvfp4_group_size,
            )
        elif indexed_w13:
            logger.info_once(
                "SM70 %s NVFP4 indexed-A W13 prefill route enabled "
                "(TP4, E%d/K%d, materialized input rows skipped).",
                "Qwen4-35B-A3B" if hidden == 2048 else "Qwen3.8",
                layer.sm70_nvfp4_num_experts,
                top_k,
            )
            sm70_ops.nvfp4_moe_indexed_dense_stage_sm70_out(
                buffers["gate_up"],
                x,
                buffers["input_row_indices"],
                stage_offsets,
                stage_expert_ids,
                layer.w13_strided_ptrs_w,
                scales.w13_strided_ptrs_s,
                stage_experts,
                layer.sm70_nvfp4_w13_k_dim,
                layer.sm70_nvfp4_w13_n_dim,
                layer.sm70_nvfp4_group_size,
            )
        elif glm53_qpn_w13_q8:
            logger.info_once(
                "SM70 GLM-5.3 TP8 q8 exact W13 QPN path enabled "
                "(CTA-K32 split-3 accumulation tree)."
            )
            sm70_ops.nvfp4_glm53_moe_q8_qpn_sm70_out(
                buffers["gate_up"],
                buffers["permuted_input"],
                layer.w13_tm_weight,
                scales.w13_tm_scales,
                topk_ids.view(-1),
                buffers["sorted_row_idx"],
                True,
            )
        else:
            sm70_ops.nvfp4_moe_dense_stage_sm70_out(
                buffers["gate_up"],
                buffers["permuted_input"],
                stage_offsets,
                stage_expert_ids,
                layer.w13_strided_ptrs_w,
                scales.w13_strided_ptrs_s,
                stage_experts,
                layer.sm70_nvfp4_w13_k_dim,
                layer.sm70_nvfp4_w13_n_dim,
                layer.sm70_nvfp4_group_size,
            )
        if not fused_indexed_w13:
            self._apply_swiglu(
                layer,
                buffers["intermediate"],
                buffers["gate_up"],
                interleaved=interleaved_w13,
            )
        if raw_scale:
            sm70_ops.nvfp4_expand_raw_scales_sm70_out(
                scales.w2_tm_scales,
                layer.w2_raw_scale_codes,
                layer.w2_raw_global_scales,
                False,
            )
        sm70_ops.nvfp4_moe_dense_stage_sm70_out(
            buffers["sorted_output"],
            buffers["intermediate"],
            stage_offsets,
            stage_expert_ids,
            layer.w2_strided_ptrs_w,
            scales.w2_strided_ptrs_s,
            stage_experts,
            layer.sm70_nvfp4_w2_k_dim,
            layer.sm70_nvfp4_w2_n_dim,
            layer.sm70_nvfp4_group_size,
        )
        if direct_single_token:
            _single_token_weighted_reduce(
                buffers["sorted_output"], topk_weights, output
            )
        else:
            torch.ops._moe_C.moe_unpermute(
                buffers["sorted_output"],
                topk_weights,
                buffers["inv_permuted_idx"],
                None
                if glm53_fused_permute_q8 or dense_permute
                else buffers["expert_offsets64"],
                top_k,
                output,
            )
        global _DFLASH_NVFP4_TRACE_ARMED
        if _DFLASH_NVFP4_TRACE_ARMED and num_tokens > 1:
            _DFLASH_NVFP4_TRACE_ARMED = False
            actual = output.clone()
            reference_rows = []
            for token_idx in range(num_tokens):
                reference_rows.append(
                    self.apply(
                        layer,
                        x[token_idx : token_idx + 1],
                        topk_weights[token_idx : token_idx + 1],
                        topk_ids[token_idx : token_idx + 1],
                        None,
                        None,
                    ).clone()
                )
            reference = torch.cat(reference_rows, dim=0)
            delta = (actual - reference).float().reshape(num_tokens, -1)
            logger.warning(
                "DFLASH_TARGET_NVFP4_SEQUENCE_DELTA tokens=%d "
                "max_by_token=%s mean_by_token=%s sqsum_by_token=%s "
                "routes=%s",
                num_tokens,
                delta.abs().amax(dim=1).cpu().tolist(),
                delta.abs().mean(dim=1).cpu().tolist(),
                (delta * delta).sum(dim=1).cpu().tolist(),
                topk_ids.detach().cpu().tolist(),
            )
            output.copy_(actual)
        return output

    def apply_monolithic(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del layer, x, router_logits, input_ids
        raise NotImplementedError("SM70 NVFP4 MoE is not a monolithic route.")

    def get_fused_moe_quant_config(
        self, layer: torch.nn.Module
    ) -> FusedMoEQuantConfig | None:
        del layer
        return None


class ModelOptNvFp4SM70MoEMethod(NvFp4SM70MoEMethod, ModelOptNvFp4FusedMoE):
    """Use the ModelOpt loader with the native SM70 implementation."""

    def __init__(
        self, quant_config: ModelOptNvFp4Config, moe_config: FusedMoEConfig
    ) -> None:
        if quant_config.quant_method not in {"NVFP4", "W4A16_NVFP4"}:
            raise NotImplementedError(
                "SM70 TurboMind ModelOpt NVFP4 MoE requires NVFP4-family "
                f"checkpoint weights, got {quant_config.quant_method}."
            )
        super().__init__(moe_config)
        self.quant_config = quant_config
