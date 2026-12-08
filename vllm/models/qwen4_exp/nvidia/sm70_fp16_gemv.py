# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shape-checked checkpoint-FP16 Qwen4Exp decode routes for SM70.

Admission depends on the individual projection rather than a model/TP profile.
GEMV covers single-token
decode and draft; a separately gated packed GDN input kernel covers M2..16 batch
decode. All prefill and unsupported shapes retain the ordinary unquantized
linear path.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from types import MethodType
from typing import NamedTuple

import torch
from torch import nn

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.compilation.sm70_decode_graph import (
    is_sm70_decode_graph_compiling,
    use_sm70_decode_graph_semantics,
)
from vllm.config import get_current_vllm_config
from vllm.config.kernel import Sm70HeadConfig
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from .sm70_gdn_input_rowmajor import (
    GDN_INPUT_OUTPUT_COLS,
    QFN_GDN_INPUT_SHAPES,
    QWEN4_GDN_INPUT_SHAPES,
    QWEN4_TP2_GDN_INPUT_SHAPES,
    gdn_input_rowmajor,
)

logger = init_logger(__name__)
_DEFAULT_HEAD_CONFIG = Sm70HeadConfig()


class _GemvPlan(NamedTuple):
    block_k: int
    num_warps: int
    load_policy: int


_HC_DOWN_SUFFIX = ".input_mix_weight_down_block_inject"
_GDN_QKVZ_SUFFIX = ".linear_attn.in_proj_qkvz"
_GDN_BA_SUFFIX = ".linear_attn.in_proj_ba"
_GDN_OUT_SUFFIX = ".linear_attn.out_proj"
_QSA_QKV_SUFFIX = ".self_attn.qkv_proj"
_QSA_OUT_SUFFIX = ".self_attn.o_proj"
_QSA_INDEX_SUFFIX = ".self_attn.indexer.index_qk_proj"
_ROUTER_SUFFIX = ".mlp.gate"
_SHARED_UP_SUFFIX = ".mlp.shared_expert.gate_up_proj"
# Shared-expert gate_up shapes (TP4) whose batch kernels cover every
# multi-token verify width: up+SiLU with FP32 partials for 2..64 rows, fused
# down+gate up to 8 rows, cuBLAS down plus the fused gate dot-multiply above.
# Such a geometry takes MTP and DFlash verify batches alike. Flash-Next's
# (320, 2560) batch route was qualified on the MTP M5/M10 widths only, so it
# stays with MTP.
_SHARED_BATCH_ANY_VERIFY_SHAPES = ((256, 2048),)
_OUTPUT_SUFFIXES = (_GDN_OUT_SUFFIX, _QSA_OUT_SUFFIX)
_QWEN4_QSA_INPUT_SHAPES = ((2560, 2048), (640, 2048))
# TP2: 8 query heads (+gate) and one KV head per rank; the index projection
# is the same 640 rows.
_QWEN4_QSA_INPUT_SHAPES_TP2 = ((4608, 2048), (640, 2048))
# Per role: FP16 weight data_ptr -> (QPN8 codes, K=128 row-group scales).
# Filled only by prepare_qwen4_sm70_qpn8_inputs(); the FP16 weights and their
# packed copies stay. The QSA entry holds the merged qkv + index projection.
_QWEN4_QPN8: dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {
    "gdn": {},
    "qsa": {},
    "out": {},
}
_QWEN4_QPN8_MAX_ROWS = 40

# Plans are cold-cache CUDA Graph winners on real checkpoint weights. Keep the
# role in the key: GDN and QSA can share a physical shape while remaining
# independently auditable.
_ROLE_PLANS: tuple[tuple[str, tuple[int, int], _GemvPlan], ...] = (
    (_HC_DOWN_SUFFIX, (336, 10240), _GemvPlan(512, 4, 1)),
    (_GDN_QKVZ_SUFFIX, (4096, 2560), _GemvPlan(512, 2, 0)),
    (_GDN_BA_SUFFIX, (24, 2560), _GemvPlan(512, 4, 0)),
    (_GDN_OUT_SUFFIX, (2560, 1536), _GemvPlan(512, 4, 1)),
    (_QSA_QKV_SUFFIX, (3584, 2560), _GemvPlan(512, 2, 0)),
    (_QSA_OUT_SUFFIX, (2560, 1536), _GemvPlan(512, 4, 0)),
    (_QSA_INDEX_SUFFIX, (640, 2560), _GemvPlan(512, 2, 0)),
    (_ROUTER_SUFFIX, (512, 2560), _GemvPlan(1024, 8, 0)),
)

# Retain the legacy two-argument custom-op behavior for external callers.
# Model layers pass their role explicitly: same-shape GDN/QSA plans differ.
_SHAPE_PLANS = {shape: plan for _, shape, plan in _ROLE_PLANS}


@triton.jit
def _qwen38_gdn_projection_split_kernel(
    qkvz,
    ba,
    qkv,
    z,
    b,
    a,
    QKV: tl.constexpr,
    Z: tl.constexpr,
    B: tl.constexpr,
    A: tl.constexpr,
    BLOCK: tl.constexpr,
    COPY_QKV: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(qkvz + row * (QKV + Z) + col, col < QKV + Z, other=0)
    if COPY_QKV:
        tl.store(qkv + row * QKV + col, value, col < QKV)
    tl.store(z + row * Z + col - QKV, value, (col >= QKV) & (col < QKV + Z))
    if tl.program_id(1) == 0:
        tl.static_assert(B + A <= BLOCK)
        gate_col = tl.arange(0, BLOCK)
        gate = tl.load(ba + row * (B + A) + gate_col, gate_col < B + A, other=0)
        tl.store(b + row * B + gate_col, gate, gate_col < B)
        tl.store(a + row * A + gate_col - B, gate, (gate_col >= B) & (gate_col < B + A))


def _split_gdn_projection_outputs(qkvz, ba):
    m = qkvz.shape[0]
    out = tuple(qkvz.new_empty((m, n)) for n in (2560, 1536, 12, 12))
    _qwen38_gdn_projection_split_kernel[(m, triton.cdiv(4096, 256))](
        qkvz,
        ba,
        *out,
        QKV=2560,
        Z=1536,
        B=12,
        A=12,
        BLOCK=256,
        COPY_QKV=True,
        num_warps=4,
        num_stages=1,
    )
    return out


def _split_gdn_projection_tails(qkvz, ba, z_out):
    """Copy z/b/a together while preserving the input QKV view and stride."""
    m = qkvz.shape[0]
    qkv = qkvz[:, :2560]
    b, a = (qkvz.new_empty((m, 12)) for _ in range(2))
    _qwen38_gdn_projection_split_kernel[(m, triton.cdiv(4096, 256))](
        qkvz,
        ba,
        qkv,
        z_out,
        b,
        a,
        QKV=2560,
        Z=1536,
        B=12,
        A=12,
        BLOCK=256,
        COPY_QKV=False,
        num_warps=4,
        num_stages=1,
    )
    return qkv, b, a


def _can_fuse_gdn_projection_split(qkvz: torch.Tensor, ba: torch.Tensor) -> bool:
    # This copy-only operation does not change either GEMM. Keep the existing
    # M1 path and all unsupported layouts; no maximum batch/sequence binding.
    return bool(
        envs.VLLM_SM70_GDN_BATCH_SPLIT_COPY
        and _is_packed_row_major(qkvz)
        and _is_packed_row_major(ba)
        and qkvz.shape[0] > 1
        and qkvz.shape[1] == 4096
        and ba.shape == (qkvz.shape[0], 24)
        and qkvz.dtype == ba.dtype == torch.float16
        and qkvz.is_cuda
        and ba.is_cuda
        and qkvz.device == ba.device
        and current_platform.is_device_capability(70)
    )


@triton.jit
def _qwen38_fp16_row_gemv_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    LOAD_POLICY: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for block_start in tl.static_range(0, K, BLOCK_K):
        indices = block_start + offsets
        mask = indices < K
        if LOAD_POLICY == 1:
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
        else:
            x = tl.load(x_ptr + indices, mask=mask, other=0.0)
            weight = tl.load(
                weight_ptr + row * K + indices,
                mask=mask,
                other=0.0,
            )
        acc += x.to(tl.float32) * weight.to(tl.float32)
    tl.store(out_ptr + row, tl.sum(acc, axis=0))


@triton.jit
def _qwen38_fp16_gdn_input_kernel(
    x_ptr,
    qkvz_weight_ptr,
    ba_weight_ptr,
    qkv_out_ptr,
    z_out_ptr,
    b_out_ptr,
    a_out_ptr,
    K: tl.constexpr,
    QKVZ: tl.constexpr,
    QKV: tl.constexpr,
    B: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    is_qkvz = row < QKVZ
    ba_row = row - QKVZ
    offsets = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for block_start in tl.static_range(0, K, BLOCK_K):
        indices = block_start + offsets
        mask = indices < K
        x = tl.load(x_ptr + indices, mask=mask, other=0.0)
        qkvz_weight = tl.load(
            qkvz_weight_ptr + row * K + indices,
            mask=is_qkvz & mask,
            other=0.0,
        )
        ba_weight = tl.load(
            ba_weight_ptr + ba_row * K + indices,
            mask=(~is_qkvz) & mask,
            other=0.0,
        )
        weight = tl.where(is_qkvz, qkvz_weight, ba_weight)
        acc += x.to(tl.float32) * weight.to(tl.float32)

    value = tl.sum(acc, axis=0)
    is_qkv = is_qkvz & (row < QKV)
    is_z = is_qkvz & (row >= QKV)
    is_b = (~is_qkvz) & (ba_row < B)
    is_a = (~is_qkvz) & (ba_row >= B)
    tl.store(qkv_out_ptr + row, value, mask=is_qkv)
    tl.store(z_out_ptr + row - QKV, value, mask=is_z)
    tl.store(b_out_ptr + ba_row, value, mask=is_b)
    tl.store(a_out_ptr + ba_row - B, value, mask=is_a)


def _is_packed_row_major(tensor: torch.Tensor) -> bool:
    return tensor.ndim == 2 and tensor.stride() == (tensor.shape[1], 1)


def _runtime_ok(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return bool(
        not envs.VLLM_BATCH_INVARIANT
        and x.shape[0] == 1
        and _is_packed_row_major(x)
        and _is_packed_row_major(weight)
        and x.dtype == torch.float16
        and weight.dtype == torch.float16
        and x.is_cuda
        and weight.is_cuda
        and x.device == weight.device
        and x.shape[1] == weight.shape[1]
        and current_platform.is_device_capability(70)
    )


_ROUTER_BATCH_SHAPE = (512, 2560)


def _router_batch_shape_ok(prefix: str, shape: tuple[int, int]) -> bool:
    """The packed M5/M10 router kernel is built for the Flash-Next router
    [512 experts, 2560]. Other widths (smaller test models) keep the plain
    FP16 GEMV route."""
    if shape == _ROUTER_BATCH_SHAPE:
        return True
    logger.info_once(
        "SM70 MTP router batch pack skipped for %s: shape %s is not %s.",
        prefix,
        shape,
        _ROUTER_BATCH_SHAPE,
        scope="process",
    )
    return False


def _pack_router_batch_weight(weight: torch.Tensor) -> torch.Tensor:
    """Keep four K640 partitions contiguous for each N8 output tile."""
    if weight.dtype != torch.float16 or weight.shape != (512, 2560):
        raise ValueError("Batch router packing requires FP16 [512, 2560]")
    return (
        weight.detach()
        .reshape(64, 8, 4, 40, 2, 8)
        .permute(0, 3, 4, 2, 1, 5)
        .contiguous()
    )


def _shared_batch_input_ok(x: torch.Tensor) -> bool:
    return bool(
        envs.VLLM_SM70_MTP_SHARED_BATCH
        and not envs.VLLM_BATCH_INVARIANT
        and x.ndim == 2
        and 2 <= x.shape[0] <= 64
        # Flash-Next hidden 2560; Qwen4-35B-A3B hidden 2048 (FP32 path only).
        and x.shape[1] in (2560, 2048)
        and x.is_cuda
        and x.dtype == torch.float16
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and not torch.backends.cuda.matmul.allow_fp16_accumulation
    )


def _shared_batch_runtime_ok(x: torch.Tensor) -> bool:
    return bool(
        _shared_batch_input_ok(x)
        # The reduced-precision M5/M10 kernels are built for K2560 only.
        and x.shape[1] == 2560
        and x.shape[0] in (5, 10)
        and torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    )


def _pack_shared_up_weight(weight: torch.Tensor) -> torch.Tensor:
    # [N, K] -> [N/32, K/16, 2, 32, 8]: (320, 2560) and (256, 2048).
    n, k = weight.shape
    return weight.detach().reshape(n // 32, 32, k // 16, 2, 8).permute(0, 2, 3, 1, 4)


def _refresh_shared_up_pack(layer: nn.Module) -> None:
    # Kernel-format weight updates write only the parameter; keep the pack
    # address that captured graphs read.
    layer._sm70_mtp_shared_packed.copy_(_pack_shared_up_weight(layer.weight))


def _qwen38_sm70_shared_up(
    x: torch.Tensor, weight: torch.Tensor, packed: torch.Tensor | None
) -> torch.Tensor:
    width = weight.shape[0] // 2
    if packed is not None and _shared_batch_runtime_ok(x):
        out = x.new_empty((x.shape[0], 160))
        partial = x.new_empty((8, x.shape[0], 320))
        torch.ops._C.qwen38_shared_up_batch_sm70_out(out, partial, x, packed)
        logger.info_once("SM70 MTP4 exact shared-expert batch projection enabled.")
        return out
    if (
        packed is not None
        and _shared_batch_input_ok(x)
        and not torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    ):
        # 1Cat v1.5.4: MTP verify rows keep FP32 split partials when cuBLAS
        # reduced-precision reduction is off.
        out = x.new_empty((x.shape[0], width))
        partial = x.new_empty((0,), dtype=torch.float32)
        torch.ops._C.qwen38_shared_up_batch_fp32_sm70_out(out, partial, x, packed)
        logger.info_once("SM70 MTP shared-expert batch projection enabled (FP32).")
        return out
    gate_up = torch.nn.functional.linear(x, weight)
    out = gate_up.new_empty((*gate_up.shape[:-1], width))
    torch.ops._C.silu_and_mul(out, gate_up)
    return out


def _qwen38_sm70_shared_up_fake(
    x: torch.Tensor, weight: torch.Tensor, packed: torch.Tensor | None
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0] // 2))


direct_register_custom_op(
    op_name="qwen38_sm70_shared_up",
    op_func=_qwen38_sm70_shared_up,
    fake_impl=_qwen38_sm70_shared_up_fake,
)


def _qwen4_sm70_router_shared_up(
    x: torch.Tensor, router_weight: torch.Tensor, shared_packed: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    router_out, shared_out = _qwen4_sm70_router_shared_up_fake(
        x, router_weight, shared_packed
    )
    ops.qwen38_router_shared_up_batch_fp32_sm70_out(
        router_out, shared_out, x, router_weight, shared_packed
    )
    logger.info_once("SM70 Qwen4 fused router and shared-expert up enabled.")
    return router_out, shared_out


def _qwen4_sm70_router_shared_up_fake(
    x: torch.Tensor, router_weight: torch.Tensor, shared_packed: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return x.new_empty((x.shape[0], 256)), x.new_empty((x.shape[0], 128))


def _qwen38_sm70_shared_gate_mul(
    logits: torch.Tensor, source: torch.Tensor
) -> torch.Tensor:
    if _shared_batch_runtime_ok(source):
        out = torch.empty_like(source)
        torch.ops._C.qwen38_shared_gate_mul_sm70_out(out, logits, source)
        return out
    return torch.sigmoid(logits) * source


def _qwen38_sm70_shared_gate_mul_fake(
    logits: torch.Tensor, source: torch.Tensor
) -> torch.Tensor:
    return torch.empty_like(source)


direct_register_custom_op(
    op_name="qwen38_sm70_shared_gate_mul",
    op_func=_qwen38_sm70_shared_gate_mul,
    fake_impl=_qwen38_sm70_shared_gate_mul_fake,
)


def _qwen38_sm70_shared_down_gated(
    x: torch.Tensor,
    act_out: torch.Tensor,
    down_weight: torch.Tensor,
    gate_weight: torch.Tensor,
) -> torch.Tensor:
    # 1Cat v1.5.4 MTP routing: one fused down+gate kernel up to M8; wider
    # verify batches keep the down GEMM and fuse the gate dot and multiply.
    if x.shape[0] <= 8:
        out = x.new_empty((x.shape[0], down_weight.shape[0]))
        torch.ops._C.qwen38_shared_down_gated_sm70_out(
            out, x, act_out, down_weight, gate_weight
        )
        logger.info_once("SM70 MTP fused shared-expert down+gate enabled.")
        return out
    out = torch.nn.functional.linear(act_out, down_weight)
    torch.ops._C.qwen38_shared_gate_dot_mul_sm70_out(out, x, gate_weight)
    return out


def _forward_shared_batch_silu(layer, x):
    if not use_sm70_decode_graph_semantics():
        return None
    return torch.ops.vllm.qwen38_sm70_shared_up(
        x, layer.weight, getattr(layer, "_sm70_mtp_shared_packed", None)
    )


def _router_batch_runtime_ok(x, packed) -> bool:
    return bool(
        envs.VLLM_SM70_MTP_ROUTER_BATCH
        and not envs.VLLM_BATCH_INVARIANT
        and x.ndim == 2
        and x.shape[0] in (5, 10)
        and x.shape[1] == 2560
        and x.is_cuda
        and x.dtype == torch.float16
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and packed is not None
        and packed.shape == (64, 40, 2, 4, 8, 8)
        and packed.device == x.device
        and packed.dtype == x.dtype
        and packed.is_contiguous()
        and packed.data_ptr() % 16 == 0
        and torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
        and not torch.backends.cuda.matmul.allow_fp16_accumulation
    )


def _qwen38_sm70_fp16_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    role: str = "",
    packed_router: torch.Tensor | None = None,
    dense_batch: bool = False,
    output_excluded_rows: Sequence[int] | None = None,
) -> torch.Tensor:
    qpn8 = _QWEN4_QPN8["out"].get(weight.data_ptr())
    if (
        qpn8 is not None
        and 1 <= x.shape[0] <= _QWEN4_QPN8_MAX_ROWS
        and x.is_contiguous()
        and is_sm70_decode_graph_compiling()
    ):
        out = x.new_empty((x.shape[0], weight.shape[0]))
        # The GEMM entry covers row-group INT8 for 1..40 rows by itself; the
        # dispatch entry would need an FP16 workspace when its native
        # policy is turned off.
        torch.ops._C.fp8_qpn8_gemm_sm70_out(
            out, x, qpn8[0], qpn8[1], 16, 2, True, False
        )
        logger.info_once("SM70 Qwen4 K=128 signed-INT8 QPN8 out_proj enabled.")
        return out
    if dense_batch and _can_use_dense_batch(x, weight, role, output_excluded_rows):
        out = x.new_empty((x.shape[0], weight.shape[0]))
        if _qwen4_dense_output_enabled(role, tuple(weight.shape)) or (
            role.endswith(_GDN_OUT_SUFFIX)
            and tuple(weight.shape) == (2048, 1024)
            and x.shape[0] > 16
        ):
            ops.qwen4_dense_batch_out_sm70_out(out, x, weight)
            logger.info_once("SM70 Qwen4 shared-memory output projection enabled.")
        else:
            torch.ops._C.qwen38_dense_batch_sm70_out(out, x, weight)
            logger.info_once(
                "SM70 Qwen3.8 exact small-batch dense projections enabled."
            )
        return out
    if role.endswith(_ROUTER_SUFFIX) and _router_batch_runtime_ok(x, packed_router):
        out = x.new_empty((x.shape[0], 512))
        torch.ops._C.qwen38_router_batch_sm70_out(out, x, packed_router)
        logger.info_once("SM70 MTP4 batch router with ordered FP32 splits enabled.")
        return out
    shape = (weight.shape[0], weight.shape[1])
    plan = _plan_for(role, shape) if role else _SHAPE_PLANS.get(shape)
    if plan is None or not _runtime_ok(x, weight):
        return torch.nn.functional.linear(x, weight)

    out = torch.empty((1, weight.shape[0]), dtype=x.dtype, device=x.device)
    _qwen38_fp16_row_gemv_kernel[(weight.shape[0],)](
        x,
        weight,
        out,
        K=weight.shape[1],
        BLOCK_K=plan.block_k,
        LOAD_POLICY=plan.load_policy,
        num_warps=plan.num_warps,
    )
    logger.info_once("SM70 Qwen3.8 checkpoint-FP16 M=1 GEMV route enabled.")
    return out


def _qwen38_sm70_fp16_gemv_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    role: str = "",
    packed_router: torch.Tensor | None = None,
    dense_batch: bool = False,
    output_excluded_rows: Sequence[int] | None = None,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


direct_register_custom_op(
    op_name="qwen38_sm70_fp16_gemv",
    op_func=_qwen38_sm70_fp16_gemv,
    fake_impl=_qwen38_sm70_fp16_gemv_fake,
)


def _qwen4_sm70_hc_linear(
    x: torch.Tensor, packed: torch.Tensor, rows: int, role: str, decode: bool
) -> torch.Tensor:
    from .sm70_fp16_hc import restore_qwen4_hc_weight

    # Keep the shared weight view inside this op, through its last consumer.
    weight = restore_qwen4_hc_weight(packed, rows)
    if decode:
        return _qwen38_sm70_fp16_gemv(x, weight, role)
    return torch.nn.functional.linear(x, weight)


def _qwen4_sm70_hc_linear_fake(
    x: torch.Tensor, packed: torch.Tensor, rows: int, role: str, decode: bool
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], rows))


direct_register_custom_op(
    op_name="qwen4_sm70_hc_linear",
    op_func=_qwen4_sm70_hc_linear,
    fake_impl=_qwen4_sm70_hc_linear_fake,
)


def _pack_qsa_input_weight(weight: torch.Tensor) -> torch.Tensor:
    return (
        weight.detach()
        .reshape(-1, 32, weight.shape[1] // 16, 2, 8)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
    )


def _refresh_qwen4_qsa_input_pack(layer: nn.Module) -> None:
    layer._sm70_qsa_input_packed.copy_(_pack_qsa_input_weight(layer.weight))


def _qwen38_sm70_fp16_qsa_input(
    x: torch.Tensor,
    qkv_weight: torch.Tensor,
    index_weight: torch.Tensor,
    packed_qkv: torch.Tensor,
    packed_index: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    qpn8 = _QWEN4_QPN8["qsa"].get(qkv_weight.data_ptr())
    if (
        qpn8 is not None
        and x.ndim == 2
        and 1 <= x.shape[0] <= _QWEN4_QPN8_MAX_ROWS
        and x.is_contiguous()
        and is_sm70_decode_graph_compiling()
    ):
        # One launch writes qkv and the index projection (ba_n = 0).
        qkv = x.new_empty((x.shape[0], qkv_weight.shape[0]))
        index = x.new_empty((x.shape[0], index_weight.shape[0]))
        no_ba = x.new_empty((x.shape[0], 0))
        empty = x.new_empty((0,))
        torch.ops._C.fp8_qpn8_dispatch_ba_split_sm70_out(
            qkv,
            index,
            no_ba,
            no_ba,
            empty,
            empty,
            0,
            x,
            qpn8[0],
            qpn8[1],
            x.new_empty((0, x.shape[1])),
        )
        logger.info_once("SM70 Qwen4 QSA K=128 signed-INT8 QPN8 input enabled.")
        return qkv, index
    if (
        x.ndim == 2
        and 2 <= x.shape[0] <= 64
        and x.shape[1] in (2048, 2560)
        and x.is_cuda
        and x.dtype == torch.float16
        and _is_packed_row_major(x)
        and x.data_ptr() % 16 == 0
    ):
        qkv = x.new_empty((x.shape[0], qkv_weight.shape[0]))
        index = x.new_empty((x.shape[0], index_weight.shape[0]))
        if x.shape[1] == 2560:
            torch.ops._C.qwen38_qsa_input_mtp_batch_sm70_out(
                qkv, index, x, packed_qkv, packed_index
            )
            logger.info_once("SM70 packed target QSA input projections enabled.")
        else:
            ops.qwen4_qsa_input_packed_sm70_out(qkv, index, x, packed_qkv, packed_index)
            logger.info_once("SM70 Qwen4 four-warp packed QSA input enabled.")
        return qkv, index
    return (
        _qwen38_sm70_fp16_gemv(x, qkv_weight, _QSA_QKV_SUFFIX),
        _qwen38_sm70_fp16_gemv(x, index_weight, _QSA_INDEX_SUFFIX),
    )


def _qwen38_sm70_fp16_qsa_input_fake(
    x: torch.Tensor,
    qkv_weight: torch.Tensor,
    index_weight: torch.Tensor,
    packed_qkv: torch.Tensor,
    packed_index: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        x.new_empty((*x.shape[:-1], qkv_weight.shape[0])),
        x.new_empty((*x.shape[:-1], index_weight.shape[0])),
    )


direct_register_custom_op(
    op_name="qwen38_sm70_fp16_qsa_input",
    op_func=_qwen38_sm70_fp16_qsa_input,
    fake_impl=_qwen38_sm70_fp16_qsa_input_fake,
)


def _qwen4_dense_output_enabled(role: str, shape: tuple[int, ...]) -> bool:
    return shape == (2048, 1024) and role.endswith(_QSA_OUT_SUFFIX)


def _dense_batch_rows(role: str, shape: tuple[int, ...]) -> tuple[int, ...]:
    # Flash-Next router: M5/M10 keep the packed router kernel.
    if role.endswith(_ROUTER_SUFFIX) and shape == (512, 2560):
        return tuple(m for m in range(2, 65) if m not in (5, 10))
    # Qwen4-35B-A3B router: no packed M5/M10 router, so the dense kernel
    # covers its whole M2..64 range.
    if role.endswith(_ROUTER_SUFFIX) and shape == (256, 2048):
        return tuple(range(2, 65))
    if role.endswith(_OUTPUT_SUFFIXES) and shape == (2560, 1536):
        return tuple(range(2, 65))
    # Qwen4-35B-A3B GDN output projection: every verify width M2..64.
    if role.endswith(_GDN_OUT_SUFFIX) and shape == (2048, 1024):
        return tuple(range(2, 65))
    return ()


def _can_use_dense_batch(
    x: torch.Tensor,
    weight: torch.Tensor,
    role: str,
    output_excluded_rows: Sequence[int] | None = None,
) -> bool:
    shape = tuple(weight.shape)
    if output_excluded_rows is None:
        output_excluded_rows = _DEFAULT_HEAD_CONFIG.qfn_output_dense_excluded_rows
    rows = (
        range(2, 65)
        if _qwen4_dense_output_enabled(role, shape)
        else _dense_batch_rows(role, shape)
    )
    return bool(
        envs.VLLM_SM70_QWEN38_BATCH_FASTPATH
        and not envs.VLLM_BATCH_INVARIANT
        and not torch.backends.cuda.matmul.allow_fp16_accumulation
        # With reduced-precision reductions allowed, cuBLAS uses FP16 partials
        # for the small output projections. The M12 comparison also uses FP32
        # reductions, so keep cuBLAS for the reduced-precision setting.
        and not (
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
            and shape == (2560, 1536)
            and x.shape[0] in output_excluded_rows
        )
        and _is_packed_row_major(x)
        and _is_packed_row_major(weight)
        and x.shape[0] in rows
        and x.shape[1] == weight.shape[1]
        and x.is_cuda
        and weight.is_cuda
        and x.dtype == weight.dtype == torch.float16
        and x.device == weight.device
        and x.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
        and current_platform.is_device_capability(70)
    )


def _pack_gdn_input_weight(weight: torch.Tensor) -> torch.Tensor:
    """Copy FP16 bits into N32/K16 tiles; keep originals for M1/prefill."""
    if weight.dtype != torch.float16 or weight.shape not in (
        QFN_GDN_INPUT_SHAPES + QWEN4_GDN_INPUT_SHAPES + QWEN4_TP2_GDN_INPUT_SHAPES
    ):
        raise ValueError("Unsupported packed GDN input weight")
    weight = weight.detach()
    if weight.shape[0] < 32:
        weight = torch.cat(
            (weight, weight.new_zeros((32 - weight.shape[0], weight.shape[1])))
        )
    return _pack_qsa_input_weight(weight)


def _refresh_qwen4_gdn_input_pack(layer: nn.Module) -> None:
    layer._sm70_qwen38_gdn_packed.copy_(_pack_gdn_input_weight(layer.weight))


def _can_use_packed_gdn_input(x, packed_qkvz, packed_ba, max_rows=16) -> bool:
    return bool(
        (envs.VLLM_SM70_QWEN38_GDN_INPUT_BATCH or envs.VLLM_SM70_QWEN38_BATCH_FASTPATH)
        and not envs.VLLM_BATCH_INVARIANT
        # The packed MMA preserves the original FP32 accumulation contract.
        # Let cuBLAS honor an explicit request for FP16 accumulation.
        and not torch.backends.cuda.matmul.allow_fp16_accumulation
        and x.ndim == 2
        and 2 <= x.shape[0] <= max_rows
        and x.shape[1] in (2048, 2560)
        and x.is_cuda
        and x.dtype == torch.float16
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and packed_qkvz is not None
        and packed_ba is not None
        # Qwen4 TP4 and TP2 pack 96 and 192 column blocks; QFN packs 128.
        and packed_qkvz.shape
        in (
            ((96, 128, 2, 32, 8), (192, 128, 2, 32, 8))
            if x.shape[1] == 2048
            else ((128, 160, 2, 32, 8),)
        )
        and packed_ba.shape == (1, x.shape[1] // 16, 2, 32, 8)
        and all(
            w.device == x.device
            and w.dtype == x.dtype
            and w.is_contiguous()
            and w.data_ptr() % 16 == 0
            for w in (packed_qkvz, packed_ba)
        )
        and current_platform.is_device_capability(70)
    )


def _qwen38_sm70_fp16_gdn_input(
    x: torch.Tensor,
    qkvz_weight: torch.Tensor,
    ba_weight: torch.Tensor,
    packed_qkvz: torch.Tensor | None = None,
    packed_ba: torch.Tensor | None = None,
    use_v154_m3_m4: bool = False,
    use_skinny_k4: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    shapes = (qkvz_weight.shape, ba_weight.shape)
    qpn8 = _QWEN4_QPN8["gdn"].get(qkvz_weight.data_ptr())
    if (
        qpn8 is not None
        and x.ndim == 2
        and 1 <= x.shape[0] <= _QWEN4_QPN8_MAX_ROWS
        and x.is_contiguous()
        and is_sm70_decode_graph_compiling()
    ):
        # qkvz from INT8 QPN8; b/a stay exact FP16 in appended CTAs.
        qkv, z, b, a = (
            x.new_empty((x.shape[0], n)) for n in GDN_INPUT_OUTPUT_COLS[shapes]
        )
        empty = x.new_empty((0,))
        torch.ops._C.fp8_qpn8_dispatch_ba_split_sm70_out(
            qkv, z, b, a, empty, empty, 0, x, qpn8[0], qpn8[1], ba_weight
        )
        logger.info_once(
            "SM70 Qwen4 GDN K=128 signed-INT8 QPN8 + FP16 b/a input enabled."
        )
        return qkv, z, b, a
    if (
        shapes in (QWEN4_GDN_INPUT_SHAPES, QWEN4_TP2_GDN_INPUT_SHAPES)
        and not envs.VLLM_SM70_QWEN38_GDN_NO_PACK
        and packed_qkvz is not None
        and packed_ba is not None
        and _can_use_packed_gdn_input(x, packed_qkvz, packed_ba, 64)
    ):
        qkv, z, b, a = (
            x.new_empty((x.shape[0], n)) for n in GDN_INPUT_OUTPUT_COLS[shapes]
        )
        ops.qwen4_gdn_input_splitk4_sm70_out(qkv, z, b, a, x, packed_qkvz, packed_ba)
        logger.info_once("SM70 Qwen4 split-K4 GDN input projection enabled.")
        return qkv, z, b, a
    use_v154 = (
        use_v154_m3_m4
        and is_sm70_decode_graph_compiling()
        and (
            x.shape[0] in (3, 4)
            or get_forward_context().additional_kwargs.get("sm70_gdn_verify", False)
        )
    )
    # With NO_PACK=1 the packed weights are only for the FULL trial.
    if (
        shapes == QFN_GDN_INPUT_SHAPES
        and (use_v154 or not envs.VLLM_SM70_QWEN38_GDN_NO_PACK)
        and (
            _can_use_packed_gdn_input(x, packed_qkvz, packed_ba, 64 if use_v154 else 16)
        )
    ):
        op = (
            torch.ops._C.qwen38_gdn_input_mtp_batch_sm70_out
            if use_v154
            else torch.ops._C.qwen38_gdn_input_batch_sm70_out
        )
        qkv, z, b, a = (x.new_empty((x.shape[0], n)) for n in (2560, 1536, 12, 12))
        op(qkv, z, b, a, x, packed_qkvz, packed_ba)
        if use_v154:
            logger.info_once("SM70 v154 packed target GDN input enabled.")
        else:
            logger.info_once("SM70 Qwen3.8 checkpoint-FP16 batched GDN input enabled.")
        return qkv, z, b, a
    cols = GDN_INPUT_OUTPUT_COLS.get(shapes)
    if cols is None or not (_runtime_ok(x, qkvz_weight) and _runtime_ok(x, ba_weight)):
        if envs.VLLM_SM70_QWEN38_GDN_NO_PACK or (
            cols is not None and shapes != QFN_GDN_INPUT_SHAPES
        ):
            fused = gdn_input_rowmajor(x, qkvz_weight, ba_weight, use_k4=use_skinny_k4)
            if fused is not None:
                return fused
        qkvz = torch.nn.functional.linear(x, qkvz_weight)
        ba = torch.nn.functional.linear(x, ba_weight)
        if _can_fuse_gdn_projection_split(qkvz, ba):
            logger.info_once("SM70 GDN batched projection split-copy fusion enabled.")
            return _split_gdn_projection_outputs(qkvz, ba)
        qkv_cols, _, b_cols, _ = cols or GDN_INPUT_OUTPUT_COLS[QFN_GDN_INPUT_SHAPES]
        return (
            qkvz[..., :qkv_cols].contiguous(),
            qkvz[..., qkv_cols:].contiguous(),
            ba[..., :b_cols].contiguous(),
            ba[..., b_cols:].contiguous(),
        )

    qkv, z, b, a = (x.new_empty((1, n)) for n in cols)
    _qwen38_fp16_gdn_input_kernel[(qkvz_weight.shape[0] + ba_weight.shape[0],)](
        x,
        qkvz_weight,
        ba_weight,
        qkv,
        z,
        b,
        a,
        K=qkvz_weight.shape[1],
        QKVZ=qkvz_weight.shape[0],
        QKV=cols[0],
        B=cols[2],
        BLOCK_K=512,
        num_warps=2,
    )
    logger.info_once("SM70 checkpoint-FP16 fused GDN input route enabled.")
    return qkv, z, b, a


def _qwen38_sm70_fp16_gdn_input_fake(
    x: torch.Tensor,
    qkvz_weight: torch.Tensor,
    ba_weight: torch.Tensor,
    packed_qkvz: torch.Tensor | None = None,
    packed_ba: torch.Tensor | None = None,
    use_v154_m3_m4: bool = False,
    use_skinny_k4: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del packed_qkvz, packed_ba, use_v154_m3_m4, use_skinny_k4
    cols = GDN_INPUT_OUTPUT_COLS.get(
        (qkvz_weight.shape, ba_weight.shape),
        GDN_INPUT_OUTPUT_COLS[QFN_GDN_INPUT_SHAPES],
    )
    batch_shape = x.shape[:-1]
    return (
        x.new_empty((*batch_shape, cols[0])),
        x.new_empty((*batch_shape, cols[1])),
        x.new_empty((*batch_shape, cols[2])),
        x.new_empty((*batch_shape, cols[3])),
    )


direct_register_custom_op(
    op_name="qwen38_sm70_fp16_gdn_input",
    op_func=_qwen38_sm70_fp16_gdn_input,
    fake_impl=_qwen38_sm70_fp16_gdn_input_fake,
)


def _mtp_batch_packing_allowed(layer: nn.Module, role: str) -> bool:
    # Match the router/shared runtime precision guards without changing their
    # forward hooks or fallbacks. The worker sets this policy before loading;
    # configure it before preparing weights, not during graph replay.
    if not envs.VLLM_SM70_SKIP_REJECTED_BATCH_PACKS:
        # 1CatAI #919 is opt-in on this branch: keep preparing the packs.
        return True
    matmul = torch.backends.cuda.matmul
    reason = None
    # Shared up keeps FP32 partials when reduced-precision reduction is off.
    if role != "shared" and not matmul.allow_fp16_reduced_precision_reduction:
        reason = "fp16_reduced_precision_reduction_disabled"
    elif matmul.allow_fp16_accumulation:
        reason = "fp16_accumulation_enabled"
    # The loaded-worker report already collects _sm70_*_reason attributes.
    setattr(layer, f"_sm70_mtp_{role}_batch_reason", reason)
    if reason is not None:
        logger.info_once(
            "Skipping SM70 MTP %s packed weights due to precision policy: %s.",
            role,
            reason,
            scope="process",
        )
    return reason is None


class Qwen38SM70FP16LinearMethod(UnquantizedLinearMethod):
    """Prepare admitted FP16 projections; use row GEMV for single tokens."""

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if getattr(layer, "_hc_cpu_staging", None) is not None:
            from .sm70_fp16_hc import _prepare_hc_batch_weight

            _prepare_hc_batch_weight(layer)
            if getattr(layer, "_sm70_hc_weight_released", False):
                return
        super().process_weights_after_loading(layer)
        if getattr(layer, "_sm70_prepare_qsa_input_batch", False):
            weight = layer.weight
            if weight.is_cuda and weight.dtype == torch.float16:
                layer.register_buffer(
                    "_sm70_qsa_input_packed",
                    _pack_qsa_input_weight(weight),
                    persistent=False,
                )
                if weight.shape[1] == 2048:
                    layer.refresh_derived_weights = MethodType(
                        _refresh_qwen4_qsa_input_pack, layer
                    )
        if (
            getattr(layer, "_sm70_qwen38_dense_batch", False)
            and layer.weight.is_cuda
            and not hasattr(torch.ops._C, "qwen38_dense_batch_sm70_out")
        ):
            raise RuntimeError(
                "Rebuild the SM70 extension for batched dense projections"
            )
        if (
            getattr(layer, "_sm70_mtp_prepare_shared_batch", False)
            or getattr(layer, "_sm70_qwen4_prepare_router_shared", False)
        ) and _mtp_batch_packing_allowed(layer, "shared"):
            weight = layer.weight
            if weight.is_cuda and weight.dtype == torch.float16:
                if not hasattr(torch.ops._C, "qwen38_shared_up_batch_sm70_out"):
                    raise RuntimeError("Rebuild the SM70 extension for shared expert")
                layer.register_buffer(
                    "_sm70_mtp_shared_packed",
                    _pack_shared_up_weight(weight).contiguous(),
                    persistent=False,
                )
                layer.refresh_derived_weights = MethodType(
                    _refresh_shared_up_pack, layer
                )
        if getattr(layer, "_sm70_qwen38_hc_batch_role", None) is not None:
            from .sm70_fp16_hc import _prepare_hc_batch_weight

            _prepare_hc_batch_weight(layer)
        if getattr(
            layer, "_sm70_mtp_prepare_router_batch", False
        ) and _mtp_batch_packing_allowed(layer, "router"):
            weight = layer.weight
            if weight.is_cuda and weight.dtype == torch.float16:
                if not hasattr(torch.ops._C, "qwen38_router_batch_sm70_out"):
                    raise RuntimeError("Rebuild the SM70 extension for batch router")
                layer.register_buffer(
                    "_sm70_mtp_router_packed",
                    _pack_router_batch_weight(weight),
                    persistent=False,
                )
        if not getattr(layer, "_sm70_qwen38_prepare_gdn_batch", False):
            return
        weight = layer.weight
        if not weight.is_cuda or weight.dtype != torch.float16:
            return  # The PLE-only/meta loader never executes this GPU route.
        use_v154 = getattr(layer, "_sm70_qwen38_gdn_input_v154", False)
        if envs.VLLM_SM70_QWEN38_GDN_NO_PACK and not use_v154:
            # 2..64 rows read the original weights (skinny dual GEMM).
            logger.info_once("SM70 Qwen3.8 GDN input: packed copy disabled.")
            return
        if not hasattr(torch.ops._C, "qwen38_gdn_input_batch_sm70_out"):
            raise RuntimeError("Rebuild the SM70 extension for batched GDN input")
        layer.register_buffer(
            "_sm70_qwen38_gdn_packed", _pack_gdn_input_weight(weight), persistent=False
        )
        if getattr(layer, "_sm70_qwen4_gdn_splitk4", False):
            layer.refresh_derived_weights = MethodType(
                _refresh_qwen4_gdn_input_pack, layer
            )

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if getattr(layer, "_sm70_hc_weight_released", False):
            return torch.ops.vllm.qwen4_sm70_hc_linear(
                x,
                layer._sm70_qwen38_hc_batch_packed,
                layer.weight.shape[0],
                layer.prefix,
                use_sm70_decode_graph_semantics(),
            )
        # The first dynamic compile sees prefill (M > 1). Keep the M=1
        # decision inside the opaque op so decode does not inherit a baked-in
        # prefill branch.
        if bias is None and use_sm70_decode_graph_semantics():
            return torch.ops.vllm.qwen38_sm70_fp16_gemv(
                x,
                layer.weight,
                getattr(layer, "prefix", ""),
                getattr(layer, "_sm70_mtp_router_packed", None),
                getattr(layer, "_sm70_qwen38_dense_batch", False),
                getattr(layer, "_sm70_qwen38_output_excluded_rows", None),
            )
        return super().apply(layer, x, bias)


def _plan_for(prefix: str, shape: tuple[int, int]) -> _GemvPlan | None:
    for suffix, expected_shape, plan in _ROLE_PLANS:
        if prefix.endswith(suffix) and shape == expected_shape:
            return plan
    # The row kernel masks K tails and accumulates in FP32; the tuned plans
    # above are preferred, but different TP shards/model widths are legal.
    if min(shape) > 0 and any(prefix.endswith(role) for role, _, _ in _ROLE_PLANS):
        return _GemvPlan(512, 4, 0)
    return None


def _exact_runtime_contract(vllm_config=None) -> bool:
    try:
        config = vllm_config or get_current_vllm_config()
        from vllm.config.vllm import _is_sm70_qwen38_decode_compile_contract

        return _is_sm70_qwen38_decode_compile_contract(
            config.model_config, config.speculative_config, config.parallel_config
        )
    except (AssertionError, AttributeError, RuntimeError):
        return False


def _batch_runtime_contract(vllm_config=None) -> bool:
    if not _exact_runtime_contract(vllm_config) or envs.VLLM_BATCH_INVARIANT:
        return False
    config = vllm_config or get_current_vllm_config()
    from vllm.model_executor.models.config import sm70_flash_next_batch_qualified

    # Verifier and draft projections obey the same local shape/layout checks.
    # Speculation is not an operator capability. HC retains its separate
    # split-K numerical policy, selected in its loader.
    return sm70_flash_next_batch_qualified(config) and not getattr(
        config.parallel_config, "use_ubatching", False
    )


def enable_qwen38_sm70_fp16_gemv(
    module: nn.Module,
    dtype: torch.dtype,
    vllm_config=None,
    *,
    target_qsa: bool = False,
) -> None:
    """Replace admitted unquantized methods before checkpoint loading."""
    capability_ok = current_platform.is_device_capability((7, 0))
    contract_ok = _exact_runtime_contract(vllm_config)
    if (
        capability_ok
        and contract_ok
        and dtype == torch.float16
        and (vllm_config or get_current_vllm_config()).speculative_config is None
    ):
        # The no-MTP control and candidate both use FP32 accumulation/reduction.
        # Never recover throughput by truncating intermediate GEMM sums.
        # MTP has separate explicit numerical-policy admission; preserve it.
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_fp16_accumulation = False
        logger.info_once("SM70 Qwen3.8 FP32 GEMM accumulation/reductions required.")
    if not envs.VLLM_SM70_QWEN38_FP16_GEMV:
        return
    if (
        envs.VLLM_SM70_QWEN4_EXP_ONLINE_QPN8
        or dtype != torch.float16
        or not capability_ok
        or not contract_ok
    ):
        logger.warning_once(
            "Qwen3.8 checkpoint-FP16 GEMV opt-in rejected: "
            "online_qpn8=%s dtype=%s sm70=%s exact_contract=%s.",
            envs.VLLM_SM70_QWEN4_EXP_ONLINE_QPN8,
            dtype,
            capability_ok,
            contract_ok,
        )
        return

    replaced = 0
    batch_allowed = bool(
        envs.VLLM_SM70_QWEN38_BATCH_FASTPATH and _batch_runtime_contract(vllm_config)
    )
    # Speculative verify batches admitted by the batch contract (MTP, DFlash).
    spec_batch = (
        batch_allowed
        and (vllm_config or get_current_vllm_config()).speculative_config is not None
    )
    qwen4_router_shared = (
        batch_allowed
        and envs.VLLM_SM70_MTP_ROUTER_BATCH
        and envs.is_set("VLLM_SM70_MTP_ROUTER_BATCH")
        and envs.VLLM_SM70_MTP_SHARED_BATCH
    )
    from .qsa import Qwen4ExpQSAAttention

    qsa_history_outputs = {
        child.o_proj
        for child in module.modules()
        if isinstance(child, Qwen4ExpQSAAttention) and child.sm70_qsa_device_history
    }
    for child in module.modules():
        if not (
            isinstance(child, LinearBase)
            and type(child.quant_method) is UnquantizedLinearMethod
            and not getattr(child, "_sm70_mtp_draft_qpn8", False)
        ):
            continue
        weight = getattr(child, "weight", None)
        if weight is None or weight.ndim != 2:
            continue
        shape = (int(weight.shape[0]), int(weight.shape[1]))
        prefix = str(getattr(child, "prefix", ""))
        shared_batch = False
        if envs.VLLM_SM70_MTP_SHARED_BATCH:
            from .sm70_fp16_hc import _mtp_batch_runtime_contract

            shared_batch = (
                prefix.endswith(_SHARED_UP_SUFFIX)
                # Flash-Next and Qwen4-35B-A3B TP4 shared expert gate_up.
                and shape in ((320, 2560), (256, 2048))
                and (
                    _mtp_batch_runtime_contract(vllm_config)
                    or (shape in _SHARED_BATCH_ANY_VERIFY_SHAPES and spec_batch)
                )
            )
        fused_router_shared = (
            qwen4_router_shared
            and prefix.endswith(_SHARED_UP_SUFFIX)
            and shape == (256, 2048)
        )
        if _plan_for(prefix, shape) is None and not (
            shared_batch or fused_router_shared
        ):
            continue
        child.quant_method = Qwen38SM70FP16LinearMethod()
        if shape == (2560, 1536):
            config = vllm_config or get_current_vllm_config()
            head_config = config.kernel_config.sm70_head or _DEFAULT_HEAD_CONFIG
            child._sm70_qwen38_output_excluded_rows = (
                head_config.qfn_output_dense_excluded_rows
            )
        child._sm70_qwen38_dense_batch = bool(
            batch_allowed
            and (
                _dense_batch_rows(prefix, shape)
                or (
                    _qwen4_dense_output_enabled(prefix, shape)
                    and child in qsa_history_outputs
                )
            )
        )
        if shared_batch:
            child._sm70_mtp_prepare_shared_batch = True
            child.forward_fused_silu_and_mul = MethodType(
                _forward_shared_batch_silu, child
            )
        if fused_router_shared:
            child._sm70_qwen4_prepare_router_shared = True
        if (
            envs.VLLM_SM70_MTP_ROUTER_BATCH
            and str(getattr(child, "prefix", "")).endswith(_ROUTER_SUFFIX)
            and _router_batch_shape_ok(prefix, shape)
        ):
            from .sm70_fp16_hc import _mtp_batch_runtime_contract

            if _mtp_batch_runtime_contract(vllm_config):
                child._sm70_mtp_prepare_router_batch = True
        replaced += 1

    if (
        target_qsa
        and vllm_config.kernel_config.sm70_qsa_input_batch
        and batch_allowed
        and envs.VLLM_SM70_QWEN38_DUAL_COMPILE
        and vllm_config.parallel_config.tensor_parallel_size in (2, 4)
        and vllm_config.speculative_config is not None
        and not torch.backends.cuda.matmul.allow_fp16_accumulation
        and not torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    ):
        for child in module.modules():
            if not isinstance(child, Qwen4ExpQSAAttention):
                continue
            qkv, index = child.qkv_proj, child.indexer.index_qk_proj
            if not (
                isinstance(qkv.quant_method, Qwen38SM70FP16LinearMethod)
                and isinstance(index.quant_method, Qwen38SM70FP16LinearMethod)
                and qkv.bias is None
                and index.bias is None
            ):
                continue
            shapes = (qkv.weight.shape, index.weight.shape)
            if shapes in (_QWEN4_QSA_INPUT_SHAPES, _QWEN4_QSA_INPUT_SHAPES_TP2) or (
                vllm_config.parallel_config.tensor_parallel_size == 4
                and shapes == ((3584, 2560), (640, 2560))
                and vllm_config.model_config.quantization == "modelopt_fp4"
                and vllm_config.speculative_config.use_qwen4_exp_mtp()
            ):
                qkv._sm70_prepare_qsa_input_batch = True
                index._sm70_prepare_qsa_input_batch = True

    fused_gdn_inputs = 0
    if envs.VLLM_SM70_QWEN38_FUSED_GDN_INPUT_FP16:
        for child in module.modules():
            qkvz = getattr(child, "in_proj_qkvz", None)
            ba = getattr(child, "in_proj_ba", None)
            qkvz_weight = getattr(qkvz, "weight", None)
            ba_weight = getattr(ba, "weight", None)
            if not (
                isinstance(qkvz_weight, torch.Tensor)
                and isinstance(ba_weight, torch.Tensor)
                and (qkvz_weight.shape, ba_weight.shape) in GDN_INPUT_OUTPUT_COLS
                and isinstance(
                    getattr(qkvz, "quant_method", None),
                    Qwen38SM70FP16LinearMethod,
                )
                and isinstance(
                    getattr(ba, "quant_method", None),
                    Qwen38SM70FP16LinearMethod,
                )
                and not bool(getattr(child, "gqa_interleaved_layout", True))
                and not bool(getattr(child, "disable_tp_for_ba_proj", True))
            ):
                continue
            child.sm70_qwen38_fp16_fused_input = True
            fused_gdn_inputs += 1
            if (qkvz_weight.shape, ba_weight.shape) != QFN_GDN_INPUT_SHAPES:
                if (
                    envs.is_set("VLLM_SM70_QWEN38_GDN_NO_PACK")
                    and not envs.VLLM_SM70_QWEN38_GDN_NO_PACK
                    and batch_allowed
                ):
                    assert qkvz is not None and ba is not None
                    qkvz._sm70_qwen38_prepare_gdn_batch = True
                    ba._sm70_qwen38_prepare_gdn_batch = True
                    qkvz._sm70_qwen4_gdn_splitk4 = True
                    ba._sm70_qwen4_gdn_splitk4 = True
                continue
            # Automatic promotion covers ordinary decode and MTP. Retain an
            # explicit legacy opt-in for other proposers; they need paired
            # quality before this default can be widened.
            batch_qualified = _batch_runtime_contract(vllm_config)
            explicit_gdn_batch = "VLLM_SM70_QWEN38_GDN_INPUT_BATCH" in os.environ
            if (
                envs.VLLM_SM70_QWEN38_GDN_INPUT_BATCH
                and (batch_qualified or explicit_gdn_batch)
            ) or (envs.VLLM_SM70_QWEN38_BATCH_FASTPATH and batch_qualified):
                assert qkvz is not None and ba is not None
                qkvz._sm70_qwen38_prepare_gdn_batch = True
                ba._sm70_qwen38_prepare_gdn_batch = True
                if (
                    batch_qualified
                    and vllm_config.kernel_config.sm70_gdn_input_v154
                    and vllm_config.speculative_config is not None
                    and (
                        vllm_config.compilation_config.cudagraph_mode.has_full_cudagraphs()
                    )
                    and not vllm_config.is_speculative_draft
                ):
                    qkvz._sm70_qwen38_gdn_input_v154 = True
                    ba._sm70_qwen38_gdn_input_v154 = True

    if replaced:
        logger.info_once(
            "Prepared %d Qwen3.8 checkpoint-FP16 SM70 M=1 GEMV projections.",
            replaced,
        )
    else:
        logger.warning_once(
            "Qwen3.8 checkpoint-FP16 GEMV opt-in matched the runtime but no "
            "target projections were found."
        )
    if fused_gdn_inputs:
        logger.info_once(
            "Prepared %d fused checkpoint-FP16 GDN inputs.",
            fused_gdn_inputs,
        )
    elif envs.VLLM_SM70_QWEN38_FUSED_GDN_INPUT_FP16:
        logger.warning_once("Fused checkpoint-FP16 GDN input opt-in found no targets.")


def prepare_qwen4_sm70_qpn8_inputs(module: nn.Module, vllm_config) -> int:
    """Add per-row K=128 signed-INT8 QPN8 copies of the H=2048 GDN/QSA input
    and output projections for 1..40 decode rows.

    The FP16 weights and their packed copies are kept for prefill and for
    41..64 rows; the GDN b/a projection stays FP16.
    """
    if (
        not vllm_config.kernel_config.sm70_qwen4_qpn8_projections
        or not current_platform.is_device_capability(70)
        or envs.VLLM_BATCH_INVARIANT
    ):
        return 0
    from vllm.model_executor.layers.quantization.sm70_online_qpn8 import (
        prepare_row_group_int8_qpn8_weight,
    )

    from .qsa import Qwen4ExpQSAAttention

    def add(role: str, layer: nn.Module, weight: torch.Tensor) -> None:
        codes, scales = prepare_row_group_int8_qpn8_weight(weight)
        layer.register_buffer("_sm70_qwen4_qpn8_codes", codes, persistent=False)
        layer.register_buffer("_sm70_qwen4_qpn8_scales", scales, persistent=False)
        _QWEN4_QPN8[role][layer.weight.data_ptr()] = (codes, scales)

    counts = [0, 0, 0]
    for child in module.modules():
        if getattr(child, "sm70_qwen38_fp16_fused_input", False):
            qkvz, ba = child.in_proj_qkvz, child.in_proj_ba
            if (
                (tuple(qkvz.weight.shape), tuple(ba.weight.shape))
                in (QWEN4_GDN_INPUT_SHAPES, QWEN4_TP2_GDN_INPUT_SHAPES)
                and qkvz.weight.is_cuda
                and qkvz.weight.dtype == torch.float16
            ):
                add("gdn", qkvz, qkvz.weight)
                counts[0] += 1
        if isinstance(child, Qwen4ExpQSAAttention) and getattr(
            child.qkv_proj, "_sm70_prepare_qsa_input_batch", False
        ):
            qkv, index = child.qkv_proj, child.indexer.index_qk_proj
            if (
                tuple(qkv.weight.shape),
                tuple(index.weight.shape),
            ) == _QWEN4_QSA_INPUT_SHAPES:
                add("qsa", qkv, torch.cat((qkv.weight, index.weight)))
                counts[1] += 1
        prefix = getattr(child, "prefix", "")
        if (
            isinstance(child, LinearBase)
            and isinstance(
                getattr(child, "quant_method", None), Qwen38SM70FP16LinearMethod
            )
            and isinstance(prefix, str)
            and prefix.endswith((_GDN_OUT_SUFFIX, _QSA_OUT_SUFFIX))
            and tuple(child.weight.shape) == (2048, 1024)
            and child.weight.is_cuda
            and child.weight.dtype == torch.float16
            and getattr(child, "bias", None) is None
        ):
            add("out", child, child.weight)
            counts[2] += 1
    logger.info_once(
        "Prepared SM70 Qwen4 H=2048 K=128 signed-INT8 QPN8 decode buffers "
        "(%d GDN + %d QSA + %d out_proj); FP16 weights kept for prefill, "
        "41..64 rows and GDN b/a.",
        *counts,
    )
    return sum(counts)


__all__ = [
    "Qwen38SM70FP16LinearMethod",
    "_qwen38_fp16_gdn_input_kernel",
    "enable_qwen38_sm70_fp16_gemv",
    "prepare_qwen4_sm70_qpn8_inputs",
]
