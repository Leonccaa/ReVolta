# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDN input projection for 2..64 rows on the row-major weights (SM70).

For Qwen3.8, opt-in ``VLLM_SM70_QWEN38_GDN_NO_PACK=1``: the loader skips the
packed N32/K16 copy of ``in_proj_qkvz``/``in_proj_ba`` (725.6 MiB per TP4
rank). Qwen4 uses row-major weights when the packed projection is off or
the batch exceeds its row limit. This path uses the
SM70 FP16 skinny dual GEMM ``fp16_skinny_gemm2_sm70_out``
(``csrc/sm70_turbomind/ops/fp16_skinny_gemm_sm70.cu``) on the original
checkpoint weights. One launch computes both projections and writes
contiguous qkv/z/b/a (no split copy).

The kernel reads each weight once per call for all rows, accumulates in FP32
and rounds to FP16 once; every reduction is fixed order (no atomics). The K
partition depends only on ``(warps_k, splits)`` and stays fixed across widths
within each mode, so each row's result is independent of the batch width.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

MIN_ROWS = 2
MAX_ROWS = 64  # kMaxRows of the native op
# (qkvz weight shape, ba weight shape) -> (qkv, z, b, a) columns.
QFN_GDN_INPUT_SHAPES = ((4096, 2560), (24, 2560))
QWEN4_GDN_INPUT_SHAPES = ((3072, 2048), (16, 2048))
QWEN4_TP2_GDN_INPUT_SHAPES = ((6144, 2048), (32, 2048))
GDN_INPUT_OUTPUT_COLS: dict[
    tuple[tuple[int, ...], tuple[int, ...]], tuple[int, int, int, int]
] = {
    QFN_GDN_INPUT_SHAPES: (2560, 1536, 12, 12),
    QWEN4_GDN_INPUT_SHAPES: (2048, 1024, 8, 8),
    QWEN4_TP2_GDN_INPUT_SHAPES: (4096, 2048, 16, 16),
}
_OP2 = "fp16_skinny_gemm2_sm70_out"


class SkinnyConfig(NamedTuple):
    ng: int  # 8-column groups per warp
    warps_n: int  # warps splitting the CTA's columns
    warps_k: int  # warps splitting K inside a CTA
    splits: int  # CTAs splitting K (> 1 adds a fixed-order reduce kernel)


# Plan for the fused N = 4096 + 24, K = 2560 launch; one plan for every M.
PLAN = SkinnyConfig(1, 1, 2, 1)

# VLLM_SM70_GDN_SKINNY_MPLAN (default off) picks the column tiling by M.
# Only ng changes; warps_k and splits (the K partition, hence every row's
# summation order) stay those of PLAN, so outputs are bit-identical to PLAN
# and still independent of the batch width. Measured on one V100 (one TP4
# rank's shapes, M = 2..48, all nine (ng, warps_n) choices byte-equal to
# PLAN): ng=2 is 8-26% faster for M = 9..24 and 33..48, within 1-2% for
# M <= 8 (kept at PLAN) and slower for M = 25..32 (kept at PLAN).
_SKINNY_MPLAN = envs.VLLM_SM70_GDN_SKINNY_MPLAN
_PLAN_NG2 = SkinnyConfig(2, 1, 2, 1)
_PLAN_K4 = SkinnyConfig(1, 1, 4, 1)
_PLAN_K4_NG2 = SkinnyConfig(2, 1, 4, 1)


def plan_for(m: int, *, use_k4: bool = False) -> SkinnyConfig:
    ng2 = _SKINNY_MPLAN and (9 <= m <= 24 or 33 <= m <= MAX_ROWS)
    if use_k4:
        return _PLAN_K4_NG2 if ng2 or m in (4, 8) else _PLAN_K4
    return _PLAN_NG2 if ng2 else PLAN


@lru_cache(maxsize=1)
def native_available() -> bool:
    return hasattr(torch.ops._C, _OP2)


def _is_sm70() -> bool:
    return current_platform.is_device_capability(70)


def _device_ok(t: torch.Tensor) -> bool:
    return t.is_cuda


def _launch2(
    outs: tuple[torch.Tensor, ...],
    x2d: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
    workspace: torch.Tensor,
    config: SkinnyConfig,
) -> None:
    torch.ops._C.fp16_skinny_gemm2_sm70_out(*outs, x2d, w0, w1, workspace, *config)


def rows_admitted(m: int) -> bool:
    return MIN_ROWS <= m <= MAX_ROWS


def _weight_ok(weight: torch.Tensor, x: torch.Tensor) -> bool:
    return bool(
        weight.dtype == torch.float16
        and _device_ok(weight)
        and weight.device == x.device
        and weight.shape[1] == x.shape[-1]
        and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
    )


def admitted(
    x: torch.Tensor, qkvz_weight: torch.Tensor, ba_weight: torch.Tensor
) -> bool:
    return bool(
        x.ndim == 2
        and rows_admitted(x.shape[0])
        and x.dtype == torch.float16
        and _device_ok(x)
        and (qkvz_weight.shape, ba_weight.shape) in GDN_INPUT_OUTPUT_COLS
        and _weight_ok(qkvz_weight, x)
        and _weight_ok(ba_weight, x)
        and not envs.VLLM_BATCH_INVARIANT
        # FP32 accumulation only: an explicit FP16-accumulation request keeps
        # the cuBLAS route that honors it.
        and not torch.backends.cuda.matmul.allow_fp16_accumulation
        and _is_sm70()
        and native_available()
    )


def _input_2d(x: torch.Tensor) -> torch.Tensor:
    """Unit column stride and 16-byte aligned rows, else an aligned copy."""
    aligned = (
        x.stride(-1) == 1
        and (x.shape[0] == 1 or x.stride(0) % 8 == 0)
        and x.data_ptr() % 16 == 0
    )
    return x if aligned else x.clone(memory_format=torch.contiguous_format)


def _workspace(x2d: torch.Tensor, config: SkinnyConfig, n: int) -> torch.Tensor:
    numel = config.splits * x2d.shape[0] * n if config.splits > 1 else 0
    return torch.empty((numel,), dtype=torch.float32, device=x2d.device)


def gdn_input_rowmajor(
    x: torch.Tensor,
    qkvz_weight: torch.Tensor,
    ba_weight: torch.Tensor,
    *,
    use_k4: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Contiguous ``(qkv, z, b, a)`` of ``x @ qkvz.T`` / ``x @ ba.T``.

    Returns ``None`` when not admitted; the caller keeps its fallback.
    """
    if not admitted(x, qkvz_weight, ba_weight):
        return None
    m = x.shape[0]
    cols = GDN_INPUT_OUTPUT_COLS[qkvz_weight.shape, ba_weight.shape]
    x2d = _input_2d(x)
    outs = tuple(x2d.new_empty((m, n)) for n in cols)
    plan = plan_for(m, use_k4=use_k4)
    _launch2(outs, x2d, qkvz_weight, ba_weight, _workspace(x2d, plan, sum(cols)), plan)
    logger.info_once(
        "SM70 GDN input: row-major skinny dual GEMM for 2..64 rows "
        "(K4=%s, per-M ng=2 plan=%s).",
        use_k4,
        _SKINNY_MPLAN,
    )
    return outs  # type: ignore[return-value]


__all__ = [
    "MAX_ROWS",
    "MIN_ROWS",
    "PLAN",
    "SkinnyConfig",
    "admitted",
    "plan_for",
    "gdn_input_rowmajor",
    "native_available",
    "rows_admitted",
]
