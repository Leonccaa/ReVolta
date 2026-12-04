# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Row-major FP16 projections for Hy4 decode and verification on Volta."""

from typing import cast

import torch
from torch import nn

from vllm import _sm70_ops, envs
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.platforms import current_platform

from .cache import FlashMetadata

_Plan = tuple[int, int, int, int]
_RowPlans = tuple[tuple[int, _Plan], ...]

# TP4 weight shape (N, K) -> inclusive M limits and (ng, warps_n, warps_k, splits).
# Plans use the cold-weight V100 measurements at M = 1, 6, 12 and 48.
_PLANS: dict[tuple[int, int], _RowPlans] = {
    (1744, 3072): ((1, (1, 1, 8, 1)), (48, (2, 1, 4, 1))),  # DSA A
    (1600, 3072): ((6, (1, 1, 8, 1)), (48, (2, 1, 4, 1))),  # SWA A
    (2048, 1024): ((12, (2, 1, 4, 1)),),  # DSA q_b and indexer query
    (2048, 3072): ((48, (2, 1, 4, 1)),),  # DSA gate
    (4096, 3072): (  # SWA gate
        (6, (2, 1, 4, 1)),
        (12, (4, 1, 4, 1)),
        (48, (2, 4, 2, 1)),
    ),
    (3072, 2048): ((48, (2, 1, 2, 1)),),  # DSA output
    (3072, 4096): (  # SWA output
        (1, (2, 1, 2, 1)),
        (12, (2, 1, 4, 1)),
        (48, (2, 1, 1, 2)),
    ),
    (3072, 384): ((6, (1, 1, 2, 1)),),  # Shared expert down
    (3072, 1536): ((12, (2, 1, 4, 1)),),  # Routed expert up
    (6912, 3072): (  # Dense FFN gate/up
        (6, (1, 2, 4, 1)),
        (12, (2, 1, 2, 1)),
        (48, (2, 2, 1, 1)),
    ),
    (3072, 3456): (  # Dense FFN down
        (6, (4, 1, 4, 1)),
        (12, (2, 1, 4, 1)),
        (48, (2, 1, 2, 1)),
    ),
}


class _Hy4SkinnyLinearMethod(UnquantizedLinearMethod):
    def __init__(self, attention_name: str, plans: _RowPlans) -> None:
        self.attention_name = attention_name
        self.plans = plans

    def apply(
        self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        weight = layer.weight
        if (
            x.is_cuda
            and x.dtype == weight.dtype == torch.float16
            and x.ndim == 2
            and 1 <= x.shape[0] <= self.plans[-1][0]
            and x.stride(1) == 1
            and (x.shape[0] == 1 or x.stride(0) >= x.shape[1] and x.stride(0) % 8 == 0)
            and x.storage_offset() % 8 == 0
            and weight.is_contiguous()
            and weight.storage_offset() % 8 == 0
            and not envs.VLLM_BATCH_INVARIANT
            and not torch.backends.cuda.matmul.allow_fp16_accumulation
            and is_forward_context_available()
        ):
            metadata = cast(
                dict[str, FlashMetadata] | None, get_forward_context().attn_metadata
            )
            if metadata is not None and metadata[self.attention_name].decode:
                m, n = x.shape[0], weight.shape[0]
                for limit, plan in self.plans:
                    if m <= limit:
                        break
                splits = plan[-1]
                out = x.new_empty((m, n))
                workspace = x.new_empty(
                    (splits * m * n if splits > 1 else 0,), dtype=torch.float32
                )
                _sm70_ops.fp16_skinny_gemm_sm70_out(
                    out, x, weight, bias, workspace, *plan
                )
                return out
        return super().apply(layer, x, bias)


def install_skinny_projections(attention_name: str, *layers: nn.Module) -> None:
    if not current_platform.is_device_capability(70) or not hasattr(
        torch.ops._C, "fp16_skinny_gemm_sm70_out"
    ):
        return
    for layer in layers:
        if (
            isinstance(layer, LinearBase)
            and type(layer.quant_method) is UnquantizedLinearMethod
            and (plans := _PLANS.get(tuple(layer.weight.shape)))
        ):
            layer.quant_method = _Hy4SkinnyLinearMethod(attention_name, plans)
