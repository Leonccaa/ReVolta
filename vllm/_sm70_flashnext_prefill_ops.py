# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Loader for the SM70 native prefill extension."""

import importlib
from functools import cache
from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import direct_register_custom_op

if TYPE_CHECKING:
    from vllm.model_executor.layers.linear import RowParallelLinear

_PENDING_SHARED_GATE_LOGITS: dict[tuple[torch.device, int], torch.Tensor] = {}


@cache
def has_sm70_flashnext_prefill_ops() -> bool:
    try:
        importlib.import_module("vllm._sm70_flashnext_prefill_C")
    except ImportError:
        return False

    return True


def has_sm70_hc_prefill_peer_ops() -> bool:
    return has_sm70_flashnext_prefill_ops() and hasattr(
        torch.ops.vllm_sm70_fn_prefill, "hc_p2p_gather_peers_async_h2048"
    )


def _hc_prefill_output_projection(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    from vllm.models.qwen4_exp.nvidia.sm70_hc_prefill_peer import (
        get_active_hc_prefill_peer,
    )

    owner = get_active_hc_prefill_peer()
    if owner is not None and x.is_contiguous():
        rows = x.shape[0]
        padded_rows = round_up(rows, 4)
        ipc_view = owner.get_next_rs_view(padded_rows)
        if ipc_view is not None:
            output = ipc_view[:rows]
            torch.mm(x, weight.T, out=output)
            if rows < padded_rows:
                ipc_view[rows:].zero_()
            owner.mark_rs_prestaged(output.data_ptr(), 0, False, ipc_view.data_ptr())
            return output
    return torch.nn.functional.linear(x, weight)


def _hc_prefill_output_projection_fake(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


direct_register_custom_op(
    op_name="sm70_hc_prefill_output_projection",
    op_func=_hc_prefill_output_projection,
    fake_impl=_hc_prefill_output_projection_fake,
)


def maybe_hc_prefill_output_projection(
    x: torch.Tensor, layer: "RowParallelLinear"
) -> torch.Tensor | None:
    from vllm.models.qwen4_exp.nvidia.sm70_hc_prefill_peer import hc_prefill_peer_active

    if not hc_prefill_peer_active():
        return None
    from vllm.model_executor.layers.linear import (
        RowParallelLinear,
        UnquantizedLinearMethod,
    )
    from vllm.models.qwen4_exp.nvidia.sm70_fp16_gemv import Qwen38SM70FP16LinearMethod

    if (
        isinstance(layer, RowParallelLinear)
        and x.ndim == 2
        and x.dtype == torch.float16
        and layer.input_is_parallel
        and layer.output_size == 2048
        and layer.bias is None
        and type(layer.quant_method)
        in (UnquantizedLinearMethod, Qwen38SM70FP16LinearMethod)
        and layer.weight.dtype == torch.float16
        and layer.weight.is_contiguous()
    ):
        return torch.ops.vllm.sm70_hc_prefill_output_projection(x, layer.weight)
    return None


def pop_pending_shared_gate_logits(down_weight: torch.Tensor) -> torch.Tensor | None:
    return _PENDING_SHARED_GATE_LOGITS.pop(
        (down_weight.device, down_weight.data_ptr()), None
    )


def _hc_prefill_shared_expert(
    x: torch.Tensor, packed_weight: torch.Tensor, down_weight: torch.Tensor
) -> torch.Tensor:
    from vllm.models.qwen4_exp.nvidia.sm70_hc_prefill_peer import (
        get_active_hc_prefill_peer,
    )

    rows = x.shape[0]
    raw = torch.nn.functional.linear(x, packed_weight)
    act = x.new_empty((rows, down_weight.shape[1]))
    gate_logits = x.new_empty((rows, 1))
    native = torch.ops.vllm_sm70_fn_prefill
    native.silu_mul_split_gate_gen(act, gate_logits, raw)
    del raw
    shared_out = torch.nn.functional.linear(act, down_weight)
    owner = get_active_hc_prefill_peer()
    # #1707: the multi-stream shared expert can run after the routed kernel.
    if (
        rows > envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD
        and owner is not None
        and owner.can_prestage_rows(round_up(rows, 4))
    ):
        _PENDING_SHARED_GATE_LOGITS[(down_weight.device, down_weight.data_ptr())] = (
            gate_logits
        )
    else:
        native.shared_gate_mul_inplace(shared_out, gate_logits)
    return shared_out


def _hc_prefill_shared_expert_fake(
    x: torch.Tensor, packed_weight: torch.Tensor, down_weight: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((x.shape[0], down_weight.shape[0]))


direct_register_custom_op(
    op_name="sm70_hc_prefill_shared_expert",
    op_func=_hc_prefill_shared_expert,
    fake_impl=_hc_prefill_shared_expert_fake,
)
