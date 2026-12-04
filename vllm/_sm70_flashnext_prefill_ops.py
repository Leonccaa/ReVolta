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


def wait_hc_ag_peers_if_needed() -> None:
    from vllm.models.qwen4_exp.nvidia.sm70_hc_prefill_peer import (
        get_active_hc_prefill_peer,
    )

    owner = get_active_hc_prefill_peer()
    if owner is not None:
        owner.wait_ag_peers_ready()


def _linear_with_ag_overlap(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    from vllm.models.qwen4_exp.nvidia.sm70_hc_prefill_peer import (
        get_active_hc_prefill_peer,
    )

    owner = get_active_hc_prefill_peer()
    if owner is not None:
        local_rows = owner.ag_local_rows(x)
        if local_rows is not None:
            first, last = local_rows
            out = x.new_empty((x.shape[0], weight.shape[0]))
            if first < last:
                torch.mm(x[first:last], weight.T, out=out[first:last])
            owner.wait_ag_peers_ready()
            if first > 0:
                torch.mm(x[:first], weight.T, out=out[:first])
            if last < x.shape[0]:
                torch.mm(x[last:], weight.T, out=out[last:])
            return out
        owner.wait_ag_peers_ready()
    return torch.nn.functional.linear(x, weight)


def hc_prefill_input_linear(x: torch.Tensor, layer: torch.nn.Module) -> torch.Tensor:
    """Run the first eligible projection inside its existing opaque boundary."""
    from vllm.models.qwen4_exp.nvidia.sm70_hc_prefill_peer import (
        get_active_hc_prefill_peer,
    )

    owner = get_active_hc_prefill_peer()
    if owner is not None and owner.ag_local_rows(x) is not None:
        from vllm.model_executor.layers.linear import (
            ColumnParallelLinear,
            ReplicatedLinear,
            UnquantizedLinearMethod,
        )
        from vllm.models.qwen4_exp.nvidia.sm70_fp16_gemv import (
            Qwen38SM70FP16LinearMethod,
        )

        if (
            isinstance(layer, (ColumnParallelLinear, ReplicatedLinear))
            and not (isinstance(layer, ColumnParallelLinear) and layer.gather_output)
            and layer.bias is None
            and type(layer.quant_method)
            in (UnquantizedLinearMethod, Qwen38SM70FP16LinearMethod)
            and layer.weight.dtype == x.dtype == torch.float16
        ):
            return _linear_with_ag_overlap(x, layer.weight)
    wait_hc_ag_peers_if_needed()
    output, _ = layer(x)
    return output


def maybe_fold_qsa_prefill_input(
    x: torch.Tensor, positions: torch.Tensor, layer: torch.nn.Module
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Project full-height K and only this peer rank's two Q row eighths."""
    from vllm.models.qwen4_exp.nvidia.sm70_hc_prefill_peer import (
        get_active_hc_prefill_peer,
    )

    owner = get_active_hc_prefill_peer()
    if owner is None or x.shape[1] != 2048 or x.dtype != torch.float16:
        return None

    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.models.qwen4_exp.nvidia.ops.qsa import (
        _SM70_INDEXER_CUBLAS,
        _SM70_INDEXER_CUBLAS_MIN_ROWS,
        _qsa_indexer_cublas_work_supported,
    )
    from vllm.models.qwen4_exp.nvidia.sm70_fp16_gemv import (
        Qwen38SM70FP16LinearMethod,
    )

    rows = x.shape[0]
    part_rows = rows >> 2
    if not (
        _SM70_INDEXER_CUBLAS
        and part_rows >= _SM70_INDEXER_CUBLAS_MIN_ROWS
        and _qsa_indexer_cublas_work_supported(part_rows, part_rows)
        and layer.output_size == 640
        and layer.bias is None
        and type(layer.quant_method)
        in (UnquantizedLinearMethod, Qwen38SM70FP16LinearMethod)
        and layer.weight.dtype == x.dtype
        and not torch.cuda.is_current_stream_capturing()
    ):
        return None

    owner.wait_ag_peers_ready()
    raw_keys = torch.nn.functional.linear(x, layer.weight[512:])
    h_step = rows >> 3
    rank = owner.rank
    first = slice(rank * h_step, (rank + 1) * h_step)
    second = slice((7 - rank) * h_step, (8 - rank) * h_step)
    projected_q = x.new_empty((part_rows, 512))
    q_weight_t = layer.weight[:512].T
    torch.mm(x[first], q_weight_t, out=projected_q[:h_step])
    torch.mm(x[second], q_weight_t, out=projected_q[h_step:])
    q_positions = torch.cat((positions[..., first], positions[..., second]), dim=-1)
    return projected_q, raw_keys, q_positions


def _clone_after_hc_ag(x: torch.Tensor) -> torch.Tensor:
    wait_hc_ag_peers_if_needed()
    return x.clone()


direct_register_custom_op(
    op_name="sm70_clone_after_hc_ag",
    op_func=_clone_after_hc_ag,
    fake_impl=torch.empty_like,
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
    raw = _linear_with_ag_overlap(x, packed_weight)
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
