# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Share DCP and MTP scratch across disjoint parts of a lane forward.

DCP2 local/partial/LSE live together, from QSA localize through A2A pack,
without a TP baton handoff. The later MTP store keeps the baton until chunk
end, past the draft's pre-FC norm (the last hidden read). The two seats use
one compute stream per tier; the existing chunk/segment fence orders tiers.
A job with images or video never pipelines (PrefillLane._run_job): it runs
on the lane runner alone, one synchronized forward at a time, and its
encoder and encoder-cache copies use none of these buffers.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.v1.lane.scope import RunnerScope, current_scope

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

logger = init_logger(__name__)
DCP = (
    ("qsa_dcp_local_indices", "dcp_local_indices_buffer"),
    ("qsa_dcp_partial_output", "dcp_partial_output_buffer"),
    ("qsa_dcp_partial_lse", "dcp_partial_lse_buffer"),
)
HIDDEN = "mtp_hidden"


def prepare(
    main: GPUModelRunner,
    tier_sms: tuple[int, ...],
) -> dict[str, torch.Tensor] | None:
    """On the main thread: check admission and get the original buffer keys."""
    from vllm.distributed.device_communicators.custom_all_reduce import (
        get_sm70_interconnect_mode,
    )
    from vllm.distributed.parallel_state import get_tp_group
    from vllm.models.qwen4_exp.nvidia.model import (
        Qwen4ExpForCausalLM,
        Qwen4ExpForConditionalGeneration,
    )

    # Unlike the IPC reachability result, the initialized main TP custom AR
    # identifies PEX positively (including when _peer_access gives nvlink=None).
    comm = get_tp_group().device_communicator
    if tier_sms != (80, 48):
        reason = "requires 80/48 SM tiers"
    elif get_sm70_interconnect_mode(getattr(comm, "ca_comm", None)) != "pex_p2p":
        reason = "requires the main TP's admitted PCIe PEX mode"
    elif main.vllm_config.prefill_lane_config.peer_copy_staging != "device":
        reason = "requires device peer-copy staging"
    else:
        model = main.model
        if isinstance(model, Qwen4ExpForConditionalGeneration):
            model = model.language_model
        # The target backbone owns the one DCP set its QSA layers share;
        # it exists only for DCP2, and the hidden store only for MTP.
        if isinstance(model, Qwen4ExpForCausalLM):
            hidden = model.get_mtp_target_hidden_states()
            tensors = {name: getattr(model.model, attr, None) for name, attr in DCP}
            if hidden is not None and all(t is not None for t in tensors.values()):
                tensors[HIDDEN] = hidden
                return tensors
        reason = "no target DCP2 and MTP buffers"
    logger.warning("Prefill lane DCP/MTP sharing off (%s): separate buffers.", reason)
    return None


def bind(scope: RunnerScope, tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    """On the lane thread, before load_model binds the speculator's hidden."""
    assert current_scope() is scope and not scope.frozen
    assert all((id(t), name) not in scope.buffers for name, t in tensors.items()), (
        "Shared buffers must bind before the lane runner is built"
    )
    end = size = separate = 0
    members = []  # DCP in order, then hidden reuses the same starting offset.
    for name, owner in tensors.items():
        shape = (scope.max_tokens, *owner.shape[1:])
        nbytes = math.prod(shape) * owner.element_size()
        offset = 0 if name == HIDDEN else end
        end = (offset + nbytes + 511) // 512 * 512
        size = max(size, end)
        separate += nbytes
        members.append((name, owner, shape, offset, nbytes))
    hidden_owner = tensors[HIDDEN]
    storage = torch.empty(size, dtype=torch.uint8, device=hidden_owner.device)
    for name, owner, shape, offset, nbytes in members:
        scope.buffers[id(owner), name] = (
            storage[offset : offset + nbytes].view(owner.dtype).view(shape)
        )
    logger.info(
        "Prefill lane DCP/MTP sharing: %.2f MiB shared at %d rows (%.2f MiB separate).",
        size / 2**20,
        scope.max_tokens,
        separate / 2**20,
    )
    return scope.buffers[id(hidden_owner), HIDDEN]
