# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.buffer_utils import StagedWriteTensor

# The mask sets at most this many token IDs of a row to -inf: the two EOS
# slots below, which hold the same ID when the model has one EOS token.
NUM_MASKED_EOS = 2


class ReasoningEOSState:
    def __init__(self, max_num_reqs: int, device: torch.device):
        # Slot layout: EOS + 1 (zero means inactive), EOS, think end, tool start.
        self.slots = StagedWriteTensor((max_num_reqs, 4), torch.int32, device)
        self.requests: set[int] = set()

    def add_request(
        self,
        slot: int,
        config: tuple[tuple[int, ...], int, int] | None,
        confirmed_output: list[int],
    ) -> None:
        self.requests.discard(slot)
        if config is not None:
            eos, end, tool = config
            if end not in confirmed_output and tool not in confirmed_output:
                self.requests.add(slot)
                self.slots.stage_write(slot, 0, [eos[0] + 1, eos[-1], end, tool])
                return
        self.slots.stage_write_elem(slot, 0)

    def active_requests(self, indices: np.ndarray) -> list[int]:
        if not self.requests:
            return []
        return [i for i, slot in enumerate(indices) if slot in self.requests]

    def mask(
        self,
        logits: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        input_ids: torch.Tensor,
        local_pos: torch.Tensor,
        masked_rows: torch.Tensor | None = None,
    ) -> None:
        _mask_reasoning_eos[(logits.shape[0],)](
            logits,
            logits.stride(0),
            self.slots.gpu,
            expanded_idx_mapping,
            input_ids,
            local_pos,
            masked_rows,
            num_warps=1,
        )

    def mask_window(
        self,
        ids: torch.Tensor,
        logits: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        input_ids: torch.Tensor,
        local_pos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply ``mask`` to a candidate window ordered by score, then ID.

        Masked candidates move to the end and the others keep their order, so
        the leading entries are the top of the masked full-vocabulary row as
        long as the window holds ``NUM_MASKED_EOS`` more entries than are used.
        """
        _launch_window_mask(
            ids, logits, self.slots.gpu, expanded_idx_mapping, input_ids, local_pos
        )
        order = torch.argsort(torch.isneginf(logits).to(torch.int8), dim=1, stable=True)
        return ids.gather(1, order), logits.gather(1, order)

    def warmup(self, vocab_size: int) -> None:
        """Compile the dense mask, with and without the masked-row output;
        warmup requests do not reason, so serving would compile it."""
        device = self.slots.gpu.device
        logits = torch.zeros((1, vocab_size), dtype=torch.float32, device=device)
        inactive = torch.zeros((1, 4), dtype=torch.int32, device=device)
        zero = torch.zeros(1, dtype=torch.int32, device=device)
        masked_rows = torch.empty(1, dtype=torch.bool, device=device)
        for rows in (None, masked_rows):
            _mask_reasoning_eos[(1,)](
                logits,
                logits.stride(0),
                inactive,
                zero,
                zero,
                zero,
                rows,
                num_warps=1,
            )

    def warmup_window(self, width: int) -> None:
        """Compile the window mask; warmup requests do not reason."""
        device = self.slots.gpu.device
        ids = torch.zeros((1, width), dtype=torch.int64, device=device)
        logits = torch.zeros((1, width), dtype=torch.float32, device=device)
        inactive = torch.zeros((1, 4), dtype=torch.int32, device=device)
        zero = torch.zeros(1, dtype=torch.int32, device=device)
        _launch_window_mask(ids, logits, inactive, zero, zero, zero)


def _launch_window_mask(
    ids: torch.Tensor,
    logits: torch.Tensor,
    slots: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    input_ids: torch.Tensor,
    local_pos: torch.Tensor,
) -> None:
    width = ids.shape[1]
    _mask_reasoning_eos_window[(ids.shape[0],)](
        ids,
        ids.stride(0),
        logits,
        logits.stride(0),
        slots,
        expanded_idx_mapping,
        input_ids,
        local_pos,
        WIDTH=width,
        BLOCK=triton.next_power_of_2(width),
        num_warps=1,
    )


@triton.jit
def _reasoning_eos_row(slots_ptr, slot, input_ids_ptr, row, local_pos_ptr):
    """Whether verifier ``row`` is still reasoning, and the EOS IDs it masks."""
    first_eos_plus_one = tl.load(slots_ptr + 4 * slot)
    active = first_eos_plus_one > 0
    if active:
        local_pos = tl.load(local_pos_ptr + row)
        end = tl.load(slots_ptr + 4 * slot + 2)
        tool = tl.load(slots_ptr + 4 * slot + 3)
        # Packed row zero holds the last confirmed input. On verifier row i,
        # input IDs at offsets 1..i are the first i proposals.
        for offset in range(1, local_pos + 1):
            token = tl.load(input_ids_ptr + row - local_pos + offset)
            active &= (token != end) & (token != tool)
    second_eos = tl.load(slots_ptr + 4 * slot + 1)
    return active, first_eos_plus_one - 1, second_eos


@triton.jit
def _mask_reasoning_eos(
    logits_ptr,
    logits_stride,
    slots_ptr,
    expanded_idx_mapping_ptr,
    input_ids_ptr,
    local_pos_ptr,
    masked_rows_ptr,
):
    row = tl.program_id(0)
    slot = tl.load(expanded_idx_mapping_ptr + row)
    active, first_eos, second_eos = _reasoning_eos_row(
        slots_ptr, slot, input_ids_ptr, row, local_pos_ptr
    )
    if active:
        tl.store(logits_ptr + row * logits_stride + first_eos, -float("inf"))
        tl.store(logits_ptr + row * logits_stride + second_eos, -float("inf"))
    if masked_rows_ptr is not None:
        tl.store(masked_rows_ptr + row, active)


@triton.jit
def _mask_reasoning_eos_window(
    ids_ptr,
    ids_stride,
    logits_ptr,
    logits_stride,
    slots_ptr,
    expanded_idx_mapping_ptr,
    input_ids_ptr,
    local_pos_ptr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(expanded_idx_mapping_ptr + row)
    active, first_eos, second_eos = _reasoning_eos_row(
        slots_ptr, slot, input_ids_ptr, row, local_pos_ptr
    )
    if active:
        offsets = tl.arange(0, BLOCK)
        valid = offsets < WIDTH
        ids = tl.load(ids_ptr + row * ids_stride + offsets, mask=valid, other=-1)
        hit = valid & ((ids == first_eos) | (ids == second_eos))
        tl.store(logits_ptr + row * logits_stride + offsets, -float("inf"), mask=hit)
