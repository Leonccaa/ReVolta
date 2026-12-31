# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One active lane directory. Physical slot ownership survives job switches."""

from collections.abc import Sequence

import torch

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["Hot", "Total"])
def _bind(Ids, Mask, Loc, Hot, Total, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    hid = tl.load(Ids + i, i < Total, 0)
    tl.store(Mask + hid, 1, i < Hot)
    tl.store(Loc + hid, i - Hot + 1, (i >= Hot) & (i < Total))


@triton.jit(do_not_specialize=["Count"])
def _visit_loan(
    Ids,
    Loc,
    Map,
    Owner,
    Age,
    Slots,
    Width,
    Count,
    K: tl.constexpr,
    G: tl.constexpr,
    FRESH: tl.constexpr,
    B: tl.constexpr,
):
    # Enumerate just the lent IDs. Two jobs can own copies of the same gid.
    i = tl.program_id(0) * B + tl.arange(0, B)
    layer = tl.program_id(1)
    valid = i < Count
    slot = tl.load(Ids + i // K, valid, 0) * K + i % K
    pos = layer * Slots + slot
    if FRESH:
        tl.store(Owner + pos, -1, valid)
        tl.store(Age + pos, 0, valid)
    else:
        gid = tl.load(Owner + pos, valid, -1)
        row = tl.load(Loc + tl.maximum(gid, 0) // G, gid >= 0, 0)
        tl.device_assert((gid < 0) | (row > 0), "owner outside active history")
        key = row * G + tl.maximum(gid, 0) % G
        tl.store(Map + layer * Width + key, slot, gid >= 0)


class ActiveDirectory:
    """Shared by two seats. Only primary switches jobs at a drained boundary."""

    def __init__(self, shape, device, rows: int):
        self.rows = rows
        self.loc = torch.zeros(shape.num_blocks, dtype=torch.int32, device=device)
        # Dummy batches only address page zero and may borrow any non-null slot.
        self.mask = torch.ones(shape.num_blocks, dtype=torch.int8, device=device)
        self.mask[0] = 0

    def begin(self, view, hot_ids: Sequence[int], history_ids: Sequence[int]):
        pages = list(dict.fromkeys(history_ids))
        if not pages or len(pages) >= self.rows or 0 in pages or not hot_ids:
            raise ValueError("expected a nonempty lane loan and complete history")
        device = view.device
        ids = torch.tensor(
            [*hot_ids, *pages],
            dtype=torch.int32,
            device="cpu",
            pin_memory=device.type == "cuda",
        ).to(device, non_blocking=True)
        view.clock.zero_()
        view.eviction_hand.zero_()
        self._activate(view, ids, len(hot_ids), True)

    def save(self, view):
        return self.ids, self.hot, view.clock.clone(), view.eviction_hand.clone()

    def restore(self, view, saved):
        ids, hot, clock, hand = saved
        # A different tier can restore the job on another CUDA stream.
        if clock.is_cuda:
            stream = torch.cuda.current_stream(clock.device)
            clock.record_stream(stream)
            hand.record_stream(stream)
        view.clock.copy_(clock)
        view.eviction_hand.copy_(hand)
        self._activate(view, ids, hot, False)

    def _activate(self, view, ids, hot, fresh):
        s = view.shape
        self.ids, self.hot = ids, hot
        self.mask.zero_()
        self.loc.zero_()
        view.group_to_slot.fill_(-1)
        view.wanted.zero_()
        view.wanted_count.zero_()
        view.available_slots = hot * s.slots_per_block
        self._index(view, ids, hot, ids.numel(), fresh)

    def warmup(self, view):
        # Empty loans mask every load and store. Use the int32 locator as
        # the unused ID pointer. Counts do not specialize either kernel.
        for fresh in (True, False):
            self._index(view, self.loc, 0, 0, fresh)

    def _index(self, view, ids, hot, total, fresh):
        s = view.shape
        count = hot * s.slots_per_block
        _bind[(max(1, triton.cdiv(total, 256)),)](
            ids, self.mask, self.loc, hot, total, 256
        )
        _visit_loan[(max(1, triton.cdiv(count, 256)), s.num_layers)](
            ids,
            self.loc,
            view.group_to_slot,
            view.slot_owner,
            view.age,
            s.hot_slots,
            view.group_to_slot.shape[1],
            count,
            s.slots_per_block,
            s.groups_per_block,
            fresh,
            256,
        )
