# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Diagnostic hashes of encoded K/V before either host writer."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from vllm.models.qwen4_exp.common.qsa_cache import is_mtp_draft_prefix
from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from .history import HostHistoryShape


@triton.jit
def _mix(value):
    # SplitMix64 finalizer. Position tags distinguish each element and plane.
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9
    value = (value ^ (value >> 27)) * 0x94D049BB133111EB
    return value ^ (value >> 31)


@triton.jit
def _hash_encoded_rows(
    K,
    V,
    KS,
    VS,
    Slots,
    PageOf,
    Active,
    Count,
    Records,
    Capacity,
    KS0: tl.constexpr,
    KS1: tl.constexpr,
    VS0: tl.constexpr,
    VS1: tl.constexpr,
    KSS0: tl.constexpr,
    KSS1: tl.constexpr,
    VSS0: tl.constexpr,
    VSS1: tl.constexpr,
    PAGE_TOKENS: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
    ITEM_BYTES: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(Slots + row)
    # The same kernel is captured for graphs. Exclude startup profiling and
    # capture warmups until a real scheduler step starts.
    if (slot >= 0) & (tl.load(Active) != 0):
        page = tl.load(PageOf + slot // PAGE_TOKENS)
        if page > 0:
            x = tl.arange(0, B)
            payload = x < H * D
            k = tl.load(K + row * KS0 + (x // D) * KS1 + x % D, payload, 0)
            v = tl.load(V + row * VS0 + (x // D) * VS1 + x % D, payload, 0)
            if ITEM_BYTES == 1:
                k_bits = k.to(tl.uint8, bitcast=True).to(tl.uint64)
                v_bits = v.to(tl.uint8, bitcast=True).to(tl.uint64)
            else:
                k_bits = k.to(tl.uint16, bitcast=True).to(tl.uint64)
                v_bits = v.to(tl.uint16, bitcast=True).to(tl.uint64)
            tag = x.to(tl.uint64) << 32
            words = _mix(tag | (v_bits << 16) | k_bits)
            digest = tl.xor_sum(tl.where(payload, words, 0), 0)
            if KS is not None:
                ks = tl.load(KS + row * KSS0 + x * KSS1, x < H, 0)
                vs = tl.load(VS + row * VSS0 + x * VSS1, x < H, 0)
                kt = (x + H * D).to(tl.uint64) << 32
                vt = (x + H * D + H).to(tl.uint64) << 32
                kw = _mix(kt | ks.to(tl.uint32, bitcast=True).to(tl.uint64))
                vw = _mix(vt | vs.to(tl.uint32, bitcast=True).to(tl.uint64))
                digest ^= tl.xor_sum(tl.where(x < H, kw ^ vw, 0), 0)
            entry = tl.atomic_add(Count, 1, sem="relaxed").to(tl.int64)
            # Each window fits its own buffer. Count any excess without
            # writing beyond the records.
            if entry < Capacity:
                tl.store(Records + entry * 3, page)
                tl.store(Records + entry * 3 + 1, slot % PAGE_TOKENS)
                tl.store(Records + entry * 3 + 2, digest.to(tl.int64, bitcast=True))


class ReplicaWriteDebug:
    """Fixed device buffers survive target and draft graph replay."""

    def __init__(
        self,
        shape: HostHistoryShape,
        layer_names: Sequence[str],
        device: torch.device,
        draft_steps: int,
    ) -> None:
        self.shape = shape
        self.names = tuple(layer_names)
        self.dropped = 0
        self.active = torch.zeros((), dtype=torch.int32, device=device)
        self.counts = torch.zeros(len(self.names), dtype=torch.int32, device=device)
        # Each layer writes at most one prefill/verification batch. Each
        # additional MTP decode pass writes at most one row per request.
        draft_rows = max(draft_steps - 1, 0) * shape.max_requests
        self.records = [
            torch.empty(
                (
                    shape.max_write_rows
                    + (draft_rows if is_mtp_draft_prefix(name) else 0),
                    3,
                ),
                dtype=torch.int64,
                device=device,
            )
            for name in self.names
        ]

    def begin_step(self) -> None:
        self.counts.zero_()
        self.active.fill_(1)

    def record(
        self,
        layer_index: int,
        key: torch.Tensor,
        value: torch.Tensor,
        key_scale: torch.Tensor | None,
        value_scale: torch.Tensor | None,
        slots: torch.Tensor,
        page_of: torch.Tensor,
    ) -> None:
        s = self.shape
        _hash_encoded_rows[(slots.numel(),)](
            key, value, key_scale, value_scale, slots, page_of,
            self.active, self.counts[layer_index:], self.records[layer_index],
            self.records[layer_index].shape[0],
            key.stride(0), key.stride(1), value.stride(0), value.stride(1),
            *(key_scale.stride() if key_scale is not None else (0, 0)),
            *(value_scale.stride() if value_scale is not None else (0, 0)),
            s.kernel_blocks_per_block * s.kernel_block_tokens,
            s.kv_heads, s.head_dim, triton.next_power_of_2(s.kv_heads * s.head_dim),
            s.dtype.itemsize,
        )  # fmt: skip

    def finish_step(self) -> dict[tuple[str, int, int], list[int]]:
        self.active.zero_()
        counts = self.counts.tolist()
        self.dropped = 0
        hashes: dict[tuple[str, int, int], list[int]] = defaultdict(list)
        for name, records, count in zip(self.names, self.records, counts):
            if count:
                retained = min(count, len(records))
                self.dropped += count - retained
                for page, row, digest in records[:retained].tolist():
                    hashes[name, page, row].append(digest)
        return dict(hashes)
