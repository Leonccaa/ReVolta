# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rank-local Host KV contract shared by admission, workers and pass planning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import torch

    from vllm.v1.kv_cache_interface import AttentionSpec


@dataclass(frozen=True)
class HotSlotLayout:
    """One hot slot holds group_tokens local tokens for one layer."""

    kind: Literal["qsa", "mla"]
    group_tokens: int
    row_groups: int

    @classmethod
    def qsa(cls, ratio: int, budget: int) -> HotSlotLayout:
        if ratio != 4 or budget % 4 or not 4 <= budget <= 2048:
            raise ValueError(
                "long-context hot slots require four-token QSA groups and "
                "1..512 selections"
            )
        # Include the open (uncompressed) group.
        return cls("qsa", ratio, budget // ratio + 1)

    @classmethod
    def mla(cls, ratio: int, group_topk: int, dcp: int) -> HotSlotLayout:
        if ratio % dcp:
            raise ValueError(
                f"Hy4 long-context KV needs the compress ratio {ratio} "
                f"to be a multiple of the DCP size {dcp}."
            )
        # MLA already includes the newest group in top-k.
        return cls("mla", ratio // dcp, group_topk)

    @property
    def planes(self) -> int:
        return 1 if self.kind == "mla" else 2

    @property
    def selection_width(self) -> int:
        width = self.row_groups * self.group_tokens
        return width if self.kind == "mla" else width - 1

    @property
    def tail_groups(self) -> int:
        # Pin 32 local tokens and allow an unaligned group boundary.
        return -(-32 // self.group_tokens) + 1

    def payload(self, spec: AttentionSpec) -> HostKVPayload:
        """Resolve physical copy units without changing logical attention dimensions."""
        import torch

        from vllm.utils.torch_utils import nvfp4_kv_cache_full_dim
        from vllm.v1.kv_cache_interface import MLAAttentionSpec

        if isinstance(spec, MLAAttentionSpec) != (self.kind == "mla"):
            raise RuntimeError("Host KV attention layout differs from the plan")
        if self.kind == "mla":
            return HostKVPayload(
                1, spec.page_size_bytes // spec.storage_block_size, torch.uint8, "auto"
            )
        dim = spec.head_size
        if spec.kv_quant_mode.is_nvfp4:
            dim = nvfp4_kv_cache_full_dim(dim)
        return HostKVPayload(
            spec.num_kv_heads, dim, spec.dtype, spec.layout_cache_dtype("auto")
        )


@dataclass(frozen=True)
class HostKVPayload:
    kv_heads: int
    head_dim: int
    dtype: torch.dtype
    layout_cache_dtype: str


# Convenience defaults for standalone QSA stores. Engine paths pass their layout.
DEFAULT_QSA = HotSlotLayout.qsa(4, 2048)
