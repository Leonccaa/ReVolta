# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.rotary_embedding.mrope import apply_interleaved_rope

MROPE_SECTION = [12, 10, 10]


def rotary_phases(
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    angles = positions.float().unsqueeze(-1) * inv_freq
    if positions.ndim == 2:
        angles = apply_interleaved_rope(angles, MROPE_SECTION)
    return angles.cos(), angles.sin()


class DecodeRotaryRows:
    """Fixed-address cos/sin rows for vLLM's one-dimensional rotary operator."""

    def __init__(self, row_ids: torch.Tensor, rope_dim: int) -> None:
        self.row_ids = row_ids
        self.cache = torch.empty(
            (row_ids.numel(), rope_dim), dtype=torch.float32, device=row_ids.device
        )

    def prepare(self, positions: torch.Tensor, inv_freq: torch.Tensor) -> None:
        cos, sin = rotary_phases(positions, inv_freq)
        torch.cat((cos, sin), dim=-1, out=self.cache[: positions.shape[-1]])

    def apply_(self, query: torch.Tensor, key: torch.Tensor | None = None) -> None:
        ops.rotary_embedding(
            self.row_ids[: query.shape[0]],
            query,
            key,
            query.shape[-1],
            self.cache,
            False,
        )


def apply_rotary(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Interleaved even/odd rotation using the supplied phases."""
    even, odd = x.float()[..., 0::2], x.float()[..., 1::2]
    return (
        torch.stack((even * cos - odd * sin, odd * cos + even * sin), -1)
        .flatten(-2)
        .to(x.dtype)
    )
