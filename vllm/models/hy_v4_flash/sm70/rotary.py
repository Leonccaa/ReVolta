# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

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
