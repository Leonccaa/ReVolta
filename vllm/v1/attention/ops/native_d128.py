# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Causal prefill at head size 128 on the optional 1CatRT kernel."""

import torch

from vllm._sm70_ops import onecat_sm70


def prefill_d128(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    metadata,
    request: int,
    *,
    window: tuple[int, int],
    scale: float,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Attend one request's new rows, or return None if the kernel can't.

    Heads have 128 channels, and the caller has checked that the mask is causal.
    The KV pages are FP16, or INT8 with one FP32 scale per token and head, and
    already hold the new rows.
    """
    if (
        q.size(0) <= 8
        or k_cache.size(1).bit_count() != 1
        or not k_cache[0].is_contiguous()  # HND pages
        or not (k_cache.dtype == torch.float16 or k_scales is not None)
        or torch.cuda.is_current_stream_capturing()
        or (native := onecat_sm70(q.get_device())) is None
    ):
        return None
    return native.prefill_d128(
        q.contiguous(),
        k_cache,
        v_cache,
        k_scales,
        v_scales,
        metadata.block_table[request],
        metadata.seq_lens[request : request + 1],
        int(metadata.seq_lens_cpu[request]),
        window[0] + 1,
        scale,
    )
