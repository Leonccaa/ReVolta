# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gather compact vocabulary candidates with one lossless TP message."""

import torch

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tp_group,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton


@triton.jit
def _pack_f32_stacked(
    values,
    ids,
    stacked,
    ROWS,
    LOCAL_K,
    TP_SIZE: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    per_rank = ROWS * LOCAL_K
    total = TP_SIZE * per_rank
    mask = idx < total
    r = idx // per_rank
    local_idx = idx - r * per_rank
    is_self = r == RANK
    val = tl.load(values + local_idx, mask=mask & is_self, other=0.0).to(tl.float32)
    tok = tl.load(ids + local_idx, mask=mask & is_self, other=0).to(tl.float32)
    # Output layout: [ROWS, TP_SIZE, LOCAL_K, 2] so rank-major gather dim is -1
    row = local_idx // LOCAL_K
    k = local_idx - row * LOCAL_K
    out_pair = (row * TP_SIZE + r) * LOCAL_K + k
    tl.store(stacked + out_pair * 2, tl.where(is_self, val, 0.0), mask=mask)
    tl.store(stacked + out_pair * 2 + 1, tl.where(is_self, tok, 0.0), mask=mask)


@triton.jit
def _unpack_f32_stacked(
    stacked,
    values,
    ids,
    COUNT,
    HALF: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < COUNT
    val = tl.load(stacked + idx * 2, mask=mask, other=0.0)
    tok = tl.load(stacked + idx * 2 + 1, mask=mask, other=0.0)
    out_val = val.to(tl.float16) if HALF else val
    tl.store(values + idx, out_val, mask=mask)
    tl.store(ids + idx, tok.to(tl.int64), mask=mask)


def _try_custom_ar_topk_gather(
    values: torch.Tensor,
    ids: torch.Tensor,
    *,
    vocab_size: int,
    tp_size: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Gather tiny top-k pairs via CustomAllReduce.

    Token IDs up to 2^24 - 1 are exactly representable in FP32.
    """
    if (
        not values.is_cuda
        or not current_platform.is_device_capability(70, device_id=values.device.index)
        or tp_size not in (2, 4)
        or values.ndim != 2
        or not 1 <= values.shape[0] <= 64
        or not 1 <= values.shape[1] <= 128
        or values.dtype not in (torch.float16, torch.float32)
        or ids.shape != values.shape
        or ids.dtype != torch.int64
        or not values.is_contiguous()
        or not ids.is_contiguous()
        or ids.device != values.device
        or not 0 < vocab_size < (1 << 24)
    ):
        return None
    tp_group = get_tp_group()
    comm = getattr(tp_group, "device_communicator", None)
    ca = getattr(comm, "ca_comm", None)
    # On PCIe the small push all-gather already carries the values; the
    # pull kernel behind this message only pays off over direct links.
    if ca is None or ca.disabled or ca.sm70_pcie_switch:
        return None
    rows, local_k = values.shape
    stacked = torch.empty(
        (rows, tp_size * local_k * 2), dtype=torch.float32, device=values.device
    )
    if not ca.should_custom_ar(stacked):
        return None
    rank = get_tensor_model_parallel_rank()
    total_pairs = rows * tp_size * local_k
    _pack_f32_stacked[(triton.cdiv(total_pairs, 256),)](
        values, ids, stacked, rows, local_k, tp_size, rank, 256
    )
    reduced = ca.custom_all_reduce(stacked)
    if reduced is None:
        return None
    result_values = torch.empty(
        (rows, local_k * tp_size), dtype=values.dtype, device=values.device
    )
    result_ids = torch.empty_like(result_values, dtype=torch.int64)
    _unpack_f32_stacked[(triton.cdiv(total_pairs, 256),)](
        reduced,
        result_values,
        result_ids,
        total_pairs,
        values.dtype == torch.float16,
        256,
    )
    return result_values, result_ids
