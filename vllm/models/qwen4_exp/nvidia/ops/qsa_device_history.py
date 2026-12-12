# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM70 QSA readers for replicated draft and sharded target KV."""

import importlib

import torch

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.worker.workspace import current_workspace_manager

logger = init_logger(__name__)

MAX_ROWS = 20
H6_MAX_ROWS = 64
MAX_SELECTION_WIDTH = 4096


def load_qsa_device_history() -> None:
    importlib.import_module("vllm._sm70_qsa_device_C")
    _ = torch.ops.vllm_sm70_qsa_device.run_paged_dcp
    logger.info_once("SM70 QSA device history enabled for eligible DCP2 decode.")


def load_qsa_paged_fp16_h6() -> None:
    importlib.import_module("vllm._sm70_qsa_device_C")
    _ = torch.ops.vllm_sm70_qsa_device.run


def load_qsa_paged_h6(kv_cache_dtype: str) -> None:
    importlib.import_module("vllm._sm70_qsa_indexer_C")
    ops = torch.ops.vllm_sm70_qsa_indexer
    _ = ops.paged_int8_h6 if kv_cache_dtype == "int8" else ops.paged_fp16_h6


def qsa_device_history_workspace(rows: int, width: int) -> list[torch.Tensor]:
    # The two H6 passes run on one stream and reuse the same split workspace.
    splits = rows * 6 * cdiv(width, 64)
    return current_workspace_manager().get_simultaneous(
        ((splits, 256), torch.float32), ((splits, 2), torch.float32)
    )


def try_qsa_paged_fp16_h6(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    scales: torch.Tensor,
    indices: torch.Tensor,
    table: torch.Tensor,
    requests: torch.Tensor,
    positions: torch.Tensor,
    lengths: torch.Tensor,
    out: torch.Tensor,
    gate: torch.Tensor | None,
) -> bool:
    if not (
        0 < q.shape[0] <= H6_MAX_ROWS
        and 0 < indices.shape[1] <= MAX_SELECTION_WIDTH
        and kv_cache.is_contiguous()
    ):
        return False
    partial, state = qsa_device_history_workspace(q.shape[0], indices.shape[1])
    torch.ops.vllm_sm70_qsa_device.run(
        q,
        kv_cache,
        scales,
        indices,
        table,
        requests,
        positions,
        lengths,
        out,
        gate.view_as(q) if gate is not None else None,
        partial,
        state,
    )
    logger.info_once(
        "Using SM70 native FP16 H6 MTP QSA reader (rows=%d, page=%d, width=%d).",
        q.shape[0],
        kv_cache.size(2),
        indices.shape[1],
    )
    return True


def try_qsa_paged_h6(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    table: torch.Tensor,
    requests: torch.Tensor,
    positions: torch.Tensor | None,
    lengths: torch.Tensor | None,
    out: torch.Tensor,
    gate: torch.Tensor | None,
    *,
    k_scale_cache: torch.Tensor | None = None,
    v_scale_cache: torch.Tensor | None = None,
) -> bool:
    rows, width = indices.shape
    if not (rows > 0 and 0 < width <= MAX_SELECTION_WIDTH):
        return False
    partial, state = qsa_device_history_workspace(min(rows, H6_MAX_ROWS), width)
    ops = torch.ops.vllm_sm70_qsa_indexer
    kv: tuple[torch.Tensor | None, ...]
    if k.dtype == torch.int8:
        op = ops.paged_int8_h6
        kv = (k, v, k_scale_cache, v_scale_cache)
    else:
        op = ops.paged_fp16_h6
        kv = (k, v)
    gate = gate.view_as(q) if gate is not None else None
    if rows <= H6_MAX_ROWS:
        op(
            q,
            *kv,
            indices,
            table,
            requests,
            positions,
            lengths,
            out,
            gate,
            partial,
            state,
        )
    else:
        for start in range(0, rows, H6_MAX_ROWS):
            batch = slice(start, start + H6_MAX_ROWS)
            # Lengths and the block table are request-indexed, shared by all cuts.
            op(
                q[batch],
                *kv,
                indices[batch],
                table,
                requests[batch],
                positions[batch] if positions is not None else None,
                lengths,
                out[batch],
                gate[batch] if gate is not None else None,
                partial,
                state,
            )
    logger.info_once(
        "Using SM70 native paged H6 QSA reader (%s, rows=%d, page=%d, width=%d).",
        k.dtype,
        rows,
        k.size(1),
        width,
    )
    return True


def qsa_device_history(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    table: torch.Tensor,
    requests: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    k_scale: float,
    v_scale: float,
) -> None:
    partial, state = qsa_device_history_workspace(q.shape[0], indices.shape[1])
    torch.ops.vllm_sm70_qsa_device.run_paged_dcp(
        q, k, v, indices, table, requests, k_scale, v_scale, out, lse, partial, state
    )
