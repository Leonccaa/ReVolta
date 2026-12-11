# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib

import torch

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.worker.workspace import current_workspace_manager

logger = init_logger(__name__)

H12_MAX_ROWS = 64
H12_MAX_WIDTH = 4096


def _paged_op(kv_dtype: str, heads: int):
    ops = torch.ops.vllm_sm70_qsa_indexer
    dtype = "int8" if kv_dtype == "int8" else "fp16"
    return getattr(ops, f"paged_{dtype}_h{heads}")


def load_qsa_paged_h12(kv_dtype: str, heads: int = 12) -> None:
    importlib.import_module("vllm._sm70_qsa_indexer_C")
    _paged_op(kv_dtype, heads)
    logger.info_once(
        "SM70 QSA paged %s H%d enabled for eligible DCP2 decode.",
        "INT8" if kv_dtype == "int8" else "FP16",
        heads,
    )


def qsa_paged_h12_workspace(
    rows: int, width: int, heads: int = 12
) -> list[torch.Tensor]:
    splits = cdiv(width, 64)
    return current_workspace_manager().get_simultaneous(
        ((rows, heads, splits, 256), torch.float32),
        ((rows, heads, splits, 2), torch.float32),
    )


def qsa_paged_h12(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    table: torch.Tensor,
    requests: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    *,
    k_scale_cache: torch.Tensor | None = None,
    v_scale_cache: torch.Tensor | None = None,
) -> None:
    rows, heads, _ = q.shape
    partial, state = qsa_paged_h12_workspace(rows, indices.shape[1], heads)
    if k_scale_cache is None:
        _paged_op("fp16", heads)(
            q, k, v, indices, table, requests, out, lse, partial, state
        )
    else:
        _paged_op("int8", heads)(
            q,
            k,
            v,
            k_scale_cache,
            v_scale_cache,
            indices,
            table,
            requests,
            out,
            lse,
            partial,
            state,
        )
