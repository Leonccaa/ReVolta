# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Loader for the SM70 native prefill extension."""

import importlib
from functools import cache

import torch


@cache
def has_sm70_flashnext_prefill_ops() -> bool:
    try:
        importlib.import_module("vllm._sm70_flashnext_prefill_C")
    except ImportError:
        return False

    return True


def has_sm70_hc_prefill_peer_ops() -> bool:
    return has_sm70_flashnext_prefill_ops() and hasattr(
        torch.ops.vllm_sm70_fn_prefill, "hc_p2p_reduce_combine_norm"
    )
