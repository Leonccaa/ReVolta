# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared allocation and address bounds for Host KV buffers."""

import math

import torch


class UnsupportedHostKVConfig(ValueError):
    """Valid dimensions exceed the store's capacity or address limits."""


class HostKVResourceError(RuntimeError):
    """Allocation or UVA initialization failed for an admitted configuration."""


def _check_product(name: str, *sizes: int, limit: int = 2**31 - 1) -> None:
    if math.prod(sizes) > limit:
        raise UnsupportedHostKVConfig(f"{name} exceeds the supported limit {limit}")


def _check_storage(tensor: torch.Tensor, *, index_limit: int = 2**63 - 1) -> None:
    # Check bytes as well as element offsets before any pointer arithmetic.
    extent = 1 + sum((n - 1) * abs(s) for n, s in zip(tensor.shape, tensor.stride()))
    _check_product("strided tensor elements", extent, limit=index_limit)
    _check_product(
        "strided tensor bytes", extent, tensor.element_size(), limit=2**63 - 1
    )
