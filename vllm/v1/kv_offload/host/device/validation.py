# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared allocation and address bounds for Host KV buffers."""

import math


class UnsupportedHostKVConfig(ValueError):
    """Valid dimensions exceed the store's capacity or address limits."""


class HostKVResourceError(RuntimeError):
    """Allocation or UVA initialization failed for an admitted configuration."""


def _check_product(name: str, *sizes: int, limit: int = 2**31 - 1) -> None:
    if math.prod(sizes) > limit:
        raise UnsupportedHostKVConfig(f"{name} exceeds the supported limit {limit}")
