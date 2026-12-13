# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Graph scratch space for serial prefill streams on one GPU."""

import ctypes
from collections.abc import Sequence
from functools import cache

import torch


@cache
def _allocator(path: str) -> torch.cuda.memory.CUDAPluggableAllocator:
    # MemPool borrows the allocator. Keep its callbacks alive through graph
    # and pool destruction. Only the stateless allocator is process-wide.
    return torch.cuda.memory.CUDAPluggableAllocator(
        path, "lane_graph_alloc", "lane_graph_free"
    )


def shared_graph_pool(
    streams: Sequence[torch.cuda.Stream], size: int
) -> torch.cuda.MemPool:
    """Seed each stream cache with its own mapping of the same physical pages.

    Hold the original until all aliases exist. The cache splits each mapping
    independently. Spill beyond the seed gets private backing.
    """
    import vllm.cumem_allocator as cumem_allocator

    path = cumem_allocator.__file__
    pool = torch.cuda.MemPool(_allocator(path).allocator())
    alias = ctypes.CDLL(path).lane_graph_alias
    alias.argtypes = [ctypes.c_void_p]
    alias.restype = None
    with torch.cuda.use_mem_pool(pool):
        with torch.cuda.stream(streams[0]):
            first = torch.empty(size, device=streams[0].device, dtype=torch.uint8)
        for stream in streams[1:]:
            with torch.cuda.stream(stream):
                alias(first.data_ptr())
                torch.empty(size, device=stream.device, dtype=torch.uint8)
        del first
    return pool
