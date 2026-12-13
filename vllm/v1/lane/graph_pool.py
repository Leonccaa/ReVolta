# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Graph scratch space for two serial prefill streams on one GPU."""

import ctypes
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
    full: torch.cuda.Stream, restricted: torch.cuda.Stream, size: int
) -> torch.cuda.MemPool:
    """Seed the allocator's two stream caches with distinct virtual mappings.

    Both seeds stay live until the second mapping exists. Once freed, the
    cache can split each block independently during graph capture. Other
    allocations, including spill beyond the seed, get private backing.
    """
    import vllm.cumem_allocator as cumem_allocator

    path = cumem_allocator.__file__
    pool = torch.cuda.MemPool(_allocator(path).allocator())
    alias = ctypes.CDLL(path).lane_graph_alias
    alias.argtypes = [ctypes.c_void_p]
    alias.restype = None
    with torch.cuda.use_mem_pool(pool):
        with torch.cuda.stream(full):
            first = torch.empty(size, device=full.device, dtype=torch.uint8)
        with torch.cuda.stream(restricted):
            alias(first.data_ptr())
            try:
                second = torch.empty(size, device=restricted.device, dtype=torch.uint8)
            finally:
                alias(None)
        del first, second
    return pool


def pool_has_live_blocks(pool: torch.cuda.MemPool) -> bool:
    """A captured value held across chunks would be clobbered by the other tier."""
    return any(
        segment["active_size"]
        for segment in torch.cuda.memory_snapshot()
        if tuple(segment["segment_pool_id"]) == pool.id
    )
