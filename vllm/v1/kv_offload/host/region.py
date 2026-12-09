# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Logical host-page ABI, independent of padded GPU index allocations."""

import os
from dataclasses import dataclass, replace
from pathlib import Path
from shlex import quote

from vllm.logger import init_logger
from vllm.v1.attention.kv_cache_view import align_up
from vllm.v1.kv_cache_interface import KVCacheConfig, UniformTypeKVCacheSpecs
from vllm.v1.kv_offload.cpu.shared_offload_region import (
    SharedOffloadRegion,
    shared_offload_path,
)

logger = init_logger(__name__)


def host_worker_page_bytes(main_and_index_bytes: int, component_bytes: int) -> int:
    # Each rank starts with main K/V, whose planar views require 16-byte
    # alignment. Pad the frame tail, not the logical index payloads.
    return align_up(max(main_and_index_bytes, component_bytes), 16)


@dataclass(frozen=True)
class HostRegionLayout:
    instance_id: str
    num_pages: int
    num_workers: int
    main_bytes: int
    """Physical K/V bytes per MAIN slot, including any extra MTP copies."""
    index_bytes: tuple[int, ...]
    """Logical seal member sizes, one per view on each worker."""
    component_bytes: int = 0
    replicas: int = 1
    private_main_layers: tuple[int, ...] = ()
    private_index_members: tuple[int, ...] = ()

    @property
    def worker_bytes(self) -> int:
        return host_worker_page_bytes(
            self.main_bytes
            + sum(self.index_bytes)
            + (self.replicas - 1)
            * sum(self.index_bytes[i] for i in self.private_index_members),
            self.component_bytes,
        )

    @property
    def row_bytes(self) -> int:
        """Bytes per page ID (one half row in the replicated MAIN layout)."""
        return self.num_workers * self.worker_bytes // self.replicas

    def open(self, rank: int | None) -> SharedOffloadRegion:
        return SharedOffloadRegion(
            f"host_v2_{self.instance_id}",
            self.num_pages * self.row_bytes,
            self.num_pages,
            rank,
            self.num_workers,
            self.worker_bytes,
            scheduler_only_unlink=True,
            replicas=self.replicas,
        )


class HostRegionOwner:
    """Create the named backing before workers start initializing KV."""

    def __init__(self, layout: HostRegionLayout):
        self.mmap_path = shared_offload_path(f"host_v2_{layout.instance_id}")
        self.total_size_bytes = layout.num_pages * layout.row_bytes
        fd = os.open(self.mmap_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        try:
            try:
                os.ftruncate(fd, self.total_size_bytes)
            finally:
                os.close(fd)
            logger.info(
                "Created mmap file %s (%.2f GB)",
                self.mmap_path,
                self.total_size_bytes / 1e9,
            )
        except BaseException:
            self.cleanup()
            raise

    def cleanup(self) -> None:
        try:
            Path(self.mmap_path).unlink(missing_ok=True)
        except OSError:
            logger.exception(
                "Failed to unlink Host KV backing %s (configured size %d bytes). "
                "After confirming the worker processes have exited, run: rm -f %s",
                self.mmap_path,
                self.total_size_bytes,
                quote(self.mmap_path),
            )


def host_region_layout(config: KVCacheConfig, instance_id: str) -> HostRegionLayout:
    cached = getattr(config, "_host_region_layout", None)
    if isinstance(cached, HostRegionLayout):
        return replace(cached, instance_id=instance_id)
    plan = config.long_context_plan
    assert plan is not None and config.host_kv_layers
    # Only main-group logical index members belong in the seal payload. Ring
    # aliases share their allocation, but are never host history pages.
    names = set(config.host_kv_layers)
    groups = [g for g in config.kv_cache_groups if names.intersection(g.layer_names)]
    if len(groups) != 1:
        raise ValueError("Host pages require one main KV group")
    group = groups[0]
    spec = group.kv_cache_spec
    index_names = [name for name in group.layer_names if name not in names]
    sizes = tuple(
        (
            spec.kv_cache_specs[name]
            if isinstance(spec, UniformTypeKVCacheSpecs)
            else spec
        ).page_size_bytes
        for name in index_names
    )
    replicas = plan.geometry.host_kv_replicas
    private_main_layers: tuple[int, ...] = ()
    private_index_members: tuple[int, ...] = ()
    main_bytes = config.host_kv_page_size_bytes
    if replicas > 1:
        from vllm.models.qwen4_exp.common.qsa_cache import is_mtp_draft_prefix

        private_main_layers = tuple(
            i
            for i, name in enumerate(config.host_kv_layers)
            if is_mtp_draft_prefix(name)
        )
        private_index_members = tuple(
            i for i, name in enumerate(index_names) if is_mtp_draft_prefix(name)
        )
        if private_main_layers:
            # All layers bound by one HostHistoryStore have the same geometry.
            main_bytes += (
                (replicas - 1) * len(private_main_layers) * (main_bytes // len(names))
            )
    layout = HostRegionLayout(
        instance_id,
        0,
        plan.geometry.num_workers,
        main_bytes,
        sizes,
        plan.geometry.host_component_bytes_per_block,
        replicas,
        private_main_layers,
        private_index_members,
    )
    num_pages = plan.host_pool_bytes // layout.row_bytes
    if num_pages < 2:
        raise ValueError("Host pool needs ZERO_PAGE and at least one data page")
    return replace(layout, num_pages=num_pages)
