# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Common Qwen4Exp PLE helpers."""

import math
import os
import sys
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

import vllm.envs as envs
from vllm.distributed.utils import get_layers_outside_first_pp_rank
from vllm.logger import init_logger
from vllm.utils.cpu_resource_utils import parse_id_list
from vllm.utils.mem_utils import format_gib

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


# Checkpoint tensors of the PLE table: ``...ngram_embedding.shard_<i>.weight``.
PLE_SHARD_PREFIX = "ngram_embedding.shard_"


def is_ple_checkpoint_shard(name: str) -> bool:
    """Whether a checkpoint tensor is a shard of the PLE embedding table.

    The ranks read only their rows of these shards and the disk tier serves
    the rest from the mapped checkpoint, so they must stay memory-mapped
    under direct I/O (see map_checkpoint_weight of the models).
    """
    return f".{PLE_SHARD_PREFIX}" in name or name.startswith(PLE_SHARD_PREFIX)


def check_ple_layers_on_first_pp_rank(text_config: Any, pp_size: int) -> None:
    """Refuse a pipeline split that puts a PLE layer beyond the first rank.

    The n-gram context and ``query_start_loc`` a PLE layer consumes are only
    prepared on the first pipeline rank, and later ranks receive no input ids
    at all. ``ple_layer_ids`` are 1-based: id ``L`` attaches the PLE module to
    decoder layer ``L - 1`` (see ``Qwen4ExpDecoderLayer``), so that is the
    index the partition has to keep on rank 0.
    """
    if pp_size <= 1:
        return
    ple_decoder_layers = [int(layer_id) - 1 for layer_id in text_config.ple_layer_ids]
    misplaced, first_rank_end = get_layers_outside_first_pp_rank(
        ple_decoder_layers, int(text_config.num_hidden_layers), pp_size
    )
    if misplaced:
        raise RuntimeError(
            "N-gram PLE embedding requires every PLE layer on the first pipeline "
            f"rank, which holds decoder layers 0..{first_rank_end - 1}, but the "
            f"PLE modules of decoder layers {misplaced} fall on a later stage. "
            "Either run with pipeline_parallel_size=1 or move the split with "
            "VLLM_PP_LAYER_PARTITION so those layers stay on rank 0."
        )


@dataclass(frozen=True)
class PLEShardOverlap:
    """Source and destination slices for one checkpoint embedding shard."""

    source_start: int
    destination_start: int
    row_count: int


def compute_ple_shard_overlap(
    *,
    checkpoint_start: int,
    checkpoint_rows: int,
    tp_start: int,
    tp_end: int,
) -> PLEShardOverlap | None:
    """Compute the overlap of a checkpoint shard and one TP vocabulary range."""

    if checkpoint_start < 0 or checkpoint_rows < 0:
        raise ValueError("checkpoint shard bounds must be non-negative")
    if tp_start < 0 or tp_end < tp_start:
        raise ValueError("invalid TP vocabulary range")
    checkpoint_end = checkpoint_start + checkpoint_rows
    overlap_start = max(checkpoint_start, tp_start)
    overlap_end = min(checkpoint_end, tp_end)
    if overlap_start >= overlap_end:
        return None
    return PLEShardOverlap(
        source_start=overlap_start - checkpoint_start,
        destination_start=overlap_start - tp_start,
        row_count=overlap_end - overlap_start,
    )


@dataclass
class PLECheckpointCoverage:
    """Checkpoint row intervals, not a sum that duplicate shards can inflate."""

    intervals: list[tuple[int, int]] = field(default_factory=list)
    scale_loaded: bool = False

    def record(self, start: int, end: int) -> None:
        self.intervals.append((start, end))

    def validate(self, start: int, end: int) -> None:
        cursor = start
        for lo, hi in sorted(self.intervals):
            if lo > cursor:
                break
            cursor = max(cursor, hi)
            if cursor >= end:
                break
        if cursor < end:
            raise RuntimeError(
                "FP8 PLE checkpoint has incomplete row coverage: "
                f"missing rows starting at {cursor} in [{start}, {end})."
            )
        if not self.scale_loaded:
            raise RuntimeError("FP8 PLE weight_scale was not loaded from checkpoint.")


def copy_ple_embedding_shard_(
    destination: torch.Tensor,
    loaded_weight: torch.Tensor,
    *,
    checkpoint_start: int,
    tp_start: int,
    tp_end: int,
) -> int:
    """Copy the overlapping rows of a PLE checkpoint shard into a TP table."""

    if destination.ndim == 0 or loaded_weight.ndim != destination.ndim:
        raise ValueError("destination and loaded weight must have matching ranks")
    if destination.shape[1:] != loaded_weight.shape[1:]:
        raise ValueError(
            "embedding shard dimensions do not match: "
            f"{tuple(destination.shape[1:])} != {tuple(loaded_weight.shape[1:])}"
        )
    if destination.shape[0] < tp_end - tp_start:
        raise ValueError("destination does not cover the requested TP range")
    overlap = compute_ple_shard_overlap(
        checkpoint_start=checkpoint_start,
        checkpoint_rows=loaded_weight.shape[0],
        tp_start=tp_start,
        tp_end=tp_end,
    )
    if overlap is None:
        return 0
    source = loaded_weight.narrow(0, overlap.source_start, overlap.row_count)
    target = destination.narrow(0, overlap.destination_start, overlap.row_count)
    with torch.no_grad():
        # copy_ converts device and dtype itself. Staging through .to() would
        # leave a device-side copy of the slice cached by the allocator, one
        # checkpoint shard (0.37 GiB for Qwen3.8-Flash-Next) per card.
        target.copy_(source)
    return overlap.row_count


@dataclass(frozen=True)
class PLEPlacement:
    """How many PLE table rows live in each tier of one tensor-parallel rank.

    The tiers are consecutive ranges of the rank's rows: device memory first,
    then pinned host memory, then the disk tier the PLE offload worker reads
    from the mapped checkpoint.
    """

    vram_rows: int
    host_rows: int
    disk_rows: int

    @property
    def local_rows(self) -> int:
        """Rows the rank holds itself."""
        return self.vram_rows + self.host_rows

    @property
    def total_rows(self) -> int:
        return self.local_rows + self.disk_rows


def plan_ple_placement(
    *,
    total_rows: int,
    row_bytes: int,
    host_budget_bytes: int,
    vram_budget_bytes: int | None,
    disk_allowed: bool = False,
) -> PLEPlacement:
    """Split the PLE rows of one rank into device, host and disk tiers.

    The table is addressed by hashes, so every row is equally likely to be read
    and the split points carry no meaning beyond capacity -- so every tier is
    filled before the next, fastest first: the device up to its measured
    budget, then the pinned host share, and only then the disk tier, which is
    the mapped checkpoint and needs no budget. Without a device budget (no
    cascade) the host share is taken first and the device holds the rest
    unmeasured, as it always has. Rows are never dropped: a remainder with no
    tier left to hold it is an error.
    """

    if total_rows < 0 or row_bytes <= 0:
        raise ValueError("total_rows must be non-negative and row_bytes positive")
    if host_budget_bytes < 0:
        raise ValueError("host budget must be non-negative")
    if vram_budget_bytes is not None and vram_budget_bytes < 0:
        raise ValueError("device budget must be non-negative")
    if vram_budget_bytes is None:
        host_rows = min(total_rows, host_budget_bytes // row_bytes)
        vram_rows = total_rows - host_rows
    else:
        vram_rows = min(total_rows, vram_budget_bytes // row_bytes)
        host_rows = min(total_rows - vram_rows, host_budget_bytes // row_bytes)
    disk_rows = total_rows - host_rows - vram_rows
    if disk_rows and not disk_allowed:
        raise ValueError(
            f"The PLE table does not fit: {disk_rows} rows "
            f"({disk_rows * row_bytes} bytes) remain beyond the device and "
            "host tiers. Raise VLLM_QWEN4EXP_PLE_HOST_GIB, or set "
            "kernel_config.ple_disk_cascade to read the remainder from disk."
        )
    return PLEPlacement(vram_rows=vram_rows, host_rows=host_rows, disk_rows=disk_rows)


@dataclass(frozen=True)
class PLERemotePlacement:
    """Rows of one tensor-parallel rank that the PLE offload worker serves.

    ``tp_start`` and ``tp_end`` are the rank's vocabulary range as the
    checkpoint counts it, without padding. ``local_rows`` are the rows the
    rank keeps itself, counted from its first row (device tier followed by
    the pinned-host tier), so every rank-local id at or beyond it is read
    from the worker's output buffer, which the worker fills from the mapped
    checkpoint.
    """

    tp_start: int
    tp_end: int
    local_rows: int

    def __post_init__(self) -> None:
        if self.tp_start < 0 or self.tp_end < self.tp_start:
            raise ValueError("invalid TP vocabulary range")
        if self.local_rows < 0:
            raise ValueError("local_rows must be non-negative")

    @property
    def remote_rows(self) -> int:
        """Rows of this rank the worker has to serve."""
        return max(0, self.tp_end - self.tp_start - self.local_rows)


@dataclass(frozen=True)
class PLEDiskSegment:
    """Global row range ``[start, end)`` the worker reads from the checkpoint."""

    start: int
    end: int


def plan_ple_disk_segments(
    placements: Sequence[PLERemotePlacement],
) -> list[PLEDiskSegment]:
    """Row ranges the worker reads from the checkpoint, addressed by global id.

    Tensor-parallel ranks own disjoint vocabulary ranges, so the segments are
    disjoint and every row id falls into at most one of them.
    """

    ranges = sorted((placement.tp_start, placement.tp_end) for placement in placements)
    for (_, previous_end), (next_start, _) in pairwise(ranges):
        if next_start < previous_end:
            raise ValueError(f"tensor-parallel vocabulary ranges overlap: {ranges}")
    return [
        PLEDiskSegment(
            start=placement.tp_start + placement.local_rows, end=placement.tp_end
        )
        for placement in placements
        if placement.remote_rows
    ]


def ple_disk_mask(
    ids: torch.Tensor, segments: Sequence[PLEDiskSegment]
) -> torch.Tensor:
    """Which row ids the worker has to read from the mapped checkpoint."""

    mask = torch.zeros_like(ids, dtype=torch.bool)
    for segment in segments:
        mask |= (ids >= segment.start) & (ids < segment.end)
    return mask


def copy_ple_embedding_shard_tiers_(
    tiers: Sequence[tuple[int, torch.Tensor | None]],
    loaded_weight: torch.Tensor,
    *,
    checkpoint_start: int,
    tp_start: int,
    tp_end: int,
) -> int:
    """Copy one checkpoint shard into a table split across consecutive tiers.

    Each tier is a row count and the tensor holding those rows, or ``None``
    for rows another process holds. The tiers cover the TP-local range in
    order, so every tier is a plain sub-range of the same vocabulary interval
    and the single-target copy above handles each of them unchanged.
    """

    if tp_start < 0 or tp_end < tp_start:
        raise ValueError("invalid TP vocabulary range")
    if sum(rows for rows, _ in tiers) < tp_end - tp_start:
        raise ValueError("tiers do not cover the requested TP range")
    copied = 0
    tier_start = tp_start
    for rows, destination in tiers:
        # Storage includes vocabulary padding, while checkpoint TP bounds do
        # not. Padding can lie in any tier and must not reject a valid
        # checkpoint.
        tier_end = min(tp_end, tier_start + rows)
        if destination is not None and tier_start < tier_end:
            copied += copy_ple_embedding_shard_(
                destination,
                loaded_weight,
                checkpoint_start=checkpoint_start,
                tp_start=tier_start,
                tp_end=tier_end,
            )
        tier_start = tier_end
    return copied


def kv_cache_bytes_for_max_model_len(vllm_config: "VllmConfig") -> int:
    """Bytes this rank's KV cache needs to serve ``max_model_len``.

    Use the allocator's grouped layout so hybrid padding and shared pools are
    included before deciding how much of the PLE table can stay on device.

    The PLE table is placed while the model loads, but the worker settles the
    hybrid block size only after load_model(). Settle it here first: with the
    provisional block size the specs describe pages the allocator never uses,
    and CSA+linear models fail the cache geometry check outright. The call is
    idempotent, so the worker's later one changes nothing.
    """

    from vllm.config import get_layers_from_vllm_config
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
    from vllm.platforms import current_platform
    from vllm.v1.core.kv_cache_utils import (
        _max_memory_usage_bytes_from_groups,
        get_kv_cache_groups,
    )

    current_platform.update_block_size_for_backend(vllm_config)
    layers = get_layers_from_vllm_config(vllm_config, AttentionLayerBase)  # type: ignore[type-abstract]
    specs = {}
    for name, layer in layers.items():
        spec = layer.get_kv_cache_spec(vllm_config)
        if spec is not None:
            specs[name] = spec
    groups = get_kv_cache_groups(vllm_config, specs)
    return _max_memory_usage_bytes_from_groups(vllm_config, groups)


def auto_ple_host_budget_bytes(
    *,
    table_bytes: int,
    device_total_bytes: int,
    device_allocated_bytes: int,
    gpu_memory_utilization: float,
    kv_cache_bytes: int,
    reserve_bytes: int,
) -> int:
    """Host bytes needed so the requested context still fits beside the table.

    The table stays in device memory and only what the context claims is
    spilled -- never more. Spilling beyond that would be wasted: with pipeline
    parallelism the weakest stage caps the block count for all of them, so
    surplus room on this rank buys nothing while pinned host memory is the
    scarcer resource.
    """

    if table_bytes < 0 or device_total_bytes <= 0:
        raise ValueError("table and device sizes must be non-negative")
    usable = int(device_total_bytes * gpu_memory_utilization)
    room_for_table = usable - device_allocated_bytes - kv_cache_bytes - reserve_bytes
    if room_for_table >= table_bytes:
        return 0
    return table_bytes - max(0, room_for_table)


def _meminfo_bytes(key: str, path: Path) -> int | None:
    try:
        with path.open() as meminfo:
            for line in meminfo:
                if line.startswith(key + ":"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def available_host_bytes(path: Path = Path("/proc/meminfo")) -> int | None:
    """Host memory the kernel currently reports as available, or None."""

    return _meminfo_bytes("MemAvailable", path)


def total_host_bytes(path: Path = Path("/proc/meminfo")) -> int | None:
    """Physical host memory as the kernel reports it, or None."""

    return _meminfo_bytes("MemTotal", path)


def cap_host_budget_bytes(
    *,
    budget_bytes: int,
    available_bytes: int,
    reserve_bytes: int,
    ranks_sharing_host: int,
) -> int:
    """Bound a rank's pinned-host budget by its fair share of the host.

    Every tensor-parallel rank of the stage that owns the table pins its own
    share, and all of them draw on the same host memory. Reading MemAvailable
    per rank therefore double-books it: on a 30 GB host with 20 GB available,
    two ranks each saw room for 7 GiB, pinned 14 GiB together and pushed the
    engine processes, the checkpoint loading and everything else into swap
    (2026-09-06). The share is what remains after the reserve, divided by the
    ranks; a budget above it is cut to the share. What no longer spills stays
    on the device, and if the context then does not fit, the KV allocator
    reports the reachable max_model_len -- host memory is the hard limit,
    context the negotiable one.
    """

    if ranks_sharing_host <= 0:
        raise ValueError("ranks_sharing_host must be positive")
    share = max(0, available_bytes - reserve_bytes) // ranks_sharing_host
    return min(budget_bytes, share)


def env_gib_bytes(name: str) -> int | None:
    """Bytes of a GiB-valued variable, or None when it is unset."""

    value_gib = getattr(envs, name)
    if value_gib is None:
        return None
    if not math.isfinite(value_gib) or value_gib < 0:
        raise ValueError(f"{name} must be finite and non-negative, got {value_gib}")
    return int(value_gib * 1024**3)


def ple_host_budget_bytes() -> int | None:
    """Configured host bytes per rank for the PLE table, or None to derive them."""

    return env_gib_bytes("VLLM_QWEN4EXP_PLE_HOST_GIB")


def ple_host_reserve_bytes(host_total_bytes: int) -> int:
    """Host memory the placement leaves to everything else.

    The engine processes, the checkpoint loading and other tenants of the
    host need room that no single rank can measure; on a 30 GB host the
    default keeps 7.5 GiB. Cap it at 8 GiB on larger hosts: CPU KV pools
    are budgeted separately by the preflight, rather than hidden in a
    reserve that grows with host capacity. This is not an OOM guarantee.
    """

    reserve = env_gib_bytes("VLLM_QWEN4EXP_PLE_HOST_RESERVE_GIB")
    if reserve is not None:
        return reserve
    return min(host_total_bytes // 4, 8 * 1024**3)


def ple_vram_reserve_bytes(device_total_bytes: int) -> int:
    """Device memory the automatic placement keeps free.

    It covers the activation peak and the graph pool, which the engine only
    measures after the weights are placed -- so they cannot be read here. On
    a 48 GB card the gap between (weights + KV) and the utilization budget
    stayed between 1.8 and 2.3 GiB; the default leaves a slightly wider
    margin. Overshooting costs host memory, undershooting makes the KV
    allocator fail late.
    """

    reserve = env_gib_bytes("VLLM_QWEN4EXP_PLE_VRAM_RESERVE_GIB")
    if reserve is not None:
        return reserve
    return min(int(device_total_bytes * 0.08), 4 * 1024**3)


def ple_cascade_configured() -> bool:
    """Whether the overflow cascade is on: rows beyond the device and host
    tiers are read from the mapped checkpoint by the PLE offload worker."""

    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    kernel = getattr(config, "kernel_config", None)
    return bool(getattr(kernel, "ple_disk_cascade_active", False))


def _cgroup_ancestors(root: Path, membership: Path) -> Iterator[Path]:
    """Walk from the process cgroup to the visible mount root."""
    root = root.resolve()
    node = root
    try:
        entry = next(
            line[3:]
            for line in membership.read_text().splitlines()
            if line.startswith("0::")
        )
        candidate = (root / entry.lstrip("/")).resolve()
        if candidate.is_relative_to(root):
            node = candidate
    except (OSError, StopIteration):
        pass
    while node != root:
        yield node
        node = node.parent
    yield root


def cgroup_host_memory(
    root: Path = Path("/sys/fs/cgroup"),
    membership: Path = Path("/proc/self/cgroup"),
    meminfo: Path = Path("/proc/meminfo"),
) -> tuple[int | None, int | None]:
    """Visible cgroup-v2 hard limit and headroom, including tighter parents.

    A container may mount only its own cgroup at root. Always inspect that
    root too; membership paths need not exist in the container's namespace.
    """
    outer = env_gib_bytes("VLLM_HOST_MEMORY_LIMIT_GIB")
    limits, remaining = [], []
    for node in _cgroup_ancestors(root, membership):
        try:
            limit = int((node / "memory.max").read_text())
        except (OSError, ValueError):
            limit = -1
        if limit < 0 and outer is None:
            continue
        try:
            used = int((node / "memory.current").read_text())
        except (OSError, ValueError):
            if outer is not None and node != root.resolve():
                # An unmetered service must not inherit sibling usage.
                limits.append(outer)
                remaining.append(outer)
                outer = None
            if limit < 0:
                continue
            used = 0
        else:
            if outer is not None:
                limit = min(limit, outer) if limit >= 0 else outer
                outer = None
        try:
            file_bytes = 0
            for line in (node / "memory.stat").read_text().splitlines():
                key, _, value = line.partition(" ")
                if key in ("active_file", "inactive_file"):
                    file_bytes += int(value)
            used = max(0, used - file_bytes)
        except (OSError, ValueError):
            pass
        limits.append(limit)
        remaining.append(max(0, limit - used))
    if outer is not None:
        # The system root has no memory.current. A nonbinding cap must
        # not constrain a restricted NUMA node by global MemAvailable.
        total = total_host_bytes(meminfo)
        if total is None or outer < total:
            avail = available_host_bytes(meminfo)
            used = (
                max(0, total - avail) if total is not None and avail is not None else 0
            )
            limits.append(outer)
            remaining.append(max(0, outer - used))
    return (min(limits), min(remaining)) if limits else (None, None)


def _read_node_list(path: Path) -> set[int]:
    try:
        return set(parse_id_list(path.read_text().strip()))
    except (OSError, ValueError):
        return set()


def _allowed_numa_nodes(root: Path, membership: Path, status: Path) -> set[int]:
    for cgroup in _cgroup_ancestors(root, membership):
        nodes = _read_node_list(cgroup / "cpuset.mems.effective")
        if nodes:
            return nodes
    try:
        with status.open() as proc_status:
            for line in proc_status:
                key, _, value = line.partition(":")
                if key == "Mems_allowed_list":
                    return set(parse_id_list(value.strip()))
    except (OSError, ValueError):
        pass
    return set()


def _node_watermarks(zoneinfo: Path) -> tuple[dict[int, int], dict[int, int]]:
    """Sum low watermarks and total reserves by node, in bytes."""
    low: dict[int, int] = defaultdict(int)
    reserve: dict[int, int] = defaultdict(int)
    try:
        lines = zoneinfo.read_text().splitlines()
    except OSError:
        # Missing zoneinfo makes the node availability estimate optimistic.
        return low, reserve
    page_size = os.sysconf("SC_PAGE_SIZE")
    for line in lines:
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "Node":
            node = int(fields[1].rstrip(","))
        elif fields[0] == "low":
            low[node] += int(fields[1]) * page_size
        elif fields[0] == "high":
            high = int(fields[1])
        elif fields[0] == "managed":
            managed = int(fields[1])
        elif fields[0] == "protection:":
            # zoneinfo reports the protection vector after high and managed.
            protection = line.partition(":")[2].strip().strip("()")
            max_protection = max(map(int, protection.split(",")))
            reserve[node] += min(managed, high + max_protection) * page_size
    return low, reserve


def physical_host_bytes() -> int | None:
    """Physical memory from sysinfo(), which LXCFS leaves unvirtualized."""
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        return None


def numa_host_memory(
    *,
    root: Path = Path("/sys/fs/cgroup"),
    membership: Path = Path("/proc/self/cgroup"),
    status: Path = Path("/proc/self/status"),
    sysfs: Path = Path("/sys/devices/system/node"),
    zoneinfo: Path = Path("/proc/zoneinfo"),
    meminfo: Path = Path("/proc/meminfo"),
) -> tuple[int, int, str] | None:
    """Return memory bounds when the cpuset can use only some NUMA nodes.

    Node and cgroup availability both include reclaimable file pages.
    """
    if sys.platform != "linux":
        return None
    memory_nodes = _read_node_list(sysfs / "has_memory")
    if len(memory_nodes) < 2:
        return None
    allowed = _allowed_numa_nodes(root, membership, status) & memory_nodes
    if not allowed or not allowed < memory_nodes:
        return None

    low_watermarks, reserves = _node_watermarks(zoneinfo)
    nodes = sorted(allowed)
    total = available = 0
    for node in nodes:
        try:
            with (sysfs / f"node{node}" / "meminfo").open() as node_meminfo:
                fields = {}
                for line in node_meminfo:
                    _, _, key, kib, *_ = line.split()
                    fields[key.rstrip(":")] = int(kib) * 1024
        except OSError:
            return None
        low = low_watermarks.get(node, 0)
        file_pages = fields["Active(file)"] + fields["Inactive(file)"]
        reclaimable = fields.get("KReclaimable", fields.get("SReclaimable", 0))
        total += fields["MemTotal"]
        available += max(
            0,
            fields["MemFree"]
            - reserves.get(node, 0)
            + file_pages
            - min(file_pages // 2, low)
            + reclaimable
            - min(reclaimable // 2, low),
        )

    node_list = ",".join(map(str, nodes))
    source = f"NUMA nodes {node_list} (cpuset.mems)"
    limit, headroom = cgroup_host_memory(
        root=root, membership=membership, meminfo=meminfo
    )
    bounds = [(limit, headroom, "cgroup v2 memory.max/memory.current")]
    # LXCFS can report a tighter outer limit than the visible cgroup; its
    # /proc/meminfo then totals less than the physical memory the kernel
    # reports through sysinfo(), which LXCFS does not rewrite. A native
    # /proc/meminfo equals it, covers the whole machine, and its MemAvailable
    # deducts the reserves of nodes this cpuset cannot use, so it is no bound.
    meminfo_total = total_host_bytes(meminfo)
    physical = physical_host_bytes()
    if meminfo_total is not None and physical and meminfo_total < physical:
        bounds.append((meminfo_total, available_host_bytes(meminfo), "/proc/meminfo"))
    upper_bound = None
    for bound_total, bound_available, bound_source in bounds:
        if bound_total is not None:
            total = min(total, bound_total)
        if bound_available is not None and bound_available < available:
            available = bound_available
            upper_bound = bound_source
    if upper_bound is not None:
        source += f", availability limited by {upper_bound}"
    return total, available, source


def preflight_host_memory(
    *,
    root: Path = Path("/sys/fs/cgroup"),
    membership: Path = Path("/proc/self/cgroup"),
    status: Path = Path("/proc/self/status"),
    sysfs: Path = Path("/sys/devices/system/node"),
    zoneinfo: Path = Path("/proc/zoneinfo"),
    meminfo: Path = Path("/proc/meminfo"),
) -> tuple[int | None, int | None, str]:
    numa_memory = numa_host_memory(
        root=root,
        membership=membership,
        status=status,
        sysfs=sysfs,
        zoneinfo=zoneinfo,
        meminfo=meminfo,
    )
    if numa_memory is not None:
        return numa_memory
    total, available = cgroup_host_memory(
        root=root, membership=membership, meminfo=meminfo
    )
    host_available = available_host_bytes(meminfo)
    if total is not None:
        source = "cgroup v2 memory.max/memory.current"
        if envs.VLLM_HOST_MEMORY_LIMIT_GIB is not None:
            source = "cgroup v2 and VLLM_HOST_MEMORY_LIMIT_GIB"
            visible = total_host_bytes(meminfo)
            if visible is not None:
                total = min(total, visible)
        if (
            host_available is not None
            and available is not None
            and host_available < available
        ):
            return total, host_available, "/proc/meminfo (cgroup v2 total limit)"
        return total, available, source
    return total_host_bytes(meminfo), host_available, "/proc/meminfo"


def cpu_kv_offload_bytes(config: Any) -> int:
    """Resolved CPU pool size, summed across TP ranks (not multiplied by TP)."""
    long_context = getattr(
        getattr(config, "kernel_config", None), "long_context_kv", None
    )
    legacy_host_bytes = 0
    if (
        long_context is not None
        and long_context.enabled
        and long_context.main_kv_placement == "host"
    ):
        # Unified MAIN/STATE/DRAFT storage replaces the connector pool and is
        # one shared allocation, not one allocation per rank or group.
        if long_context.host_store_gib is not None:
            return int(long_context.host_store_gib * 2**30)
        # The legacy history pool and connector budget are combined by the
        # planner. Token-sized history needs the workers' cache geometry.
        if long_context.host_pool_gib is not None:
            legacy_host_bytes = int(long_context.host_pool_gib * 2**30)
    transfer = getattr(config, "kv_transfer_config", None)
    extra = getattr(transfer, "kv_connector_extra_config", {})
    connector = getattr(transfer, "kv_connector", None)
    if connector == "OffloadingConnector":
        return legacy_host_bytes + max(0, int(extra.get("cpu_bytes_to_use", 0)))
    if connector == "SimpleCPUOffloadConnector":
        from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (  # noqa: E501
            resolve_cpu_capacity_per_rank,
        )

        per_rank = resolve_cpu_capacity_per_rank(config) or 0
        return legacy_host_bytes + per_rank * config.parallel_config.local_world_size
    size = getattr(getattr(config, "cache_config", None), "kv_offloading_size", None)
    return legacy_host_bytes + (max(0, int(size * 2**30)) if size is not None else 0)


def _host_preflight_settings() -> str:
    worker_reserve = envs.VLLM_HOST_MEMORY_WORKER_RESERVE_GIB
    ple_reserve = envs.VLLM_QWEN4EXP_PLE_HOST_RESERVE_GIB
    return (
        " Current settings: "
        f"VLLM_HOST_MEMORY_LIMIT_GIB={envs.VLLM_HOST_MEMORY_LIMIT_GIB}, "
        f"VLLM_HOST_MEMORY_WORKER_RESERVE_GIB={worker_reserve}, "
        f"VLLM_QWEN4EXP_PLE_HOST_RESERVE_GIB={ple_reserve} (None means automatic). "
        "Check /dev/shm/vllm_offload_host_v2_* for files left by a killed process."
    )


def check_ple_host_share(
    text_config: Any,
    ranks_sharing_host: int,
    *,
    cpu_kv_bytes: int = 0,
    config: "VllmConfig | None" = None,
    local_worker_count: int | None = None,
) -> None:
    """Check full automatic PLE placement and configured host budgets.

    Runs once before any rank starts. The ranks place their tables at the same
    time, so a rank that reads the host memory while a sibling already pins its
    share would count that share twice and refuse a configuration that fits.
    Only resolved pinned tables count toward the startup requirement.
    """

    ple_layers = getattr(text_config, "ple_layer_ids", None)
    if not ple_layers and not cpu_kv_bytes:
        return
    mode = envs.VLLM_HOST_MEMORY_PREFLIGHT
    budget = ple_host_budget_bytes() if ple_layers else None
    ple_bytes = ple_upper_bound = 0
    if ple_layers and (budget is None or mode != "off"):
        if config is not None:
            from ..nvidia.ple_layer import ple_host_table_bytes_per_rank

            ple_bytes, ple_upper_bound = ple_host_table_bytes_per_rank(config, budget)
            ple_bytes *= ranks_sharing_host
            ple_upper_bound *= ranks_sharing_host
        elif budget:
            logger.warning(
                "Host memory preflight could not resolve PLE placement. "
                "Configured PLE cap totals %s GiB across local ranks and layers.",
                format_gib(budget * ranks_sharing_host * len(ple_layers)),
            )
    if mode != "off" and ple_upper_bound:
        logger.warning(
            "Host memory preflight excluded a PLE table upper bound of %s GiB "
            "from the startup requirement.",
            format_gib(ple_upper_bound),
        )
    auto_bytes = ple_bytes if budget is None else 0
    explicit_bytes = ple_bytes if budget is not None else 0
    check_budget = mode != "off" and (explicit_bytes > 0 or cpu_kv_bytes > 0)
    if not auto_bytes and not check_budget:
        return
    total, available, source = preflight_host_memory()
    if available is None or total is None:
        return
    reserve = ple_host_reserve_bytes(total)
    if auto_bytes and available < auto_bytes + reserve:
        raise RuntimeError(
            "Automatic Qwen4Exp PLE placement needs "
            f"{format_gib(auto_bytes + reserve)} GiB of host memory including reserve; "
            f"{format_gib(available)} GiB available ({source}). "
            "Free host memory or set a smaller VLLM_QWEN4EXP_PLE_HOST_GIB "
            "to keep the remaining PLE rows on the GPU. "
            "Current VLLM_QWEN4EXP_PLE_HOST_RESERVE_GIB="
            f"{envs.VLLM_QWEN4EXP_PLE_HOST_RESERVE_GIB} (None means automatic)."
        )
    if not check_budget:
        return
    if local_worker_count is None:
        local_worker_count = ranks_sharing_host
    per_worker = env_gib_bytes("VLLM_HOST_MEMORY_WORKER_RESERVE_GIB") or 0
    worker_reserve = per_worker * local_worker_count
    required = explicit_bytes + cpu_kv_bytes + reserve + worker_reserve
    message = (
        f"Host memory preflight ({source}): limit {format_gib(total)} GiB, "
        f"{format_gib(available)} GiB available, {format_gib(required)} GiB required. "
        f"PLE configured upper bound {format_gib(explicit_bytes)} GiB, "
        f"CPU KV pool {format_gib(cpu_kv_bytes)} GiB total, "
        f"reserve {format_gib(reserve)} GiB, worker reserve "
        f"{format_gib(worker_reserve)} GiB "
        f"({format_gib(per_worker)} GiB x {local_worker_count} local workers)."
    )
    if required <= available:
        logger.info("%s", message)
        return
    message += " Free host memory within the reported limit."
    if cpu_kv_bytes:
        message += " Reduce host_store_gib, host_pool_gib, or the CPU KV offload size."
    if explicit_bytes:
        message += " Reduce VLLM_QWEN4EXP_PLE_HOST_GIB if using an explicit PLE cap."
    message += _host_preflight_settings() + (
        " To change this budget check to a warning or skip it, set "
        "VLLM_HOST_MEMORY_PREFLIGHT=warn or off."
    )
    if mode == "error":
        raise RuntimeError(message)
    logger.warning("%s", message)
