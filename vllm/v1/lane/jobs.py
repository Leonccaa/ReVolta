# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Messages between the scheduler and the lanes on the workers.

A ``LaneJob`` in ``SchedulerOutput.lane_jobs`` reaches every TP rank in the
same order. Ranks return ``LaneReport`` independently to the local engine
process, or in ``ModelRunnerOutput`` for executors without that channel.
Invariants: the scheduler allocates the job's blocks on the normal path and
keeps the request out of the main batch while the job runs; the main runner
zeroes the job's new blocks before the lane starts; lane forwards have at
least ``MIN_LANE_CHUNK_TOKENS`` rows; a job that fails on any rank stops the
engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from vllm.v1.core.sched.output import NewRequestData

if TYPE_CHECKING:
    from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorMetadata
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        ReplicaWriteHashes,
    )

# Above the shared-experts aux-stream threshold (256 rows), the small-row
# NVFP4 raw-scale paths (<= 64 rows) and the decode attention kernels.
MIN_LANE_CHUNK_TOKENS = 257


def plan_chunks(
    start: int, end: int, *, limit: int, state_block_size: int | None = None
) -> list[tuple[int, int]] | None:
    """Split prompt tokens [start, end) into lane chunks, or None if they
    cannot be split into chunks of MIN_LANE_CHUNK_TOKENS to ``limit`` tokens.

    With a state block, chunk ends sit on its multiples, one block per chunk
    (the scheduler puts ``end`` on a state checkpoint); each forward then
    takes as many consecutive chunks as fit its tier's limit
    (``next_chunk_end``), so a larger tier runs longer forwards. Without one,
    they sit on multiples of ``limit``. A piece shorter than
    MIN_LANE_CHUNK_TOKENS joins a neighbour, and a piece longer than
    ``limit`` (a state block larger than it) is cut into equal chunks, which
    then are not block aligned. The scheduler admits a job only when this
    returns chunks.
    """
    if end - start < MIN_LANE_CHUNK_TOKENS:
        # Too short for one chunk (a short prompt with images, whose lane end
        # may even fall back to its start).
        return None
    step = state_block_size or limit
    bounds = [start, *range((start // step + 1) * step, end, step), end]
    while len(bounds) > 2:
        short = next(
            (
                i
                for i in range(len(bounds) - 1)
                if bounds[i + 1] - bounds[i] < MIN_LANE_CHUNK_TOKENS
            ),
            None,
        )
        if short is None:
            break
        # Join the next piece; the last piece joins the previous one.
        del bounds[short + 1 if short + 2 < len(bounds) else short]
    chunks: list[tuple[int, int]] = []
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        n = -(-(hi - lo) // limit)
        edges = [lo + (hi - lo) * k // n for k in range(n + 1)]
        chunks.extend(zip(edges[:-1], edges[1:]))
    if any(hi - lo < MIN_LANE_CHUNK_TOKENS for lo, hi in chunks):
        return None
    return chunks


def aligned_chunk_sizes(limit: int, state_block_size: int | None) -> list[int]:
    """The forward sizes a tier of this ``limit`` runs for a job whose start
    and end sit on state checkpoints (its planned chunks merged by
    ``next_chunk_end``): every multiple of the state block up to the limit,
    or, with a state block larger than ``limit``, the equal parts
    ``plan_chunks`` cuts each block into. Without a state block chunks can
    have any size, and only ``limit`` is returned."""
    if not state_block_size:
        return [limit]
    if state_block_size > limit:
        parts = plan_chunks(
            0, state_block_size, limit=limit, state_block_size=state_block_size
        )
        return sorted({hi - lo for lo, hi in parts}) if parts else [limit]
    step = limit // state_block_size * state_block_size
    return list(range(state_block_size, step + 1, state_block_size))


def full_tier_chunk_sizes(
    full_limit: int, limit: int, state_block_size: int
) -> list[int]:
    """Every forward size the full tier runs for jobs whose start and end sit
    on state checkpoints: the chunks ``plan_chunks`` plans with the
    restricted tiers' ``limit``, merged by ``next_chunk_end`` up to
    ``full_limit`` from any planned boundary (a job may change tiers between
    forwards) and cut short at the job's end. Empty when the state blocks
    cannot be planned into lane chunks (the scheduler then admits no such
    job)."""
    span = state_block_size * (full_limit // state_block_size + 2)
    chunks = plan_chunks(0, span, limit=limit, state_block_size=state_block_size)
    if chunks is None:
        return []
    sizes = set()
    for i in range(len(chunks)):
        for j in range(i + 1, next_chunk_end(chunks, i, full_limit) + 1):
            sizes.add(chunks[j - 1][1] - chunks[i][0])
    return sorted(sizes)


def next_chunk_end(chunks: list[tuple[int, int]], i: int, limit: int) -> int:
    """Index after the last of the planned chunks, from ``chunks[i]`` on,
    that one forward of at most ``limit`` tokens runs.

    The lane plans a job once (one state block per chunk where the model
    has state blocks) and decides, forward by forward, how many of the
    planned chunks the next forward takes: as many as fit in the limit of the
    tier it runs on. Every forward thus starts and ends on a planned boundary
    and keeps the planned rules (minimum size, state alignment, the job's
    end).
    """
    lo = chunks[i][0]
    j = i + 1
    while j < len(chunks) and chunks[j][1] - lo <= limit:
        j += 1
    return j


# Forwards of a pipelined segment (prefill_lane_config.twin_pipeline): the
# runtime takes turns between jobs after each segment. The same on every
# rank, so the ranks need not agree where a segment ends. Two forwards in
# flight need at least two; each segment ends with one forward alone.
PIPELINE_SEGMENT = 4


@dataclass
class LaneJob:
    """Prefill tokens [new_req.num_computed_tokens, end) of one request."""

    job_id: int
    new_req: NewRequestData
    # Exclusive end. The last prompt token is left to the main path, which
    # samples the first output token as usual.
    end: int
    # Host KV: history IDs whose shared-region hot slots the scheduler lent
    # the job (claimed from the main hot region at the issuing step's head).
    host_hot_ids: list[int] = field(default_factory=list)
    # EC consumer: the encoder outputs the job loads from the CPU cache
    # (pinned by the scheduler; see ECConnectorBase.build_lane_meta).
    ec_metadata: ECConnectorMetadata | None = None
    # A job that only encodes (the lane is the instance's encoder): indices
    # into new_req.mm_features of the inputs it encodes and saves to the EC
    # connector's host region (one per output).
    handover: tuple[int, ...] = ()


@dataclass
class LaneReport:
    """Jobs that completed on this rank since the last report."""

    finished: set[int] = field(default_factory=set)
    failed: set[int] = field(default_factory=set)
    # Job ID -> (chunk start, rank) -> row hashes. Absent from the wire
    # when replica comparison is disabled.
    replica_write_hashes: dict[int, ReplicaWriteHashes] | None = field(
        default=None, init=False
    )
    replica_write_dropped: int = field(default=0, init=False)

    def __bool__(self) -> bool:
        return bool(self.finished or self.failed)
