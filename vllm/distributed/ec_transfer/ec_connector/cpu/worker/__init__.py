# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-side of the ECCPUConnector.

Thin, stateless across steps: opens the shared mmap region and uses the
per-step connector metadata (`ECCPUConnectorMetadata`) to decide which
blocks to copy in each direction.
"""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm._custom_ops import swap_blocks_batch
from vllm.distributed.ec_transfer.ec_connector.cpu.common import (
    ECCPUConnectorMetadata,
    ECCPUWorkerMetadata,
    create_ec_shared_region,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.worker.descriptor_buffers import (
    DescriptorBufferPool,
    DescriptorBuffers,
)
from vllm.distributed.parallel_state import (
    get_pcp_group,
    get_tensor_model_parallel_rank,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.v1.worker.gpu.mm.encoder_cache import HostEncoderOutput

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


def _coalesce_runs(
    block_ids: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split block ids into runs that are consecutive in the region.

    Returns `(slots, first_blocks, num_blocks)`, one element per run, where
    `slots` is the run's offset in the flat block sequence. Per-descriptor
    overhead dominates these copies, so describing a run with one descriptor
    rather than one per block is worth an order of magnitude.

    Both callers derive the non-region side of a run from its slot, so that
    side advances in lockstep with the region and only the region has to be
    split. `EmbeddingCache` hands out ascending ids, which is what makes runs
    findable at all.
    """
    ids = np.fromiter(block_ids, dtype=np.int64, count=len(block_ids))
    breaks = np.flatnonzero(np.diff(ids) != 1) + 1
    slots = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [ids.size]))
    return slots, ids[slots], ends - slots


@dataclass
class Transfer:
    """A batched copy in flight on a dedicated GPU stream.

    Its descriptor buffers and stream are held until `end_event` fires; only
    then are the buffers and stream safe to recycle and the `completions` safe
    to report. `start_event`/`end_event` bracket the copy so its elapsed time
    can be measured on completion.

    `completions` is what the scheduler is told about this copy: mm_hashes for
    saves, transfer ids for loads.
    """

    start_event: torch.Event
    end_event: torch.Event
    completions: list[str] | list[int]
    bufs: DescriptorBuffers
    stream: torch.Stream
    num_bytes: int


class ECCPUWorker:
    """Worker-side delegate for the ECCPUConnector.

    - Producer role: copies `encoder_cache[mm_hash]` → `mmap[block_ids]`
      for each entry in `metadata.saves`. Descriptor buffers are filled
      directly in `save_caches`; the actual DMA is issued as a single
      batched call in `flush_saves`.
    - Consumer role (consumer-only and ec_both): makes `mmap[block_ids]`
      the `encoder_cache[mm_hash]` entry for each of `metadata.loads`; the
      encoder runner copies each step's rows to the GPU. A release is
      reported once an event recorded on the compute stream after those
      copies has fired.

    Every batched copy runs on a stream drawn from a pool so it overlaps the
    compute stream, bracketed by a start/end event pair. The stream, events,
    and descriptor buffers are recycled once the end event fires.

    Both copies move memory between the two streams, so each buffer is
    registered against the stream that is not its own: save sources against
    the save stream, load destinations against the compute stream. Without
    that, the caching allocator would be free to reissue memory a copy or a
    queued read still needs, since it only tracks the stream a buffer was
    allocated on.
    """

    def __init__(self, vllm_config: "VllmConfig") -> None:
        self._region = create_ec_shared_region(vllm_config)
        # Model dtype; used to reinterpret raw int8 blocks on load.
        self._dtype = vllm_config.model_config.dtype

        if is_pin_memory_available():
            self._region.pin_memory()

        # All TP/PCP ranks hold identical encoder output. Only one rank
        # per mmap needs to write — saves host memory bandwidth.
        # DCP is a subdivision of TP, so tp_rank==0 covers it.
        self._is_save_rank = (
            get_tensor_model_parallel_rank() == 0 and get_pcp_group().rank_in_group == 0
        )

        # Descriptor buffer pool (recycled across steps, shared by both paths).
        self._buf_pool = DescriptorBufferPool()

        # Active save buffer being filled during save_caches calls this step.
        self._save_bufs: DescriptorBuffers | None = None
        self._save_count: int = 0
        # Bytes accumulated into the active save buffer this step, for logging.
        self._save_bytes: int = 0
        # mm_hashes accumulated into the active save buffer this step.
        self._save_mm_hashes: list[str] = []
        # Stream the active save buffer's copy will run on, held from the moment
        # the buffer opens so `save_caches` can register its sources against it.
        self._save_stream: torch.Stream | None = None

        # Batched saves whose end event has not yet fired. Buffers and stream
        # stay held until the event fires; the completions are reported to the
        # scheduler only then.
        self._inflight_saves: deque[Transfer] = deque()
        # Released load transfer ids, reported once their event fires.
        self._inflight_releases: deque[tuple[torch.Event, list[int]]] = deque()

        # Streams and timing events recycled across steps to avoid per-step
        # create/destroy churn. Shared by both directions.
        self._stream_pool: list[torch.Stream] = []
        self._event_pool: list[torch.Event] = []

    def _acquire_stream(self) -> torch.Stream:
        if self._stream_pool:
            return self._stream_pool.pop()
        return current_platform.Stream()

    def _acquire_event(self) -> torch.Event:
        return (
            self._event_pool.pop()
            if self._event_pool
            else torch.Event(enable_timing=True)
        )

    def _collect_finished(self, inflight: deque[Transfer], direction: str) -> list:
        """Pop transfers whose end event has fired, recycle their stream,
        events, and buffers, and return their completions.

        The front check is conservative: a transfer is reported only once its
        own end event fires, so completions are always genuinely done, and each
        is reported exactly once because the transfer is popped as it is
        reported. A later transfer that happens to finish first simply waits
        behind the front and is reported on a subsequent poll.
        """
        done: list = []
        while inflight and inflight[0].end_event.query():
            transfer = inflight.popleft()
            done.extend(transfer.completions)
            elapsed_ms = transfer.start_event.elapsed_time(transfer.end_event)
            logger.debug(
                "EC %s: %d entr%s (%d bytes) took %.3f ms",
                direction,
                len(transfer.completions),
                "y" if len(transfer.completions) == 1 else "ies",
                transfer.num_bytes,
                elapsed_ms,
            )
            self._buf_pool.release(transfer.bufs)
            self._stream_pool.append(transfer.stream)
            self._event_pool.append(transfer.start_event)
            self._event_pool.append(transfer.end_event)
        return done

    def save_caches(
        self,
        encoder_cache: dict[str, torch.Tensor],
        mm_hash: str,
        connector_metadata: ECCPUConnectorMetadata,
        record_stream: bool = True,
    ) -> None:
        """Fill descriptor buffers directly for batched flush.

        Registers `encoder_cache[mm_hash]` against the stream the copy will run
        on, so the caching allocator will not hand that memory to another
        allocation before the copy has read it. The descriptor buffers hold raw
        addresses, and the caller is free to evict the entry as soon as this
        step's saves are dispatched. Without ``record_stream`` the caller
        keeps the entry until the copy has ended (save_batch's event).
        """
        if not self._is_save_rank:
            return
        block_ids = connector_metadata.saves.get(mm_hash)
        if block_ids is None:
            return

        src = encoder_cache[mm_hash]
        total_bytes = src.numel() * src.element_size()
        block_size = self._region.block_size_bytes
        allocated_bytes = len(block_ids) * block_size
        assert total_bytes <= allocated_bytes, (
            f"EC: encoder output exceeds allocated blocks for mm_hash={mm_hash}: "
            f"{total_bytes} bytes but only {allocated_bytes} allocated "
            f"({len(block_ids)} blocks × {block_size}). "
            f"shape={list(src.shape)}"
        )

        if self._save_bufs is None:
            total = sum(len(v) for v in connector_metadata.saves.values())
            self._save_bufs = self._buf_pool.acquire(total)
            self._save_stream = self._acquire_stream()
            self._save_mm_hashes = []

        assert self._save_count + len(block_ids) <= self._save_bufs.src_ptrs.numel()

        bufs = self._save_bufs
        assert self._save_stream is not None
        if record_stream:
            src.record_stream(self._save_stream)
        # Device addresses are unsigned and can have the high bit set (XPU USM),
        # so they are added up in uint64; signed arithmetic rejects them.
        src_base = np.uint64(src.view(-1).view(torch.uint8).data_ptr())
        dst_base = self._region.blocks.data_ptr()
        # Copy only the tensor bytes, excluding any block padding.
        n_used = -(-total_bytes // block_size)
        if n_used:
            slots, first_blocks, num_blocks = _coalesce_runs(block_ids[:n_used])
            run_bytes = num_blocks * block_size
            # The output can stop partway into the final run.
            run_bytes[-1] = total_bytes - slots[-1] * block_size
            bufs.add_copies(
                self._save_count,
                src_base + slots.astype(np.uint64) * np.uint64(block_size),
                dst_base + first_blocks * block_size,
                run_bytes,
            )
            self._save_count += slots.size

        self._save_bytes += total_bytes
        self._save_mm_hashes.append(mm_hash)

    def save_batch(
        self,
        encoder_cache: dict[str, torch.Tensor],
        mm_hashes: list[str],
        connector_metadata: ECCPUConnectorMetadata,
        record_stream: bool = True,
    ) -> torch.Event | None:
        """Save and flush ``mm_hashes`` in a batch of their own (the prefill
        lane's, from its thread), leaving the batch a step may have open as
        it is: that one is sized for the step's saves and flushed behind its
        compute stream. The completions reach the scheduler with the main
        runner's next worker metadata. Returns the event the batch's copy
        ends with, None when this rank copies nothing; without
        ``record_stream`` (save_caches) the caller keeps the sources until
        it has fired."""
        step_batch = (
            self._save_bufs,
            self._save_stream,
            self._save_count,
            self._save_bytes,
            self._save_mm_hashes,
        )
        self._save_bufs = self._save_stream = None
        self._save_count = self._save_bytes = 0
        self._save_mm_hashes = []
        for mm_hash in mm_hashes:
            self.save_caches(encoder_cache, mm_hash, connector_metadata, record_stream)
        copies = self._save_count
        self.flush_saves()
        end_event = self._inflight_saves[-1].end_event if copies else None
        (
            self._save_bufs,
            self._save_stream,
            self._save_count,
            self._save_bytes,
            self._save_mm_hashes,
        ) = step_batch
        return end_event

    def flush_saves(self) -> None:
        """Flush all accumulated saves in a single swap_blocks_batch call.

        Runs the copy on the stream the batch acquired when it opened, gated
        behind the compute stream that produced the encoder outputs, brackets it
        with start/end events, and enqueues the batch as in-flight. The stream,
        events, and descriptor buffers are recycled once the end event fires (see
        `_collect_finished`), which is also when the saved mm_hashes become
        safe to mark ready.
        """
        if self._save_count == 0:
            return

        bufs = self._save_bufs
        stream = self._save_stream
        assert bufs is not None and stream is not None
        src_ptrs, dst_ptrs, sizes = bufs.src_ptrs, bufs.dst_ptrs, bufs.sizes
        n = self._save_count
        num_bytes = self._save_bytes

        # Gate the GPU→CPU copy behind the compute stream: it reads the encoder
        # outputs the model just produced there.
        stream.wait_stream(current_platform.current_stream())
        start_event = self._acquire_event()
        end_event = self._acquire_event()
        with current_platform.stream(stream):
            start_event.record(stream)
            swap_blocks_batch(src_ptrs[:n], dst_ptrs[:n], sizes[:n])
            end_event.record(stream)

        self._inflight_saves.append(
            Transfer(
                start_event=start_event,
                end_event=end_event,
                completions=self._save_mm_hashes,
                bufs=bufs,
                stream=stream,
                num_bytes=num_bytes,
            )
        )

        self._save_bufs = None
        self._save_stream = None
        self._save_count = 0
        self._save_bytes = 0
        self._save_mm_hashes = []

    def start_load_caches(
        self,
        encoder_cache: dict[str, torch.Tensor | HostEncoderOutput],
        connector_metadata: ECCPUConnectorMetadata,
    ) -> None:
        """Consumer path: make loaded blocks host-resident cache entries, and
        start tracking the copies from released ones.

        Freed entries left the cache before this step's gather. Every copy
        from their blocks, including the previous step's drafter gather, is
        already queued on the compute stream, so an event recorded there now
        fires after the last one.
        """
        block_size = self._region.block_size_bytes
        src_base = self._region.blocks.data_ptr()
        for mm_hash, (_, block_ids, shape) in connector_metadata.loads.items():
            slots, first_blocks, num_blocks = _coalesce_runs(block_ids)
            run_starts = slots * block_size
            encoder_cache[mm_hash] = HostEncoderOutput(
                shape=shape,
                dtype=self._dtype,
                run_starts=run_starts,
                run_ends=run_starts + num_blocks * block_size,
                run_addrs=src_base + first_blocks * block_size,
            )
        if connector_metadata.releases:
            event = self._acquire_event()
            event.record(current_platform.current_stream())
            self._inflight_releases.append((event, list(connector_metadata.releases)))

    def build_connector_worker_meta(self) -> ECCPUWorkerMetadata | None:
        """Report the GPU copies that completed on this rank this step: saved
        mm_hashes, and released load transfer ids.

        Returns None when nothing finished, so the scheduler sees no payload.
        """
        completed_saves = self._collect_finished(self._inflight_saves, "save")
        completed_loads: list[int] = []
        while self._inflight_releases and self._inflight_releases[0][0].query():
            event, transfer_ids = self._inflight_releases.popleft()
            completed_loads.extend(transfer_ids)
            self._event_pool.append(event)
        if not completed_saves and not completed_loads:
            return None
        return ECCPUWorkerMetadata(
            completed_saves=completed_saves,
            completed_loads=completed_loads,
        )

    def shutdown(self) -> None:
        for transfer in self._inflight_saves:
            transfer.end_event.synchronize()
        self._save_bufs = None
        self._save_stream = None
        self._save_count = 0
        self._save_bytes = 0
        self._save_mm_hashes = []
        self._inflight_saves.clear()
        self._inflight_releases.clear()
        self._stream_pool.clear()
        self._event_pool.clear()
        try:
            self._region.cleanup()
        except Exception:
            logger.debug("EC: worker region cleanup failed", exc_info=True)
