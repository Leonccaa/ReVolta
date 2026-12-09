# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import threading
import weakref
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import torch

from vllm.config import VllmConfig
from vllm.multimodal.inputs import MultiModalFeatureSpec


def uses_host_encoder_cache(vllm_config: VllmConfig) -> bool:
    """A consumer-only ECCPUConnector instance keeps loaded encoder outputs in
    the pinned host region and copies only each step's rows to the GPU. An
    ec_both instance loads whole outputs into the GPU encoder cache."""
    ec_config = vllm_config.ec_transfer_config
    return (
        ec_config is not None
        and ec_config.is_ec_consumer
        and not ec_config.is_ec_producer
        and ec_config.ec_connector == "ECCPUConnector"
    )


@dataclass
class HostEncoderOutput:
    """An encoder output held in host blocks rather than on the GPU.

    The blocks are split into runs that are contiguous in the region. Run
    `i` holds the output's flat bytes `[run_starts[i], run_ends[i])` at host
    address `run_addrs[i]`.
    """

    shape: tuple[int, int]
    dtype: torch.dtype
    run_starts: np.ndarray
    run_ends: np.ndarray
    run_addrs: np.ndarray

    def row_copies(
        self, start: int, end: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(host addresses, offsets, sizes)` covering rows
        `[start, end)`, with offsets relative to the first copied byte."""
        row_bytes = self.shape[1] * self.dtype.itemsize
        lo, hi = start * row_bytes, end * row_bytes
        first = np.searchsorted(self.run_ends, lo, side="right")
        last = np.searchsorted(self.run_starts, hi, side="left")
        starts = np.maximum(self.run_starts[first:last], lo)
        ends = np.minimum(self.run_ends[first:last], hi)
        addrs = self.run_addrs[first:last] + (starts - self.run_starts[first:last])
        return addrs, starts - lo, ends - starts


@dataclass(eq=False, kw_only=True)
class PooledEncoderOutput(HostEncoderOutput):
    """An encoder output in rows of a HostEncoderPool. Each encoder cache
    that holds it (the lane's, and the main path's once handed over) counts
    as one holder; the rows go back to the pool when the last one frees it."""

    pool: "HostEncoderPool"
    rows: np.ndarray
    holders: int = 1
    # By stream: the event recorded there at the latest free, after the
    # reads queued on it so far.
    released: dict[int, torch.Event] = field(default_factory=dict)


def _stream_key() -> int:
    return torch.cuda.current_stream().cuda_stream


def _stream_event() -> torch.Event:
    """An event recorded on the current stream."""
    event = torch.cuda.Event()
    event.record(torch.cuda.current_stream())
    return event


class HostEncoderPool:
    """Pinned host rows for the encoder outputs the prefill lane holds and
    hands to the main path, allocated once at start-up.

    ``store`` copies an output into free rows on the current stream, after
    the encoder that produced it; the GPU output is freed on that stream,
    so the caching allocator reuses it only after the copy. Reads of the
    rows are batched H2D copies (``EncoderRunner.gather_mm_embeddings``) by
    raw address, which the caching host allocator does not see. A holder
    frees an output after every read of it is queued on its current stream,
    so the rows are reused only once an event recorded there at that point
    has fired. The lane thread and the main thread both free outputs.
    """

    def __init__(self, num_rows: int, width: int, dtype: torch.dtype, pin: bool):
        self.buffer = torch.empty(num_rows, width, dtype=dtype)
        if pin:
            # Registered as is: the caching host allocator would round the
            # region up to a power of two (as the simple CPU KV offload).
            from vllm.v1.simple_kv_offload.cuda_mem_ops import pin_tensor

            pin_tensor(self.buffer)
            # Before the buffer itself is freed.
            weakref.finalize(
                self, torch.cuda.cudart().cudaHostUnregister, self.buffer.data_ptr()
            )
        self.row_bytes = width * dtype.itemsize
        self._free = np.arange(num_rows, dtype=np.int64)
        # Freed rows with the events after which they may be written again.
        self._pending: deque[tuple[list[torch.Event], np.ndarray]] = deque()
        self._lock = threading.Lock()

    def store(self, output: torch.Tensor) -> PooledEncoderOutput:
        num_rows = output.shape[0]
        with self._lock:
            rows = self._take(num_rows)
        # Runs of consecutive pool rows: output rows [lo, hi) go to pool row
        # rows[lo] onwards.
        lo = np.flatnonzero(np.diff(rows, prepend=-2) != 1)
        hi = np.concatenate((lo[1:], [num_rows]))[: len(lo)]
        for a, b in zip(lo.tolist(), hi.tolist()):
            start = int(rows[a])
            self.buffer[start : start + b - a].copy_(output[a:b], non_blocking=True)
        return PooledEncoderOutput(
            shape=(num_rows, output.shape[1]),
            dtype=output.dtype,
            run_starts=lo * self.row_bytes,
            run_ends=hi * self.row_bytes,
            run_addrs=self.buffer.data_ptr() + rows[lo] * self.row_bytes,
            pool=self,
            rows=rows,
        )

    def retain(self, output: PooledEncoderOutput) -> None:
        with self._lock:
            output.holders += 1

    def release(self, output: PooledEncoderOutput) -> None:
        """One holder lets go, after queueing its reads on the current
        stream."""
        key, event = _stream_key(), _stream_event()
        with self._lock:
            output.released[key] = event
            output.holders -= 1
            if output.holders == 0:
                # Every holder's reads, on whichever stream it read them.
                self._pending.append((list(output.released.values()), output.rows))

    def _take(self, num_rows: int) -> np.ndarray:
        """``num_rows`` free rows, ascending. Waits for freed rows still being
        read when the others are too few; the start-up sizing bounds what
        holders keep at once."""
        while self._pending and (
            len(self._free) < num_rows or all(e.query() for e in self._pending[0][0])
        ):
            events, rows = self._pending.popleft()
            if len(self._free) < num_rows:
                for event in events:
                    event.synchronize()
            self._free = np.concatenate((self._free, rows))
        if len(self._free) < num_rows:
            raise RuntimeError(
                f"The encoder output host pool has {len(self._free)} free rows "
                f"for an output of {num_rows}."
            )
        rows = np.sort(self._free[len(self._free) - num_rows :])
        self._free = self._free[: len(self._free) - num_rows]
        return rows


class EncoderCache:
    def __init__(self):
        # req_id -> MM features
        self.mm_features: dict[str, list[MultiModalFeatureSpec]] = {}
        # MM hash -> encoder outputs
        self.encoder_outputs: dict[str, torch.Tensor | HostEncoderOutput] = {}

    def add_request(
        self, req_id: str, mm_features: list[MultiModalFeatureSpec]
    ) -> None:
        self.mm_features[req_id] = mm_features

    def remove_request(self, req_id: str) -> None:
        self.mm_features.pop(req_id, None)

    def reset_mm_cache(self) -> None:
        """
        Clear the multi-modal cache that was used during profiling,
        but no longer needed during inference.
        """
        # TODO: Implement MM budget for encoder dummy run
        pass

    def reset_encoder_cache(self) -> None:
        """Clear the GPU-side encoder cache storing vision embeddings.

        This should be called when model weights are updated to ensure
        stale embeddings computed with old weights are not reused.
        """
        for output in self.encoder_outputs.values():
            release_encoder_output(output)
        self.encoder_outputs.clear()

    def free_encoder_cache(self, mm_hash: str) -> None:
        release_encoder_output(self.encoder_outputs.pop(mm_hash, None))


def release_encoder_output(output: object) -> None:
    if isinstance(output, PooledEncoderOutput):
        output.pool.release(output)
