# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The lane thread: runs a lane's work in submission order.

The thread lives inside one ``lane_scope``. Every TP rank gets the same jobs
in the same order and runs them one at a time, so lane collectives line up
across ranks. ``submit`` records an event on the caller's (main) stream that
the lane stream waits for; a job is reported only after its stream has
synchronized. A job that raises is reported failed and the queue goes on
(see ``vllm.v1.lane.jobs`` for what the scheduler then does).
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from concurrent.futures import Future
from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger
from vllm.v1.lane.jobs import LaneReport
from vllm.v1.lane.scope import RunnerScope, lane_scope

if TYPE_CHECKING:
    from vllm.v1.lane.jobs import LaneWriteHashes

logger = init_logger(__name__)

__all__ = ["LaneRuntime"]


class LaneRuntime:
    """One lane thread with an ordered queue of calls and jobs."""

    def __init__(
        self,
        scope: RunnerScope,
        *,
        workspace_manager: Any,
        name: str = "lane",
    ):
        self.scope = scope
        self.stream = scope.stream
        self._workspace_manager = workspace_manager
        self._queue: queue.SimpleQueue[tuple[Any, ...] | None] = queue.SimpleQueue()
        self._cond = threading.Condition()
        self._num_pending = 0
        self._finished: set[int] = set()
        self._failed: set[int] = set()
        self._replica_write_hashes: dict[int, LaneWriteHashes] | None = None
        self._thread = threading.Thread(target=self._loop, name=name, daemon=True)
        self._thread.start()

    def call(self, fn: Callable[..., Any], *args: Any) -> Any:
        """Run ``fn(*args)`` on the lane thread and return its result.

        For setup and warm-up: the caller blocks, so nothing else runs
        meanwhile. Exceptions are re-raised in the caller.
        """
        fut: Future[Any] = Future()
        self._queue.put(("call", fut, fn, args))
        return fut.result()

    def submit(
        self,
        job_id: int,
        run: Callable[[], None],
        replica_write_hashes: LaneWriteHashes | None = None,
    ) -> None:
        """Queue job ``job_id``; ``run()`` executes it on the lane thread."""
        ready = None
        if self.stream is not None:
            ready = torch.cuda.Event()
            ready.record()
        with self._cond:
            self._num_pending += 1
        self._queue.put(("job", job_id, run, ready, replica_write_hashes))

    def take_report(self, wait_s: float = 0.0) -> LaneReport:
        """Jobs completed since the last call.

        With ``wait_s``, wait up to that long for one when none has completed
        and some are still queued, so an engine with only lane work does not
        spin.
        """
        with self._cond:
            if wait_s and self._num_pending and not (self._finished or self._failed):
                self._cond.wait(wait_s)
            report = LaneReport(
                finished=self._finished,
                failed=self._failed,
                replica_write_hashes=self._replica_write_hashes,
            )
            self._finished, self._failed = set(), set()
            self._replica_write_hashes = None
        return report

    def shutdown(self) -> None:
        """Finish the queued work and stop the thread."""
        self._queue.put(None)
        self._thread.join()

    def _loop(self) -> None:
        stream = self.stream
        if stream is not None:
            torch.accelerator.set_device_index(stream.device)
        with (
            lane_scope(self.scope, workspace_manager=self._workspace_manager),
            torch.inference_mode(),
        ):
            while (item := self._queue.get()) is not None:
                if item[0] == "call":
                    _, fut, fn, args = item
                    try:
                        fut.set_result(fn(*args))
                    except BaseException as e:  # noqa: BLE001
                        fut.set_exception(e)
                    continue
                _, job_id, run, ready, replica_write_hashes = item
                failed = False
                try:
                    if stream is not None:
                        stream.wait_event(ready)
                    run()
                except Exception:
                    logger.exception("Lane %s: job %d failed", self.scope.name, job_id)
                    failed = True
                # Also after a failure: the request goes back to the main
                # path, which must not race with lane kernels still queued.
                if stream is not None:
                    stream.synchronize()
                with self._cond:
                    self._num_pending -= 1
                    (self._failed if failed else self._finished).add(job_id)
                    if replica_write_hashes is not None:
                        if self._replica_write_hashes is None:
                            self._replica_write_hashes = {}
                        self._replica_write_hashes[job_id] = replica_write_hashes
                    self._cond.notify_all()
