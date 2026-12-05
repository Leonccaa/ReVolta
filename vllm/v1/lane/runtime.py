# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The lane thread: runs a lane's work in submission order.

A lane runs on its own thread inside one ``lane_scope`` for the thread's whole
life, so everything it executes sees the lane's forward context, workspace
manager, lane collectives (TP, and DCP when DCP > 1) and SM-partition stream.
The runtime knows nothing about prefill; ``vllm.v1.lane.prefill`` builds on it.

Ordering. Every TP rank receives the same jobs in the same order (they arrive
in the same ``SchedulerOutput``) and this thread runs them strictly in that
order, one at a time, so the lane's collectives line up across ranks without
any extra coordination.

Stream ordering. ``submit`` records an event on the caller's current stream
(the main stream, right after the main thread zeroed the job's new blocks);
the lane stream waits for it before the job starts. A job is reported only
after ``stream.synchronize()``: everything it wrote is on the device before
the scheduler hands the request back to the main path.

Failures. A job that raises is logged and reported as failed, and the thread
goes on with the next job, so the failing rank never stalls the queue. The
scheduler returns the request to the normal path once every rank has
reported. Exceptions that come from the job itself (shapes, a buffer the
warm-up did not reserve, ...) are raised by every rank at the same point,
before the same collective, so the ranks stay in step. If one rank raised
alone in the middle of a job, its peers would wait in the lane's NCCL
collective: lane collectives use pynccl, which has no timeout, so they wait
until the process is restarted, that job is never reported by them, and the
request stays waiting for the lane. That only happens through a bug in our
own code; the failing rank's log names the job.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.v1.lane.jobs import LaneReport
from vllm.v1.lane.scope import RunnerScope, lane_scope

logger = init_logger(__name__)

__all__ = ["LaneRuntime"]


class LaneRuntime:
    """One lane thread with an ordered queue of calls and jobs."""

    def __init__(
        self,
        scope: RunnerScope,
        *,
        workspace_manager: Any | None = None,
        lane_collectives: bool = True,
        name: str = "lane",
    ):
        self.scope = scope
        self.stream = scope.stream
        self._workspace_manager = workspace_manager
        self._lane_collectives = lane_collectives
        self._queue: queue.SimpleQueue[tuple[Any, ...] | None] = queue.SimpleQueue()
        self._cond = threading.Condition()
        self._num_pending = 0
        self._finished: set[int] = set()
        self._failed: set[int] = set()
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

    def submit(self, job_id: int, run: Callable[[], None]) -> None:
        """Queue job ``job_id``; ``run()`` executes it on the lane thread."""
        ready = None
        if self.stream is not None:
            ready = torch.cuda.Event()
            ready.record()
        with self._cond:
            self._num_pending += 1
        self._queue.put(("job", job_id, run, ready))

    def take_report(self, wait_s: float = 0.0) -> LaneReport:
        """Jobs completed since the last call.

        With ``wait_s``, wait up to that long for one when none has completed
        and some are still queued, so an engine with only lane work does not
        spin.
        """
        with self._cond:
            if wait_s and self._num_pending and not (self._finished or self._failed):
                self._cond.wait(wait_s)
            report = LaneReport(finished=self._finished, failed=self._failed)
            self._finished, self._failed = set(), set()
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
            lane_scope(
                self.scope,
                workspace_manager=self._workspace_manager,
                lane_collectives=self._lane_collectives,
            ),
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
                _, job_id, run, ready = item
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
                    self._cond.notify_all()
