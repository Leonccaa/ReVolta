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
from typing import Any

import torch

from vllm.distributed.device_communicators.peer_copy import PeerCopyError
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
        self._stopping = False
        self._serving = False
        self._thread = threading.Thread(target=self._loop, name=name, daemon=True)
        self._thread.start()

    def call(self, fn: Callable[..., Any], *args: Any) -> Any:
        """Run ``fn(*args)`` on the lane thread and return its result.

        For setup and warm-up: the caller blocks, so nothing else runs
        meanwhile. Exceptions are re-raised in the caller. Not once the main
        path serves (``serve``): it must never wait for the lane thread to
        progress, since the lane's collectives wait for other ranks' lanes,
        and a main path held back by that can deadlock the GPUs.
        """
        assert not self._serving, "LaneRuntime.call blocks the main path"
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

    def serve(self) -> None:
        """Mark the start of serving: ``call`` is refused from now on."""
        self._serving = True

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

    def shutdown(self, stop_jobs: Callable[[], None] | None = None) -> None:
        """Finish the queued work and stop the thread.

        ``stop_jobs`` aborts the lane's peer-copy collectives so the running
        and queued jobs fail fast (the lane drops its work when the worker
        shuts down); the aborts they then raise are logged as stopped by the
        shutdown, not as errors. Any other failure keeps its traceback.
        """
        self._stopping = True
        if stop_jobs is not None:
            stop_jobs()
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
                _, job_id, run, ready = item
                failed = False
                try:
                    if stream is not None:
                        stream.wait_event(ready)
                    run()
                except Exception as e:
                    # A peer-copy timeout stays an error even while stopping.
                    if (
                        self._stopping
                        and isinstance(e, PeerCopyError)
                        and "timed out" not in str(e)
                    ):
                        logger.info(
                            "Lane %s: job %d stopped by shutdown (%s)",
                            self.scope.name,
                            job_id,
                            e,
                        )
                    else:
                        logger.exception(
                            "Lane %s: job %d failed", self.scope.name, job_id
                        )
                    failed = True
                # Also after a failure: the request goes back to the main
                # path, which must not race with lane kernels still queued.
                if stream is not None:
                    stream.synchronize()
                with self._cond:
                    self._num_pending -= 1
                    (self._failed if failed else self._finished).add(job_id)
                    self._cond.notify_all()
