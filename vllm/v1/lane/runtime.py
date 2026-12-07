# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The lane thread: runs a lane's work, taking turns between its jobs.

The thread lives inside one ``lane_scope``. Every TP rank gets the same jobs
in the same order. A job is a generator that runs one forward per step; the
thread steps its jobs in turn, oldest first, so a short prompt does not wait
for a long one to finish. Before each step the ranks agree on the newest job
any of them has received (``agree_max``) and wait for it, so every rank steps
the same job and lane collectives line up across ranks. A job ends on the same
step on every rank: its chunks follow tiers the ranks also agree on.

``submit`` records an event on the caller's (main) stream that the lane
stream waits for before the job's first step; a job is reported only after its
stream has synchronized. A job that raises is reported failed; it aborts the
lane's collectives, so the other jobs fail too (see ``vllm.v1.lane.jobs`` for
what the scheduler then does).
"""

from __future__ import annotations

import queue
import threading
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any

import torch

from vllm.distributed.device_communicators.peer_copy import PeerCopyError
from vllm.logger import init_logger
from vllm.v1.lane.jobs import LaneReport
from vllm.v1.lane.scope import RunnerScope, lane_scope

logger = init_logger(__name__)

__all__ = ["LaneRuntime"]


class _Stopped(Exception):
    pass


@dataclass(eq=False)
class _Job:
    job_id: int
    run: Callable[[], Iterator[None] | None]
    ready: torch.cuda.Event | None
    steps: Iterator[None] | None = None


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
        self._received = -1
        self._closed = False
        # Agrees with the other TP ranks' lanes on the largest of a value (on
        # the lane thread, inside the lane scope). Set by the lane once its
        # TP group exists; the identity for a single rank.
        self.agree_max: Callable[[int], int] = lambda value: value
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

    def submit(self, job_id: int, run: Callable[[], Iterator[None] | None]) -> None:
        """Queue job ``job_id``. ``run()`` runs it on the lane thread: as a
        generator, one forward per step, or whole when it returns None. Job
        IDs increase in submission order, the same on every rank."""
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
            self._serve_jobs()

    def _take(self, item: tuple[Any, ...] | None, jobs: deque[_Job]) -> bool:
        """Handle one queue item; False once the queue is closed."""
        if item is None:
            self._closed = True
            return False
        if item[0] == "call":
            _, fut, fn, args = item
            try:
                fut.set_result(fn(*args))
            except BaseException as e:  # noqa: BLE001
                fut.set_exception(e)
        else:
            _, job_id, run, ready = item
            jobs.append(_Job(job_id, run, ready))
            self._received = job_id
        return True

    def _serve_jobs(self) -> None:
        jobs: deque[_Job] = deque()
        self._received = -1
        self._closed = False
        # Once the queue is closed (shutdown) the jobs already taken still
        # run; the shutdown aborted the lane's collectives, so they end fast.
        while jobs or not self._closed:
            # Block for work only when no job is waiting for its next step.
            if not self._closed:
                try:
                    item = self._queue.get(block=not jobs)
                except queue.Empty:
                    pass
                else:
                    self._take(item, jobs)
                    continue
            # Every rank steps the same job: wait for the newest job any rank
            # has received, then step the oldest waiting one.
            try:
                newest = self.agree_max(self._received)
            except Exception as e:
                # The collectives were aborted (a job failed, or shutdown):
                # every rank's waiting jobs fail the same way.
                while jobs:
                    self._end(jobs.popleft(), e)
                continue
            while not self._closed and self._received < newest:
                self._take(self._queue.get(), jobs)
            if self._received >= newest:
                self._step(jobs)
            else:
                # Closed before the other ranks' jobs arrived here.
                while jobs:
                    self._end(jobs.popleft(), _Stopped("the lane stopped"))

    def _step(self, jobs: deque[_Job]) -> None:
        """Run the oldest waiting job's next forward."""
        job = jobs.popleft()
        error = None
        try:
            if job.steps is None:
                if self.stream is not None and job.ready is not None:
                    self.stream.wait_event(job.ready)
                steps = job.run()
                # A job that is not a generator runs whole in one step.
                job.steps = steps if isinstance(steps, Iterator) else iter(())
            next(job.steps)
        except StopIteration:
            pass
        except Exception as e:
            error = e
        else:
            jobs.append(job)
            return
        self._end(job, error)

    def _end(self, job: _Job, error: BaseException | None) -> None:
        """Report a job that finished (``error`` None) or failed."""
        if error is not None:
            close = getattr(job.steps, "close", None)
            if close is not None:
                # Runs the job's cleanup (its request leaves the runner).
                close()
            # A peer-copy timeout stays an error even while stopping.
            if isinstance(error, _Stopped) or (
                self._stopping
                and isinstance(error, PeerCopyError)
                and "timed out" not in str(error)
            ):
                logger.info(
                    "Lane %s: job %d stopped by shutdown (%s)",
                    self.scope.name,
                    job.job_id,
                    error,
                )
            else:
                logger.error(
                    "Lane %s: job %d failed",
                    self.scope.name,
                    job.job_id,
                    exc_info=error,
                )
        # Also after a failure: the request goes back to the main path, which
        # must not race with lane kernels still queued.
        if self.stream is not None:
            self.stream.synchronize()
        with self._cond:
            self._num_pending -= 1
            (self._finished if error is None else self._failed).add(job.job_id)
            self._cond.notify_all()
