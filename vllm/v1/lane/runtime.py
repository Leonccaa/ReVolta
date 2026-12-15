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
what the scheduler then does). Shutdown aborts them the same way: the running
and queued jobs fail on every rank.
"""

from __future__ import annotations

import os
import queue
import threading
from collections import deque
from collections.abc import Callable, Generator
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any

import torch

from vllm.distributed.device_communicators.peer_copy import PeerCopyError
from vllm.logger import init_logger
from vllm.v1.lane.jobs import LaneReport
from vllm.v1.lane.scope import RunnerScope, lane_scope

# What a peer-copy error says when shutdown stopped the job (see _end).
_STOPS = ("was aborted", "stopped before receiving job")


def is_stop(error: BaseException) -> bool:
    """``error`` is what a lane job gets when shutdown stops it: the lane's
    group aborted or the lane stopped before the job. Other peer-copy errors
    (a timeout, a native error on an aborted group) are errors. Whether this
    rank is shutting down is the caller's to check."""
    return isinstance(error, PeerCopyError) and any(s in str(error) for s in _STOPS)


logger = init_logger(__name__)

__all__ = ["LaneRuntime"]


@dataclass(eq=False)
class _Job:
    job_id: int
    run: Callable[[], Generator[None, None, None]]
    ready: torch.cuda.Event | None
    steps: Generator[None, None, None] | None = None


def run_in_scope(
    scope: RunnerScope, workspace_manager: Any, body: Callable[[], None]
) -> None:
    """A lane thread's ``body``: on its stream's device, in its scope."""
    if scope.stream is not None:
        torch.accelerator.set_device_index(scope.stream.device)
    with (
        lane_scope(scope, workspace_manager=workspace_manager),
        torch.inference_mode(),
    ):
        body()


def run_call(fut: Future[Any], fn: Callable[..., Any], args: tuple[Any, ...]) -> None:
    """Run a call handed to a lane thread; its result or error goes to ``fut``."""
    try:
        fut.set_result(fn(*args))
    except BaseException as e:  # noqa: BLE001
        fut.set_exception(e)


class LaneRuntime:
    """One lane thread with an ordered queue of calls and jobs.

    Every rank leaves its jobs together only through the abort of the lane's
    peer-copy collectives. With ``comm_backend="nccl"`` (a comparison mode)
    the abort does not stop them: after a failure on one rank only, the other
    ranks may go on to a collective that rank never joins, as the per-chunk
    tier agreement could before the lane took turns.
    """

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
        # Installed before serving. Called on the lane thread after publication,
        # outside the condition so the consumer can take the report.
        self.on_completion: Callable[[], None] | None = None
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

    @property
    def has_pending(self) -> bool:
        """Local snapshot for choosing how to wait, not a completion signal."""
        return self._num_pending > 0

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

    def submit(
        self, job_id: int, run: Callable[[], Generator[None, None, None]]
    ) -> None:
        """Queue job ``job_id``. ``run()`` returns a generator the lane thread
        steps, one forward per step. Job IDs increase in submission order, the
        same on every rank."""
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
        """Stop the thread; the lane drops the work it has.

        ``stop_jobs`` aborts the lane's peer-copy collectives, so the running
        and queued jobs fail on every rank and each rank's thread exits; the
        aborts they then raise are logged as stopped by the shutdown, not as
        errors. Any other failure keeps its traceback.
        """
        self._stopping = True
        if stop_jobs is not None:
            stop_jobs()
        self._queue.put(None)
        self._thread.join()

    def _loop(self) -> None:
        run_in_scope(self.scope, self._workspace_manager, self._serve_jobs)

    def _take(self, item: tuple[Any, ...] | None, jobs: deque[_Job]) -> None:
        """Handle one queue item; None closes the queue."""
        if item is None:
            self._closed = True
            return
        if item[0] == "call":
            run_call(*item[1:])
        else:
            _, job_id, run, ready = item
            jobs.append(_Job(job_id, run, ready))
            self._received = job_id

    def _serve_jobs(self) -> None:
        jobs: deque[_Job] = deque()
        # Once the queue is closed (shutdown) the jobs already taken fail: the
        # shutdown aborted the lane's collectives, so the next agreement
        # raises on every rank.
        while jobs or not self._closed:
            # Block for work only when no job is waiting for its next step.
            if not self._closed:
                try:
                    item = self._queue.get(block=not jobs)
                except queue.Empty:
                    pass
                else:
                    self._take(item, jobs)
                    # Else the last job's request outlives it while the lane waits.
                    del item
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
            # Wait for the newest job, unless this rank's worker shut down
            # before it was submitted here: then the jobs taken fail, as the
            # other ranks' do once the shutdown aborts the lane's collectives.
            while not self._closed and self._received < newest:
                self._take(self._queue.get(), jobs)
            if self._received < newest:
                stopped = PeerCopyError(
                    f"lane {self.scope.name} stopped before receiving job {newest}"
                )
                while jobs:
                    self._end(jobs.popleft(), stopped)
                continue
            self._step(jobs)

    def _step(self, jobs: deque[_Job]) -> None:
        """Run the oldest waiting job's next forward."""
        job = jobs.popleft()
        error = None
        try:
            if job.steps is None:
                if self.stream is not None:
                    self.stream.wait_event(job.ready)
                job.steps = job.run()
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
            if job.steps is not None:
                # Runs the job's cleanup (its request leaves the runner).
                job.steps.close()
            if self._stopping and is_stop(error):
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
        # Also after a failure: no lane kernel is still queued once the job
        # is reported.
        sync_error = None
        if self.stream is not None:
            try:
                self.stream.synchronize()
            except Exception as e:
                sync_error = e
        with self._cond:
            self._num_pending -= 1
            failed = error is not None or sync_error is not None
            (self._failed if failed else self._finished).add(job.job_id)
            self._cond.notify_all()
        try:
            if self.on_completion is not None:
                self.on_completion()
        finally:
            if sync_error is not None:
                # A CUDA error that outlives the job (an illegal address:
                # every later CUDA call fails the same way). The lane thread
                # cannot go on: exit this worker, as the lane's watchdog
                # does, rather than leave the engine waiting for jobs no
                # thread runs. Also when reporting the job failed.
                logger.critical(
                    "Lane %s: synchronizing after job %d failed: %r. "
                    "Exiting this worker.",
                    self.scope.name,
                    job.job_id,
                    sync_error,
                )
                os._exit(70)
