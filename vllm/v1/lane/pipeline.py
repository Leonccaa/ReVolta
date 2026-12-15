# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Two lane threads pipelined on one compute stream (prefill_lane_config.
twin_pipeline).

The lane thread and the twin thread run alternate chunks of one job. One of
them holds the baton: only the holder queues work on the compute stream. At a
TP collective of the lane's group the holder takes the next ticket, hands the
baton to the other thread and runs the collective on the comm stream, in
ticket order, while the other thread queues its next segment; it then waits
for the baton to come back. Tickets follow the baton, so every rank runs the
same collectives in the same order.

A forward reads what the forward before it wrote at the same layer (its KV,
its recurrent state), so it must not get ahead of it there. How far each gets
between two collectives depends on the collectives each layer takes, which
token counts do not bound (a short forward may plan its work in more steps
than a long one). So each op that reads such state calls ``enter_layer``
first: the thread holds the baton until the forward before has entered a
later op, or ended.

From the MTP hidden-state store to the end of its chunk a thread keeps the
baton (``inline``): the MTP tail shares one hidden-state buffer between the
runners, so the other chunk must not reach its store meanwhile.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator
from typing import Any

import torch

from vllm.v1.lane.scope import scoped_get, scoped_set

__all__ = [
    "Baton",
    "PipelineAborted",
    "current_baton",
    "enter_layer",
    "keep_baton",
    "active",
    "set_baton",
]

# A pipelined job's forwards are running (PrefillLane._pipelined sets it
# around both lane threads'). While not, the hooks on the main path's
# collectives and MTP store return at once.
active = False


class PipelineAborted(RuntimeError):
    """The other thread of a pipelined job failed."""


class _Key:
    """Key of a thread's baton (vllm.v1.lane.scope state)."""


_KEY = _Key()


def set_baton(baton: Baton | None) -> None:
    """In each thread's own scope, around the job's forwards."""
    scoped_set(_KEY, "baton", baton)


def current_baton(comm: object) -> Baton | None:
    """The running pipelined job's baton if ``comm`` is its collectives'
    (callers first check ``active``)."""
    baton = scoped_get(_KEY, "baton")
    return baton if baton is not None and baton.comm is comm else None


def keep_baton() -> None:
    """At the MTP hidden-state store: in a pipelined job, this thread keeps
    the baton to the end of its chunk."""
    if not active:
        return
    baton = scoped_get(_KEY, "baton")
    if baton is not None:
        baton.inline()


def enter_layer() -> None:
    """At an op of a forward that reads what the forward before wrote at
    this layer, before it reads: in a pipelined job, wait until that forward
    has entered its next such op (Baton.enter_layer). Callers first check
    ``active``."""
    baton = scoped_get(_KEY, "baton")
    if baton is not None:
        baton.enter_layer()


class Baton:
    """See the module docstring. Seat 0 holds the baton first."""

    def __init__(
        self, comm: object, compute: torch.cuda.Stream, comm_stream: torch.cuda.Stream
    ) -> None:
        self.comm = comm
        self.compute = compute
        self.comm_stream = comm_stream
        self._cv = threading.Condition()
        self._holder = 0
        self._active = {0, 1}
        self._inline: set[int] = set()
        self._next_ticket = 0
        self._serving = 0
        # Forwards whose chunk ended (end_chunk), and the ops each has
        # entered (enter_layer).
        self._ended: set[int] = set()
        self._ops: dict[int, int] = {}
        self._error: BaseException | None = None
        self._local = threading.local()

    # Under self._cv.
    def _check(self) -> None:
        if self._error is not None:
            raise PipelineAborted("the other lane thread failed") from self._error

    # Under self._cv.
    def _wait(self, ready: Any) -> None:
        while True:
            self._check()
            if ready():
                return
            self._cv.wait()

    def _other(self, seat: int) -> int | None:
        return next((s for s in self._active if s != seat), None)

    @property
    def _seat(self) -> int:
        return self._local.seat

    @contextlib.contextmanager
    def seat(self, seat: int) -> Iterator[None]:
        """This thread's part of the job; leaving gives the baton away."""
        self._local.seat = seat
        self._local.depth = 0
        try:
            yield
        except BaseException as error:
            self.abort(error)
            raise
        finally:
            self.leave()

    @property
    def first_error(self) -> BaseException | None:
        """The error of the seat that failed first, if one did."""
        return self._error

    def abort(self, error: BaseException) -> None:
        with self._cv:
            if self._error is None:
                self._error = error
            self._cv.notify_all()

    def acquire(self, forward: int) -> None:
        """Before the job's ``forward``-th chunk: wait for the baton."""
        me = self._seat
        self._local.forward = forward
        with self._cv:
            self._wait(lambda: self._holder == me)

    def end_chunk(self, forward: int) -> None:
        """After a chunk (the job's ``forward``-th): hand the baton over
        (kept with no one to take it)."""
        me = self._seat
        with self._cv:
            self._ended.add(forward)
            self._inline.discard(me)
            other = self._other(me)
            if other is not None:
                self._holder = other
                self._cv.notify_all()

    def enter_layer(self) -> None:
        """At this forward's next op that reads the forward before's writes
        (see the module docstring), holding the baton: give it away until
        that forward has entered a later op or ended, then take it back."""
        me = self._seat
        forward = self._local.forward
        with self._cv:
            assert self._holder == me
            op = self._ops[forward] = self._ops.get(forward, 0) + 1
            before = forward - 1
            # The seat before hands the baton back at each of its
            # collectives: give it back until it is past this op.
            while (
                before >= 0
                and before not in self._ended
                and self._ops.get(before, 0) <= op
            ):
                # A seat that fails aborts before it leaves.
                self._check()
                other = self._other(me)
                assert other is not None and me not in self._inline
                self._holder = other
                self._cv.notify_all()
                self._wait(lambda: self._holder == me)

    def leave(self) -> None:
        me = self._seat
        with self._cv:
            self._active.discard(me)
            self._inline.discard(me)
            if self._holder == me and self._active:
                self._holder = next(iter(self._active))
                self._cv.notify_all()

    def inline(self) -> None:
        """Keep the baton through this chunk's collectives from here on."""
        self._inline.add(self._seat)

    def in_collective(self) -> bool:
        return getattr(self._local, "depth", 0) > 0

    def _take(self) -> int:
        # Under self._cv.
        ticket = self._next_ticket
        self._next_ticket += 1
        return ticket

    @contextlib.contextmanager
    def round(self) -> Iterator[None]:
        """Around a CPU-only round of ``comm`` (no tensors, no streams) by
        the thread holding the baton: in ticket order; it keeps the baton.

        A round confirms the next round number, which frees the staging slot
        of the round before last: the collectives before it (on the comm
        stream) must have finished reading their peers first, as a data
        round's publish waits for them."""
        me = self._seat
        with self._cv:
            assert self._holder == me, "a lane round without the baton"
            ticket = self._take()
            self._wait(lambda: self._serving == ticket)
        self.comm_stream.synchronize()
        self._local.depth = 1
        try:
            yield
        finally:
            self._local.depth = 0
            with self._cv:
                self._serving += 1
                self._cv.notify_all()

    @contextlib.contextmanager
    def collective(self, *tensors: torch.Tensor | None) -> Iterator[None]:
        """Around one collective of ``comm`` with these input/output
        tensors: it runs on the comm stream in ticket order. A tensor it
        returns must be record_stream'd on the compute stream."""
        if self.in_collective():  # one collective calling another
            yield
            return
        me = self._seat
        with self._cv:
            assert self._holder == me, "a lane collective without the baton"
            ticket = self._take()
            other = None if me in self._inline else self._other(me)
            handed = other is not None
            ready = torch.cuda.Event()
            ready.record(self.compute)
            if other is not None:
                self._holder = other
                self._cv.notify_all()
            self._wait(lambda: self._serving == ticket)
        self.comm_stream.wait_event(ready)
        for tensor in tensors:
            if tensor is not None and tensor.is_cuda:
                tensor.record_stream(self.comm_stream)
        self._local.depth = 1
        try:
            with torch.cuda.stream(self.comm_stream):
                yield
        finally:
            self._local.depth = 0
        done = torch.cuda.Event()
        done.record(self.comm_stream)
        with self._cv:
            self._serving += 1
            self._cv.notify_all()
            if handed:
                self._wait(lambda: self._holder == me)
        self.compute.wait_event(done)
