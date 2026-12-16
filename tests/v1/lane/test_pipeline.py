# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The baton of pipelined lane jobs (CPU only: fake streams and events)."""

import contextlib
import math
import random
import threading
import time
from types import SimpleNamespace as NS
from typing import Any

import pytest
import torch

from vllm.v1.lane import pipeline as lp
from vllm.v1.lane import scope as ls


@pytest.fixture
def should_do_global_cleanup_after_test() -> bool:
    return False  # CPU-only tests


class FakeEvent:
    def record(self, stream=None):
        self.stream = stream


class FakeStream:
    def __init__(self, name):
        self.name = name
        self.waits = []
        self.syncs = 0

    def synchronize(self):
        self.syncs += 1

    def wait_event(self, event):
        self.waits.append(event.stream.name)


@pytest.fixture
def fake_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())


def _baton(comm=None, alone=False):
    baton = lp.Baton(comm, FakeStream("compute"), FakeStream("comm"))
    if alone:  # the twin's seat already left: collectives keep the baton
        baton._active.discard(1)
    return baton


def _run_job(baton, spans, segments, log, *, inline_from=None, fail=None):
    """Both seats' chunks: each chunk has ``segments`` segments, each ending
    in a collective; from segment ``inline_from`` on, the chunk keeps the
    baton (its MTP tail)."""
    errors = {}

    def seat(s):
        try:
            with baton.seat(s):
                for n in range(s, spans, 2):
                    baton.acquire(n)
                    for k in range(segments):
                        assert baton._holder == s, "compute without the baton"
                        if (n, k) == fail:
                            raise ValueError("boom")
                        if inline_from is not None and k == inline_from:
                            baton.inline()
                        log.append(("compute", n, k))
                        with baton.collective(torch.zeros(1)):
                            # The collective blocks this thread a while.
                            time.sleep(random.random() * 1e-3)
                            log.append(("comm", n, k))
                    baton.end_chunk(n)
        except BaseException as e:  # noqa: BLE001
            errors[s] = e

    threads = [threading.Thread(target=seat, args=(s,)) for s in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
        assert not t.is_alive(), "pipelined job hung"
    return errors


def test_tickets_follow_the_baton_on_every_run(fake_cuda):
    orders = set()
    for _ in range(10):
        baton, log = _baton(), list[tuple[str, int, int]]()
        assert _run_job(baton, spans=5, segments=4, log=log) == {}
        comm = [(n, k) for kind, n, k in log if kind == "comm"]
        compute = [(n, k) for kind, n, k in log if kind == "compute"]
        orders.add(tuple(comm))
        # Collectives run in the order their segments were queued.
        assert comm == compute
        # A chunk's segment never comes before the chunk ahead's.
        for n, k in compute:
            if n:
                assert compute.index((n - 1, k)) < compute.index((n, k))
        # Each collective made the compute stream wait for it.
        assert baton.compute.waits == ["comm"] * len(comm)
    # The same order whatever the threads' timing: every rank agrees.
    assert len(orders) == 1
    order = next(iter(orders))
    # Two chunks in flight alternate.
    assert order[:4] == ((0, 0), (1, 0), (0, 1), (1, 1))


def test_mtp_tail_keeps_the_baton(fake_cuda):
    baton, log = _baton(), list[tuple[str, int, int]]()
    assert _run_job(baton, spans=2, segments=4, log=log, inline_from=2) == {}
    compute = [(n, k) for kind, n, k in log if kind == "compute"]
    # Chunk 0 runs segments 2-3 back to back, then chunk 1 catches up.
    assert compute == [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3)]


def test_a_failed_thread_aborts_the_other(fake_cuda):
    baton = _baton()
    errors = _run_job(baton, spans=4, segments=3, log=[], fail=(1, 1))
    assert isinstance(errors[1], ValueError)
    assert isinstance(errors[0], lp.PipelineAborted)


def test_a_seat_that_failed_and_left_aborts_the_others_layer_wait(fake_cuda):
    # Seat 0 gives the baton to seat 1 at a collective (forward 0 has not
    # entered its next layer), then fails in it (shutdown's abort): it aborts
    # and leaves. Seat 1, on with forward 1, enters a layer: it is aborted
    # too, not stuck on the seat that left.
    baton = _baton()
    handed, left = threading.Event(), threading.Event()
    out = {}

    def seat0():
        try:
            with baton.seat(0):
                baton.acquire(0)
                with baton.collective():
                    assert handed.wait(10)
                    raise ValueError("the group was aborted")
        except ValueError:
            left.set()

    def seat1():
        try:
            with baton.seat(1):
                baton.acquire(1)
                handed.set()
                assert left.wait(10)
                baton.enter_layer()
        except BaseException as e:  # noqa: BLE001
            out[1] = e

    threads = [threading.Thread(target=seat0), threading.Thread(target=seat1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert isinstance(out.get(1), lp.PipelineAborted)


def test_peer_copy_collectives_take_tickets(monkeypatch, fake_cuda):
    from vllm.distributed.device_communicators.peer_copy import PeerCopyCommunicator

    scope = ls.RunnerScope(name="lane")
    monkeypatch.setattr(ls._local, "scope", scope, raising=False)
    comm = NS(native=False, _all_reduce_into=lambda x, out: out.copy_(x * 2))
    # Alone: its collectives keep the baton.
    baton = _baton(comm, alone=True)
    monkeypatch.setattr(lp, "active", True)
    lp.set_baton(baton)
    # The output is allocated on the caller's (compute) stream, before the
    # collective, which writes into it on the comm stream.
    allocated_in_collective = []
    empty_like = torch.empty_like

    def tracked(*args, **kwargs):
        allocated_in_collective.append(baton.in_collective())
        return empty_like(*args, **kwargs)

    monkeypatch.setattr(torch, "empty_like", tracked)
    with baton.seat(0):
        out = PeerCopyCommunicator.all_reduce(comm, torch.ones(4))
        torch.testing.assert_close(out, torch.full((4,), 2.0))
        assert baton._next_ticket == baton._serving == 1
        assert allocated_in_collective == [False]
        # Another group's collectives (DCP) are not the baton's.
        PeerCopyCommunicator.all_reduce(
            NS(native=False, _all_reduce_into=lambda x, out: out.copy_(x)),
            torch.ones(4),
        )
        assert baton._next_ticket == 1
        # A round of the baton's group outside its collectives would order
        # differently on each rank.
        with pytest.raises(RuntimeError, match="outside a pipelined lane"):
            PeerCopyCommunicator._check_round(comm)
    lp.set_baton(None)
    assert lp.current_baton(comm) is None


@pytest.mark.parametrize(
    "world, pairwise, device_staging",
    [(2, True, True), (4, True, True), (4, True, False), (4, False, True)],
)
@pytest.mark.parametrize("method", ["all_gather", "reduce_scatter"])
@pytest.mark.parametrize(
    "shape, dim",
    [
        ((4, 6), 0),  # rows one after another: written in place
        ((1, 4, 6), -1),  # sizes 1 before dim: in place
        ((2, 3, 4), -1),  # not in place (e.g. MTP's dim -1 gather)
        ((2, 4, 6), 1),
        # Sizes 1 after dim: the output keeps the plain contiguous strides.
        ((2, 1), 1),
        ((4, 1, 3), 1),
        ((3, 4), 1),
    ],
)
def test_a_pipelined_collective_into_a_new_output_matches_the_method(
    monkeypatch, fake_cuda, world, pairwise, device_staging, method, shape, dim
):
    # _INTO_NEW: in a pipelined job, all_gather and reduce_scatter write into
    # an output allocated first, with the method's shape and values and plain
    # contiguous strides. What runs on the comm stream gets contiguous rows
    # and any required scratch. Rank r holds the input + r.
    from vllm.distributed.device_communicators.peer_copy import PeerCopyCommunicator

    def gather_rows(input_, out):
        assert input_.is_contiguous() and out.is_contiguous()
        for r, row in enumerate(out.view(world, -1)):
            row.copy_(input_.reshape(-1) + r)

    works: list[torch.Tensor | None] = []

    def reduce_scatter_rows(parts, out, work=None):
        assert parts.is_contiguous() and out.is_contiguous()
        works.append(work)
        if work is not None:
            assert work.shape == parts.shape
        out.view(-1).copy_(parts[0] * world + sum(range(world)))

    comm = NS(
        native=False,
        world_size=world,
        rank=0,
        pairwise_min_bytes=0 if pairwise else -1,
        _device_staging=device_staging,
        _gather_rows=gather_rows,
        _reduce_scatter_rows=reduce_scatter_rows,
        _writes_in_place=PeerCopyCommunicator._writes_in_place,
    )
    comm._pairwise = lambda n: PeerCopyCommunicator._pairwise(comm, n)
    comm._check_scatter = lambda *a: PeerCopyCommunicator._check_scatter(comm, *a)
    comm.all_gather = lambda *a: PeerCopyCommunicator.all_gather(comm, *a)
    comm.reduce_scatter = lambda *a: PeerCopyCommunicator.reduce_scatter(comm, *a)
    x = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
    if method == "reduce_scatter" and shape[dim] % world:
        pytest.skip("not divisible")
    want = getattr(PeerCopyCommunicator, method)(comm, x, dim)
    works.clear()

    # The out variants' fallback (a new tensor on the comm stream) is not
    # taken.
    def no_fallback(*args):
        raise AssertionError("out variant fell back to a new tensor")

    comm.all_gather = comm.reduce_scatter = no_fallback
    scope = ls.RunnerScope(name="lane")
    monkeypatch.setattr(ls._local, "scope", scope, raising=False)
    baton = _baton(comm, alone=True)
    # What the collective hands the baton (record_stream on the comm stream).
    handed: list[tuple] = []
    collective = baton.collective

    def recorded(*tensors):
        handed.append(tensors)
        return collective(*tensors)

    monkeypatch.setattr(baton, "collective", recorded)
    monkeypatch.setattr(lp, "active", True)
    lp.set_baton(baton)
    try:
        with baton.seat(0):
            got = getattr(PeerCopyCommunicator, method)(comm, x, dim)
    finally:
        lp.set_baton(None)
    if method == "reduce_scatter":
        # Only the four-rank host case here needs separate partial sums.
        assert len(works) == 1
        assert (works[0] is not None) == (
            world == 4 and pairwise and not device_staging
        )
        if works[0] is not None:
            # (The rows get a view of it.)
            ptr = works[0].data_ptr()
            assert any(t is not None and t.data_ptr() == ptr for t in handed[0])
    assert got.shape == want.shape
    assert got.stride() == torch.empty(want.shape).stride()
    torch.testing.assert_close(got, want)
    assert baton._next_ticket == baton._serving >= 1


def test_a_pipelined_all_reduce_into_a_new_output_has_plain_strides(
    monkeypatch, fake_cuda
):
    # An input of sizes 1 with other strides than the plain ones (still
    # contiguous): the output has the plain strides.
    from vllm.distributed.device_communicators.peer_copy import PeerCopyCommunicator

    scope = ls.RunnerScope(name="lane")
    monkeypatch.setattr(ls._local, "scope", scope, raising=False)
    comm = NS(native=False, _all_reduce_into=lambda x, out: out.copy_(x * 2))
    baton = _baton(comm, alone=True)
    monkeypatch.setattr(lp, "active", True)
    lp.set_baton(baton)
    x = torch.arange(4.0).reshape(4, 1).t()
    assert x.is_contiguous() and x.stride() != (4, 1)
    try:
        with baton.seat(0):
            got = PeerCopyCommunicator.all_reduce(comm, x)
    finally:
        lp.set_baton(None)
    assert got.stride() == (4, 1)
    torch.testing.assert_close(got, x * 2)


def _rank_job(all_reduce_s: float, all_to_all_s: float) -> list[str]:
    """One rank of a pipelined job on the Python peer-copy path: each segment
    ends in an all_reduce and an all_to_all of the lane's group. Returns the
    group's rounds in the order they started on this rank. The delays hold
    each collective a while before its round starts: one thread's all_reduce
    and the other's next collective then race, and a rank slow in one and a
    rank slow in the other would start them in opposite orders."""
    from vllm.distributed.device_communicators.peer_copy import PeerCopyCommunicator

    rounds: list[str] = []
    comm = NS(native=False, world_size=2, rank=0)

    def all_reduce_into(x, out):
        time.sleep(all_reduce_s)
        PeerCopyCommunicator._check_round(comm)
        rounds.append(f"all_reduce {int(x[0])}")
        out.copy_(x)

    def exchange_parts(parts):
        time.sleep(all_to_all_s)
        PeerCopyCommunicator._check_round(comm)
        rounds.append(f"all_to_all {int(parts[0, 0])}")
        yield 0, parts.shape[1], parts

    comm._all_reduce_into = all_reduce_into
    comm._exchange_parts = exchange_parts
    comm._pull = lambda pairs: [dst.copy_(src) for dst, src in pairs]
    comm._mark = lambda t: None
    baton = _baton(comm)
    errors = {}

    def seat(s):
        ls._local.scope = ls.RunnerScope(name=f"seat {s}")
        lp.set_baton(baton)
        try:
            with baton.seat(s):
                for n in range(s, 4, 2):
                    baton.acquire(n)
                    for k in range(3):
                        tag = torch.full((4,), float(10 * n + k))
                        PeerCopyCommunicator.all_reduce(comm, tag)
                        PeerCopyCommunicator.all_to_all(comm, torch.empty(4), tag)
                    baton.end_chunk(n)
        except BaseException as e:  # noqa: BLE001
            errors[s] = e
        finally:
            lp.set_baton(None)
            del ls._local.scope

    threads = [threading.Thread(target=seat, args=(s,)) for s in (0, 1)]
    lp.active = True
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
            assert not t.is_alive(), "pipelined job hung"
    finally:
        lp.active = False
    assert errors == {}, errors
    return rounds


def test_every_round_of_the_lane_group_follows_the_tickets(fake_cuda):
    # Each rank's group waits in round r for the other ranks' round r: rounds
    # that start in a different order on two ranks deadlock them (or mix
    # different collectives). The QSA index merge's all_to_all on the lane's
    # TP group did, until it took a ticket like the other collectives.
    one, other = _rank_job(10e-3, 0.0), _rank_job(0.0, 10e-3)
    assert one == other
    assert len(one) == 4 * 3 * 2


def test_a_native_round_outside_the_tickets_raises(monkeypatch, fake_cuda):
    from vllm.distributed.device_communicators.peer_copy import PeerCopyCommunicator

    monkeypatch.setattr(ls._local, "scope", ls.RunnerScope(name="lane"), raising=False)
    comm = NS(native=True, aborted=False)
    comm._check_round = lambda: PeerCopyCommunicator._check_round(comm)
    baton = _baton(comm, alone=True)
    monkeypatch.setattr(lp, "active", True)
    lp.set_baton(baton)
    comm._header, comm.rank, comm.timeout_s, comm.capacity = 0, 0, 1.0, 0
    with baton.seat(0):
        # The native path rendezvouses inside the op, past _confirm.
        with pytest.raises(RuntimeError, match="outside a pipelined lane"):
            PeerCopyCommunicator._call_native(comm, lambda *a: None)
        with baton.collective():
            assert PeerCopyCommunicator._call_native(comm, lambda *a: "ran") == "ran"
    lp.set_baton(None)


def _seat_job(
    load_at: int | None,
    spans: int = 7,
    tier: int = 0,
    sizes: list[int] | None = None,
    events: list | None = None,
    layers: int = 1,
    per_layer: list[list[int]] | None = None,
) -> tuple[list[int], int, int]:
    """Both seats of PrefillLane._pipeline_seat over ``spans`` forwards (of
    ``sizes``, two by default: a forward's collectives per layer, over
    ``layers`` layers) on ``tier`` of two; the main path gets load (or,
    on the restricted tier, goes idle) when forward ``load_at`` starts.
    Returns the forwards run, the stop and the load rounds taken;
    ``events`` gets each forward's start and end, when it queues each layer
    ("layer", forward, layer), past the layer's enter_layer, and when the
    layer's last collective returned ("done", forward, layer). With
    ``per_layer``, forward n takes ``per_layer[n][layer]`` collectives at
    each layer instead."""
    from vllm.distributed.device_communicators.peer_copy import PeerCopyCommunicator
    from vllm.v1.lane.prefill import PrefillLane

    comm = NS()
    baton = _baton(comm)
    ran: list[int] = []
    rounds = []

    def agree_max(value):
        # A round of the lane's group: only inside a ticket.
        PeerCopyCommunicator._check_round(comm)
        rounds.append(value)
        return value

    lane = NS(
        main_load=tier,
        _chunk_in_flight=None,
        _twin_in_flight=None,
        _agree_max=agree_max,
        _tier=lambda load: min(load, 1),
    )
    sizes = sizes or [2] * spans
    bounds = [0]
    for size in sizes:
        bounds.append(bounds[-1] + size)
    spans_ = list(zip(bounds[:-1], bounds[1:]))
    log = events if events is not None else []

    def run_chunk(new_req, lo, hi, fresh=False):
        n = bounds.index(lo)
        assert fresh == (n > 0)
        if n == load_at:
            lane.main_load = 1 - tier
        ran.append(n)
        log.append(("start", n))
        for layer in range(layers):
            lp.enter_layer()
            log.append(("layer", n, layer))
            count = hi - lo if per_layer is None else per_layer[n][layer]
            for _ in range(count):
                with baton.collective(torch.zeros(1)):
                    time.sleep(random.random() * 1e-3)
            log.append(("done", n, layer))
        log.append(("end", n))

    job = NS(job_id=0, new_req=NS(num_computed_tokens=0))
    stop = [spans]
    errors = {}

    def seat(s):
        ls._local.scope = ls.RunnerScope(name=f"seat {s}")
        runner = NS(model_state=NS(), run_chunk=run_chunk)
        try:
            PrefillLane._pipeline_seat(
                lane, runner, s, baton, job, spans_, None, stop, tier
            )
        except BaseException as e:  # noqa: BLE001
            errors[s] = e
        finally:
            del ls._local.scope

    threads = [threading.Thread(target=seat, args=(s,)) for s in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
        assert not t.is_alive(), "pipelined job hung"
    assert errors == {}, errors
    assert baton._next_ticket == baton._serving
    # Every load round first waited for the collectives before it.
    assert baton.comm_stream.syncs == len(rounds)
    return sorted(ran), stop[0], len(rounds)


def test_the_pipeline_stops_when_the_main_path_gets_load(fake_cuda):
    # Load from forward 2 on: forward 3 (the twin's) and on go to the caller,
    # a forward at a time on the tier the load takes; both seats stop.
    for _ in range(5):
        ran, stop, rounds = _seat_job(load_at=2)
        assert (ran, stop, rounds) == ([0, 1, 2], 3, 3)
    ran, stop, rounds = _seat_job(load_at=0)
    assert (ran, stop) == ([0], 1)
    # No load: every forward pipelined, one ticketed round before each later one.
    ran, stop, rounds = _seat_job(load_at=None)
    assert (ran, stop, rounds) == (list(range(7)), 7, 6)


def test_a_restricted_tier_pipeline_stops_when_the_main_path_goes_idle(fake_cuda):
    # With load the segment runs on the restricted tier; the main path idle
    # from forward 2 on gives the full tier to forward 3 and on.
    for _ in range(5):
        ran, stop, rounds = _seat_job(load_at=2, tier=1)
        assert (ran, stop, rounds) == ([0, 1, 2], 3, 3)
    ran, stop, _ = _seat_job(load_at=None, tier=1)
    assert (ran, stop) == (list(range(7)), 7)


def _ranks_job(
    load_at: list[int | None], spans: int = 7, tier: int = 0
) -> list[tuple[list[int], int, list[int]]]:
    """Both seats of PrefillLane._pipeline_seat on each of len(``load_at``)
    ranks, each rank with its own baton; rank r's main path changes load
    (as in _seat_job) when its forward ``load_at[r]`` starts, so the ranks
    see the change at different times. The load rounds go through one
    agree_max of all ranks: the k-th call of every rank gets the largest
    value of the k-th calls. Returns each rank's forwards run, stop and
    agreed values."""
    from vllm.distributed.device_communicators.peer_copy import PeerCopyCommunicator
    from vllm.v1.lane.prefill import PrefillLane

    ranks = len(load_at)
    cond = threading.Condition()
    calls = [0] * ranks
    values: dict[int, dict[int, int]] = {}
    errors = {}
    out = []

    def rank_job(rank):
        comm = NS()
        baton = _baton(comm)
        ran: list[int] = []
        agreed: list[int] = []

        def agree_max(value):
            PeerCopyCommunicator._check_round(comm)
            with cond:
                k = calls[rank]
                calls[rank] += 1
                values.setdefault(k, {})[rank] = value
                cond.notify_all()
                assert cond.wait_for(lambda: len(values[k]) == ranks, timeout=10), (
                    f"rank {rank}: round {k} not taken by every rank"
                )
                agreed.append(max(values[k].values()))
                return agreed[-1]

        lane = NS(
            main_load=tier,
            _chunk_in_flight=None,
            _twin_in_flight=None,
            _agree_max=agree_max,
            _tier=lambda load: min(load, 1),
        )
        spans_ = [(2 * n, 2 * n + 2) for n in range(spans)]

        def run_chunk(new_req, lo, hi, fresh=False):
            n = lo // 2
            if n == load_at[rank]:
                lane.main_load = 1 - tier
            ran.append(n)
            for _ in range(2):
                with baton.collective(torch.zeros(1)):
                    time.sleep(random.random() * 1e-3)

        job = NS(job_id=0, new_req=NS(num_computed_tokens=0))
        stop = [spans]

        def seat(s):
            ls._local.scope = ls.RunnerScope(name=f"rank {rank} seat {s}")
            runner = NS(model_state=NS(), run_chunk=run_chunk)
            try:
                PrefillLane._pipeline_seat(
                    lane, runner, s, baton, job, spans_, None, stop, tier
                )
            except BaseException as e:  # noqa: BLE001
                errors[rank, s] = e
            finally:
                del ls._local.scope

        threads = [threading.Thread(target=seat, args=(s,)) for s in (0, 1)]
        return threads, (ran, stop, agreed)

    threads = []
    for rank in range(ranks):
        rank_threads, result = rank_job(rank)
        threads += rank_threads
        out.append(result)
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
        assert not t.is_alive(), "pipelined job hung"
    assert errors == {}, errors
    return [(sorted(ran), stop[0], agreed) for ran, stop, agreed in out]


@pytest.mark.parametrize(
    "tier, load_at, ran, stop",
    [
        # One rank sees load from its forward 2, the other from forward 4:
        # both stop at the first round after either saw it.
        (0, [2, 4], [0, 1, 2], 3),
        (0, [4, 2], [0, 1, 2], 3),
        # Only one rank sees load: both stop.
        (0, [None, 1], [0, 1], 2),
        # On the restricted tier both must see the main path idle: a rank
        # still loaded keeps both on the tier until it is idle too.
        (1, [2, 4], [0, 1, 2, 3, 4], 5),
        (1, [2, None], list(range(7)), 7),
        (0, [None, None], list(range(7)), 7),
    ],
)
def test_ranks_seeing_the_load_at_different_times_take_the_same_segment(
    fake_cuda, monkeypatch, tier, load_at, ran, stop
):
    # As in a pipelined job: each load round must run in a ticketed round.
    monkeypatch.setattr(lp, "active", True)
    for _ in range(3):
        results = _ranks_job(load_at, tier=tier)
        # The same forwards, stop and agreed load rounds on every rank.
        assert all(r == results[0] for r in results), results
        assert results[0][:2] == (ran, stop)
        assert len(results[0][2]) == min(stop, 6)


def test_a_forward_with_fewer_collectives_waits_for_the_one_before(fake_cuda):
    # With one layer, forward 3 would reach it ahead of forward 2 (fewer
    # collectives): it waits for forward 2 to end there.
    for _ in range(5):
        events: list = []
        ran, stop, _ = _seat_job(None, spans=4, sizes=[6, 6, 6, 2], events=events)
        assert (ran, stop) == ([0, 1, 2, 3], 4)
        assert events.index(("end", 2)) < events.index(("layer", 3, 0))
        # Forwards of one size still overlap.
        assert events.index(("start", 1)) < events.index(("end", 0))


def test_each_forward_enters_a_layer_after_the_one_before_left_it(fake_cuda):
    # A forward reads the layer's KV and state that the one before writes:
    # it must enter each layer after that one's last collective there,
    # whatever the collectives each takes per layer (a shorter forward may
    # take more, or fewer, and not at every layer alike).
    cases: list[dict[str, Any]] = [
        dict(sizes=[1, 3, 3, 3]),
        dict(sizes=[3, 3, 1]),
        dict(sizes=[2, 2, 3, 1]),
        dict(sizes=[3, 1, 2, 3]),
        dict(sizes=[3, 3, 3], per_layer=[[1, 4, 1, 1], [1, 1, 1, 1], [4, 1, 4, 1]]),
        dict(sizes=[3, 3, 3], per_layer=[[1, 1, 1, 1], [1, 4, 1, 4], [1, 1, 1, 1]]),
    ]
    for case in cases:
        sizes = case["sizes"]
        for _ in range(3):
            events: list = []
            ran, _, _ = _seat_job(
                None, spans=len(sizes), events=events, layers=4, **case
            )
            assert ran == list(range(len(sizes)))
            at = {e: k for k, e in enumerate(events)}
            for n in range(1, len(sizes)):
                for layer in range(4):
                    assert at[("done", n - 1, layer)] < at[("layer", n, layer)]
            # Equal forwards still overlap: a layer behind, not a forward.
            if sizes[1] == sizes[0] and "per_layer" not in case:
                assert at[("layer", 1, 0)] < at[("end", 0)]


def test_a_round_waits_for_the_collectives_before_it(fake_cuda):
    # A round confirms the next round number, which frees the staging slot
    # the collectives before it may still be reading on the comm stream.
    baton = _baton(alone=True)
    with baton.seat(0):
        baton.acquire(0)
        with baton.collective(torch.zeros(1)):
            pass
        assert baton.comm_stream.syncs == 0
        with baton.round():
            assert baton.comm_stream.syncs == 1


def _qsa_topk_job(shared: bool) -> list[tuple[int, int]]:
    """A pipelined segment of two forwards, 1632 and 4896 tokens, through 12
    layers, each entered (enter_layer) and ending in a collective. Every
    fourth is a QSA layer: it selects its top-k into the model's top-k buffer
    (the QSA layer's own getter; ``shared``: borrowed from the lane runner
    instead) in 512-row batches, each merged across the ranks (a collective)
    before the next, then reads the whole selection. Returns the (forward,
    layer) whose read saw rows the other forward wrote."""
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAAttention

    persistent = torch.zeros(4896, dtype=torch.int64)
    qsa = object.__new__(Qwen4ExpQSAAttention)
    torch.nn.Module.__init__(qsa)
    qsa.topk_indices_buffer = persistent
    lane = ls.RunnerScope(name="lane", max_tokens=4896)
    twin = ls.RunnerScope(name="twin", max_tokens=4896, lender=lane)
    baton, rows = _baton(), (1632, 4896)
    mixed: list[tuple[int, int]] = []
    errors = {}

    def seat(s, scope):
        ls._local.scope = scope
        try:
            with baton.seat(s):
                baton.acquire(s)
                for layer in range(12):
                    baton.enter_layer()
                    if layer % 4 == 3:
                        buf = (
                            ls.scoped_buffer(
                                persistent, "qsa_topk_indices", persistent, True
                            )
                            if shared
                            else qsa.topk_indices_buffer
                        )
                        for lo in range(0, rows[s], 512):
                            buf[lo : min(lo + 512, rows[s])] = 100 * s + layer
                            with baton.collective(buf):
                                time.sleep(random.random() * 1e-4)
                        if not bool((buf[: rows[s]] == 100 * s + layer).all()):
                            mixed.append((s, layer))
                    with baton.collective(torch.zeros(1)):
                        pass
                baton.end_chunk(s)
        except BaseException as e:  # noqa: BLE001
            errors[s] = e
        finally:
            del ls._local.scope

    threads = [
        threading.Thread(target=seat, args=(s, scope))
        for s, scope in ((0, lane), (1, twin))
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
        assert not t.is_alive(), "pipelined job hung"
    assert errors == {}, errors
    return mixed


def test_qsa_topk_is_the_forwards_own_across_collectives(fake_cuda):
    # The other forward runs its QSA layers (at other layers) between this
    # one's batches: the twin keeps a top-k buffer of its own.
    assert _qsa_topk_job(shared=False) == []
    # Borrowed from the lane runner, it would be overwritten.
    assert _qsa_topk_job(shared=True)
