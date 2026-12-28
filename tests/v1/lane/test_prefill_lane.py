# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill lane: chunk planning, SM tiers, the lane thread, start-up checks."""

import contextlib
import logging
import threading
import time
import weakref
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm.distributed import parallel_state as ps
from vllm.distributed.device_communicators.peer_copy import PeerCopyError
from vllm.v1.lane import scope as ls
from vllm.v1.lane.jobs import (
    MIN_LANE_CHUNK_TOKENS,
    LaneJob,
    LaneReport,
    aligned_chunk_sizes,
    next_chunk_end,
    plan_chunks,
)
from vllm.v1.lane.pipeline import PipelineAborted
from vllm.v1.lane.prefill import (
    PrefillLane,
    PrefillLaneRunner,
    _PipelineStop,
    lane_peak_with_encoder,
)
from vllm.v1.lane.runtime import LaneRuntime
from vllm.v1.worker.workspace import WorkspaceManager

MIN = MIN_LANE_CHUNK_TOKENS


@pytest.fixture
def should_do_global_cleanup_after_test() -> bool:
    return False  # CPU-only tests


@pytest.fixture(autouse=True)
def tp_groups():
    """Fake TP groups: the lane scope always switches to the lane's."""

    class FakeGroup:
        unique_name = "tp:0"

    prev = ps._TP, ps._TP_LANE
    ps._TP, ps._TP_LANE = FakeGroup(), FakeGroup()
    yield
    ps._TP, ps._TP_LANE = prev


def _contiguous(chunks, start, end):
    assert chunks[0][0] == start and chunks[-1][1] == end
    assert all(a[1] == b[0] for a, b in zip(chunks, chunks[1:]))


# -- chunk planning ---------------------------------------------------------


def test_chunks_on_state_blocks():
    # 816-token state blocks: one block per planned chunk. The scheduler's
    # end is a state checkpoint (12 blocks).
    end = 12 * 816
    chunks = plan_chunks(0, end, limit=4096, state_block_size=816)
    assert [hi for _, hi in chunks] == [816 * k for k in range(1, 13)]
    _contiguous(chunks, 0, end)
    # Each forward merges blocks up to its tier's limit: 4096 takes five
    # (4080), 8192 ten (8160).
    for limit, ends in ((4096, [4080, 8160, end]), (8192, [8160, end])):
        got, i = [], 0
        while i < len(chunks):
            i = next_chunk_end(chunks, i, limit)
            got.append(chunks[i - 1][1])
        assert got == ends


def test_all_chunks_within_bounds():
    for start in (0, 816, 1632):
        for end in range(start + MIN, start + 30000, 997):
            chunks = plan_chunks(start, end, limit=8192, state_block_size=816)
            _contiguous(chunks, start, end)
            assert all(MIN <= hi - lo <= 8192 for lo, hi in chunks)


def test_short_head_and_tail_merge_into_neighbours():
    # Prefix hit at 4000: the piece up to 4096 is short, so it joins the next.
    chunks = plan_chunks(4000, 12400, limit=4096)
    _contiguous(chunks, 4000, 12400)
    assert all(MIN <= hi - lo <= 4096 for lo, hi in chunks)
    assert 4096 not in [hi for _, hi in chunks]
    # A 100-token tail joins the previous piece, which is then split evenly.
    chunks = plan_chunks(0, 8292, limit=4096)
    _contiguous(chunks, 0, 8292)
    assert chunks[0] == (0, 4096)
    assert all(MIN <= hi - lo <= 4096 for lo, hi in chunks)


@pytest.mark.parametrize("start, end", [(0, 0), (0, 100), (768, 768), (800, 768)])
def test_plan_chunks_declines_a_range_too_short_for_a_chunk(start, end):
    """A short prompt with images can end where it starts (its lane end falls
    back to the last state checkpoint), or not reach one chunk."""
    assert plan_chunks(start, end, limit=4096, state_block_size=256) is None
    assert plan_chunks(start, end, limit=4096) is None


def test_state_block_larger_than_limit():
    chunks = plan_chunks(0, 20000, limit=4096, state_block_size=8192)
    _contiguous(chunks, 0, 20000)
    ends = [hi for _, hi in chunks]
    assert 8192 in ends and 16384 in ends
    assert all(MIN <= hi - lo <= 4096 for lo, hi in chunks)


def test_single_chunk():
    assert plan_chunks(0, MIN, limit=4096) == [(0, MIN)]


@pytest.mark.parametrize(
    "limit, block, sizes",
    [
        (8192, 1072, [1072 * k for k in range(1, 8)]),  # Qwen4: up to 7504
        (4896, 1632, [1632, 3264, 4896]),  # Flash-Next
        (2048, None, [2048]),  # no state block: any size, only the limit
        (1000, 1072, [536]),  # a block larger than the limit: equal parts
        (1000, 1632, [816]),
    ],
)
def test_aligned_chunk_sizes(limit, block, sizes):
    assert aligned_chunk_sizes(limit, block) == sizes


@pytest.mark.parametrize("limit, block", [(8192, 1072), (4896, 1632), (1000, 1072)])
def test_aligned_jobs_plan_only_aligned_chunk_sizes(limit, block):
    # What a tier warms up covers every forward such jobs run on it: the
    # planned chunks merged up to the tier's limit.
    sizes = set(aligned_chunk_sizes(limit, block))
    for start in range(0, 6 * block, block):
        for end in range(start + block, start + 30 * block, block):
            chunks = plan_chunks(start, end, limit=limit, state_block_size=block)
            assert chunks
            i = 0
            while i < len(chunks):
                j = next_chunk_end(chunks, i, limit)
                assert chunks[j - 1][1] - chunks[i][0] in sizes
                i = j


def test_ranges_that_cannot_be_split_are_refused():
    # Chunks of exactly 257 tokens: 514 splits, 600 does not.
    assert plan_chunks(0, 2 * MIN, limit=MIN) == [(0, MIN), (MIN, 2 * MIN)]
    assert plan_chunks(0, 600, limit=MIN) is None
    # 816-token state blocks with 257-token chunks (would give 204-row chunks).
    assert plan_chunks(0, 4896, limit=MIN, state_block_size=816) is None
    assert plan_chunks(0, MIN - 1, limit=4096) is None


# -- the lane thread --------------------------------------------------------


def _runtime(scope=None):
    return LaneRuntime(
        scope or ls.RunnerScope(name="test_lane"),
        workspace_manager=WorkspaceManager(torch.device("cpu")),
    )


def _whole(fn, *args):
    """A job that runs ``fn(*args)`` in one forward."""

    def run():
        fn(*args)
        yield from ()

    return run


def _wait_all(rt, n):
    report = LaneReport()
    while len(report.finished) + len(report.failed) < n:
        got = rt.take_report(wait_s=1.0)
        report.finished |= got.finished
        report.failed |= got.failed
    return report


def test_jobs_run_in_order_on_one_thread_inside_the_scope():
    rt = _runtime()
    seen: list[int] = []
    main_thread = threading.get_ident()

    def job(i):
        def run():
            assert ls.in_lane() and threading.get_ident() != main_thread
            seen.append(i)
            yield from ()

        return run

    for i in range(20):
        rt.submit(i, job(i))
    report = _wait_all(rt, 20)
    rt.shutdown()
    assert seen == list(range(20))
    assert report.finished == set(range(20)) and not report.failed
    assert not rt.take_report()


def test_a_finished_job_is_not_kept_while_the_lane_waits():
    # A job's request carries its images: once the job is done and the lane
    # waits for the next one, nothing on the lane thread may still hold it.
    class Request:
        pass

    rt = _runtime()
    request = Request()
    gone = weakref.ref(request)
    rt.submit(0, _whole(lambda r: None, request))
    del request
    finished: set[int] = set()
    deadline = time.monotonic() + 10
    while (not finished or gone() is not None) and time.monotonic() < deadline:
        finished |= rt.take_report(wait_s=0.01).finished
        time.sleep(0.01)
    released = gone() is None
    rt.shutdown()
    assert finished == {0} and released


def test_jobs_stopped_by_shutdown_are_not_errors(caplog_vllm):
    caplog_vllm.set_level(logging.INFO, logger="vllm")
    rt = _runtime()
    started, stopped = threading.Event(), threading.Event()

    def running():
        # Stands in for a chunk blocked in a lane collective until the
        # shutdown aborts the lane's collectives.
        started.set()
        stopped.wait(10)
        raise PeerCopyError("'tp_lane:0': peer-copy group was aborted")

    def broken():
        raise RuntimeError("not an abort")

    def timed_out():
        raise PeerCopyError("'tp_lane:0': peer-copy group timed out after 60s")

    def queue_stopped():
        raise PeerCopyError("lane test_lane stopped before receiving job 9")

    def native():
        # A native error re-raised on an aborted group.
        raise PeerCopyError("'tp_lane:0': CUDA error: out of memory")

    rt.submit(1, _whole(running))
    rt.submit(2, _whole(broken))
    rt.submit(3, _whole(timed_out))
    assert started.wait(10)
    rt.submit(4, _whole(queue_stopped))
    rt.submit(5, _whole(native))
    rt.shutdown(stop_jobs=stopped.set)
    assert rt.take_report().failed == {1, 2, 3, 4, 5}
    for job in (1, 4):
        assert f"job {job} stopped by shutdown" in caplog_vllm.text
        assert f"job {job} failed" not in caplog_vllm.text
    # Not an abort: still an error, with its traceback.
    assert "job 2 failed" in caplog_vllm.text
    assert "not an abort" in caplog_vllm.text
    assert "job 3 failed" in caplog_vllm.text
    assert "job 5 failed" in caplog_vllm.text


def test_a_group_abort_outside_shutdown_is_an_error(caplog_vllm):
    # Another rank's failure aborts the lane's group: not this rank's
    # shutdown, so the job failed.
    rt = _runtime()

    def aborted():
        raise PeerCopyError("'tp_lane:0': peer-copy group was aborted")

    rt.submit(1, _whole(aborted))
    report = _wait_all(rt, 1)
    rt.shutdown()
    assert report.failed == {1}
    failed = [r for r in caplog_vllm.records if "job 1 failed" in r.getMessage()]
    assert failed and all(r.levelno == logging.ERROR for r in failed)
    assert "stopped by shutdown" not in caplog_vllm.text


def test_call_is_refused_once_serving():
    # The main path must never wait for the lane thread's progress while it
    # serves: the lane's collectives wait for other ranks' lanes.
    rt = _runtime()
    assert rt.call(lambda: 7) == 7
    rt.serve()
    with pytest.raises(AssertionError, match="blocks the main path"):
        rt.call(lambda: 7)
    rt.shutdown()


def test_failed_job_is_reported_and_the_queue_goes_on():
    rt = _runtime()
    seen: list[int] = []

    def boom():
        raise RuntimeError("lane job failure (expected by the test)")

    rt.submit(1, _whole(seen.append, 1))
    rt.submit(2, _whole(boom))
    rt.submit(3, _whole(seen.append, 3))
    report = _wait_all(rt, 3)
    rt.shutdown()
    assert seen == [1, 3]
    assert report.finished == {1, 3} and report.failed == {2}


def test_call_returns_and_reraises():
    rt = _runtime()
    assert rt.call(lambda a, b: (ls.in_lane(), a + b), 2, 3) == (True, 5)
    with pytest.raises(ValueError):
        rt.call(lambda: (_ for _ in ()).throw(ValueError("x")))
    rt.shutdown()


def test_frozen_lane_never_allocates():
    """Warm-up reserves; after freeze a new buffer fails the job, no alloc."""
    scope = ls.RunnerScope(name="test_lane")
    rt = _runtime(scope)
    owner, persistent = object(), torch.zeros(8, 4)
    other = torch.zeros(2, 2)

    reserved = rt.call(lambda: ls.scoped_buffer(owner, "buf", persistent))
    scope.freeze()
    nbytes = scope.reserved_bytes()

    got = {}

    def reuse():
        got["buf"] = ls.scoped_buffer(owner, "buf", persistent)

    def new():
        ls.scoped_buffer(owner, "other", other)

    rt.submit(1, _whole(reuse))
    rt.submit(2, _whole(new))
    report = _wait_all(rt, 2)
    rt.shutdown()
    assert got["buf"] is reserved
    assert report.finished == {1} and report.failed == {2}
    assert scope.reserved_bytes() == nbytes


def test_take_report_waits_only_while_jobs_are_pending():
    rt = _runtime()
    gate = threading.Event()
    rt.submit(7, _whole(gate.wait))
    assert not rt.take_report(wait_s=0.01)  # pending, nothing done yet
    gate.set()
    assert _wait_all(rt, 1).finished == {7}
    rt.shutdown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_lane_waits_for_the_main_stream_event():
    """The job sees what the main stream wrote before submit()."""
    lane_stream = torch.cuda.Stream()
    rt = _runtime(ls.RunnerScope(name="test_lane", stream=lane_stream))
    src = torch.zeros(1 << 20, device="cuda")
    out = torch.empty_like(src)
    torch.cuda._sleep(50_000_000)  # keep the main stream busy
    src.fill_(3.0)
    rt.submit(1, _whole(out.copy_, src))
    assert _wait_all(rt, 1).finished == {1}
    rt.shutdown()
    assert bool((out == 3.0).all())


# -- SM tiers ---------------------------------------------------------------


def test_next_chunk_end_takes_whole_planned_chunks():
    chunks = plan_chunks(0, 20000, limit=2048)
    assert next_chunk_end(chunks, 0, 2048) == 1
    assert next_chunk_end(chunks, 0, 8192) == 4
    assert next_chunk_end(chunks, 0, 8191) == 3
    # Up to the job's end, whatever the limit.
    assert next_chunk_end(chunks, 8, 8192) == len(chunks)
    # GDN alignment: forwards end on planned (state-aligned) boundaries.
    aligned = plan_chunks(0, 24 * 816, limit=2048, state_block_size=816)
    j = next_chunk_end(aligned, 0, 8192)
    assert aligned[j - 1][1] == 8160 and aligned[j][0] == 8160


class _FakeStream:
    def wait_stream(self, other):
        pass

    def synchronize(self):
        pass


def _tier_lane(
    monkeypatch,
    loads,
    end=20000,
    fail_at=None,
    twin_log=None,
    twin_runs=(),
    twin_loads=(),
):
    """A lane with a full-GPU tier and one 48-SM tier whose fake runner
    records each forward. ``loads[k]`` is the main-path load seen before
    forward k. With ``fail_at``, that forward raises; returns the ERROR
    lines logged. With ``twin_log``, a twin runner (twin_pipeline) runs the
    segments (a fake _pipelined that runs ``twin_runs[k]`` forwards of the
    k-th segment, then sets the main-path load to ``twin_loads[k]``); each
    segment appends ("pipelined", its chunk ends, its tier), each forward
    (runner, fresh) and each request removal ("removed", runner)."""
    tiers = [
        SimpleNamespace(sms=80, stream=_FakeStream()),
        SimpleNamespace(sms=48, stream=_FakeStream()),
    ]
    lane = object.__new__(PrefillLane)
    lane.tiers = []
    lane._comm_timer = None
    concurrent: list[bool] = []
    monkeypatch.setattr(ps, "set_tp_lane_concurrent", concurrent.append)
    lane.tiers = tiers
    lane.scope = ls.RunnerScope(name="test_lane", stream=tiers[0].stream)
    lane.chunk_limit, lane.full_chunk_limit = 2048, 8192
    lane.main_load = loads[0]
    current: list[int] = []
    forwards: list[tuple[int, int, int]] = []
    frees: list[Any] = []
    lane.frees = frees

    concurrent_at_forward: list[bool] = []
    completed = []

    for tier in tiers:
        tier.stream.synchronize = lambda sms=tier.sms: completed.append(sms)

    def run_chunk(new_req, lo, hi, fresh=False, who="main"):
        assert completed == [sms for _, _, sms in forwards]
        if len(forwards) == fail_at:
            raise RuntimeError("boom")
        if twin_log is not None:
            twin_log.append((who, fresh))
        forwards.append((lo, hi, current[-1]))
        concurrent_at_forward.append(concurrent[-1])
        lane.main_load = loads[min(len(forwards), len(loads) - 1)]

    def removed(who):
        if twin_log is not None:
            twin_log.append(("removed", who))
        return True

    lane.runner = SimpleNamespace(
        host_history=None,
        state_block_size=None,
        graph_sizes=frozenset(),
        run_chunk=run_chunk,
        enter_job=lambda job_id, hot_ids, job=None: None,
        end_job=lambda job_id: None,
        _remove_request=lambda req_id: removed("main"),
        hold_encoder_outputs=lambda job: frees.append("hold"),
        load_encoder_outputs=lambda job_id, hi: frees.append(("load", hi)),
        save_encoder_outputs=lambda job_id: None,
        free_encoder_outputs=lambda job_id, before=None: frees.append(before),
    )

    if twin_log is not None:
        lane.twin_runner = SimpleNamespace(
            _remove_request=lambda req_id: removed("twin"),
        )

        def pipelined(job, chunks, ends, tier):
            k = sum(1 for e in twin_log if e[0] == "pipelined")
            twin_log.append(("pipelined", ends, tier))
            lane.main_load = twin_loads[k]
            return _PipelineStop(twin_runs[k])

        lane._pipelined = pipelined

    @contextlib.contextmanager
    def on(stream):
        current.append(next(t.sms for t in tiers if t.stream is stream))
        yield

    monkeypatch.setattr(torch.cuda, "stream", on)
    monkeypatch.setattr(ps, "get_tp_group", lambda: SimpleNamespace(world_size=1))
    job = LaneJob(
        job_id=0,
        new_req=SimpleNamespace(
            req_id="L",
            num_computed_tokens=0,
            prompt_token_ids=[0] * (end + 1),
            prefill_token_ids=None,
            mm_features=None,
        ),
        end=end,
    )
    if fail_at is not None:
        from vllm.v1.lane import prefill

        errors: list[str] = []
        monkeypatch.setattr(
            prefill.logger, "error", lambda msg, *a: errors.append(msg % a)
        )
        monkeypatch.setattr(ps, "abort_tp_lane_collectives", lambda: None)
        monkeypatch.setattr(
            ps, "get_world_group", lambda: SimpleNamespace(rank_in_group=3)
        )
        lane.runtime = SimpleNamespace(_stopping=False)
        with pytest.raises(RuntimeError, match="boom"):
            for _ in lane._run_job(job):
                pass
        return errors
    # One step per forward: the runtime takes turns between jobs.
    steps = sum(1 for _ in lane._run_job(job))
    segments = sum(1 for e in twin_log or () if e[0] == "pipelined")
    assert steps == len(forwards) - 1 + segments
    # Peers are read concurrently on the full tier only, switched before
    # each forward.
    assert concurrent_at_forward == [sms == 80 for _, _, sms in forwards]
    assert len(concurrent) == len(forwards)
    assert completed == [sms for _, _, sms in forwards]
    # Encoder outputs: loaded and let go of chunk by chunk, then all of them.
    per_chunk = [x for _, hi, _ in forwards for x in (("load", hi), hi)]
    assert frees == ["hold", *per_chunk, None]
    return forwards


def test_concurrent_switch_reaches_the_peer_copy_lane_groups(monkeypatch):
    calls: list[bool] = []
    peer_copy = SimpleNamespace(set_concurrent=calls.append)
    monkeypatch.setattr(ps, "_TP_LANE", SimpleNamespace(device_communicator=peer_copy))
    # An NCCL lane group has no such switch; an absent group is skipped.
    monkeypatch.setattr(ps, "_DCP_LANE", SimpleNamespace(device_communicator=object()))
    ps.set_tp_lane_concurrent(False)
    monkeypatch.setattr(ps, "_DCP_LANE", None)
    ps.set_tp_lane_concurrent(True)
    assert calls == [False, True]


def test_chunks_follow_the_tier_chosen_before_each_one(monkeypatch):
    # Idle, then a decode arrives, then it is gone.
    forwards = _tier_lane(monkeypatch, [0, 1, 0, 0])
    assert forwards == [
        (0, 8192, 80),
        (8192, 10240, 48),
        (10240, 18432, 80),
        (18432, 20000, 80),
    ]


def test_twin_pipeline_segments_follow_the_tier_of_the_main_paths_load(monkeypatch):
    # The job's forwards go in pipelined segments on the tier the load
    # gives, split as the lane runner alone splits them on that tier: the
    # full tier's segment stops when the main path gets a request, the next
    # one runs on the 48-SM tier, and when the main path is idle again the
    # single forward left on the full tier runs on the lane runner alone,
    # coming in anew after the pipelined forwards. Both runners forget the
    # request.
    from vllm.v1.lane import prefill

    lines: list[str] = []
    monkeypatch.setattr(prefill.logger, "info", lambda msg, *a: lines.append(msg % a))
    log: list = []
    forwards = _tier_lane(
        monkeypatch, [0], twin_log=log, twin_runs=(1, 4), twin_loads=(1, 0)
    )
    assert log == [
        ("pipelined", [0, 4, 8, 10], 0),
        ("pipelined", [4, 5, 6, 7, 8], 1),
        ("main", True),
        ("removed", "twin"),
        ("removed", "main"),
    ]
    assert forwards == [(16384, 20000, 80)]
    assert lines[-1].endswith(
        ", 5 forwards pipelined with the twin runner "
        "(1 stopped by a tier change or cancellation)."
    )


def test_a_single_forward_job_runs_on_the_lane_runner_alone(monkeypatch):
    log: list = []
    forwards = _tier_lane(monkeypatch, [0], end=8000, twin_log=log)
    assert log == [("main", False), ("removed", "twin"), ("removed", "main")]
    assert forwards == [(0, 8000, 80)]


def test_pipelined_segments_split_as_the_lane_runner_alone():
    from vllm.v1.lane.jobs import PIPELINE_SEGMENT

    lane = object.__new__(PrefillLane)
    # A 30K prompt in state blocks of 1632, the last one short.
    chunks = [(1632 * k, 1632 * k + 1632) for k in range(18)] + [(29376, 30000)]
    assert PIPELINE_SEGMENT == 4
    assert lane._pipeline_segment(chunks, 0, 4896) == [0, 3, 6, 9, 12]
    assert lane._pipeline_segment(chunks, 12, 4896) == [12, 15, 18, 19]
    assert lane._pipeline_segment(chunks, 18, 4896) == [18, 19]  # one forward
    # A restricted tier's smaller forwards.
    assert lane._pipeline_segment(chunks, 0, 3264) == [0, 2, 4, 6, 8]


def test_failed_chunk_names_rank_job_chunk_and_tier(monkeypatch):
    # The lane runtime then logs the traceback, and the scheduler stops the
    # engine.
    errors = _tier_lane(monkeypatch, [0, 1, 0, 0], fail_at=1)
    assert errors == [
        "Prefill lane job 0 (request L, 20001 prompt tokens, lane tokens "
        "[0, 20000)) failed on rank 3 at chunk 5 of 10 (tokens [8192, "
        "10240)) on the 48-SM tier (main-path load 1): RuntimeError('boom')"
    ]


def test_lane_runner_follows_the_tier_stream(monkeypatch):
    # Sampling and output copies use main_stream; on the lane it must be the
    # current chunk's tier stream, not the first one seen.
    current = ["full"]
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: current[0])
    runner = object.__new__(PrefillLaneRunner)
    runner.device = torch.device("cpu")
    assert runner.main_stream == "full"
    current[0] = "green"
    assert runner.main_stream == "green"


def _lane_on(by_default=True):
    """A config with the lane on by the profile's default or explicitly."""
    return SimpleNamespace(
        prefill_lane_config=SimpleNamespace(enabled_by_default=by_default)
    )


@pytest.mark.parametrize("reserve", [1024, 600])
def test_lane_off_without_warmup_when_memory_is_short(monkeypatch, reserve):
    # Less than what the lane sets aside for after the KV cache free on some
    # rank: no rank starts the warm-up (it runs collectives), all report False.
    from vllm.v1.lane import prefill

    MiB = 1 << 20
    monkeypatch.setattr(torch.accelerator, "get_memory_info", lambda d: (300 * MiB, 0))
    monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda d: 600 * MiB)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda d: 400 * MiB)
    votes: list[bool] = []

    def any_rank(flag, config):
        votes.append(flag)
        return flag

    monkeypatch.setattr(prefill, "_any_rank", any_rank)
    lane = object.__new__(PrefillLane)
    lane.tiers = []
    lane.tiers_ran_before_kv = False
    lane._comm_timer = None
    lane.main = SimpleNamespace(
        device=torch.device("cpu"), host_history=None, vllm_config=_lane_on()
    )
    lane.post_kv_reserve = reserve
    lane.activation_peak = 0
    lane.main_headroom = 0
    lane.prebuilt_bytes = 0
    lane._post_kv_placeholder = torch.empty(1)
    calls = []
    lane.runtime = SimpleNamespace(call=lambda fn: calls.append(fn))
    lane.shutdown = lambda: calls.append("shutdown")
    # 300 MiB free + 200 MiB cached < 1024 MiB.
    assert lane.finish_setup() is False
    assert votes == [True] and calls == ["shutdown"]
    assert lane._post_kv_placeholder is None
    # Turned on explicitly: start-up fails with why and what to change.
    lane.main.vllm_config = _lane_on(by_default=False)
    calls.clear()
    with pytest.raises(RuntimeError, match="Prefill lane cannot run: less than") as e:
        lane.finish_setup()
    assert "Lower gpu_memory_utilization" in str(e.value)
    assert """--prefill-lane-config '{"enabled": false}'""" in str(e.value)
    assert calls == []


@pytest.mark.parametrize(
    "kept, peak, ready",
    [
        # 300 MiB kept + the peak 200 MiB above the profiled 800: 500 <= 512.
        (300, 1000, True),
        # A post-KV peak below the profiled one adds nothing: 500 <= 512.
        (500, 600, True),
        # 400 + 200 > 512: off on every rank, with the measured amount.
        (400, 1000, False),
    ],
)
def test_lane_reserve_covers_only_what_profiling_did_not(
    monkeypatch, kept, peak, ready
):
    # Memory profiling already leaves the lane's start-up activation peak free
    # after the KV cache; post_kv_reserve_mib covers only the rest.
    from vllm.v1.lane import prefill

    MiB = 1 << 20
    monkeypatch.setattr(torch.accelerator, "get_memory_info", lambda d: (4096 * MiB, 0))
    monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda d: 0)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda d: 0)
    monkeypatch.setattr(prefill, "_any_rank", lambda flag, config: flag)
    monkeypatch.setattr(prefill, "_max_rank", lambda value, config: value)
    lane = object.__new__(PrefillLane)
    lane.tiers = []
    lane._comm_timer = None
    lane.main = SimpleNamespace(
        device=torch.device("cpu"), host_history=None, vllm_config=_lane_on()
    )
    lane.post_kv_reserve = 512
    lane.graphs_mib = 0
    lane.activation_peak = 800 * MiB
    lane.main_headroom = 0
    lane.prebuilt_bytes = 0
    lane.hang_timeout_s = 0
    lane.comm_timing = False
    lane._post_kv_placeholder = torch.empty(1)
    lane.scope = SimpleNamespace(reserved_bytes=lambda: 0)
    lane.runtime = SimpleNamespace(
        call=lambda fn: (kept * MiB, peak * MiB, [peak * MiB]), serve=lambda: None
    )
    shut = []
    lane.shutdown = lambda: shut.append(True)
    assert lane.finish_setup() is ready
    assert shut == ([] if ready else [True])


MiB_ = 1 << 20


@pytest.mark.parametrize(
    "pools, twin, graphs, kept, least",
    [
        # 64 + 664 MiB of pools fits the 728 MiB set aside.
        (664, 0, 0, 64 * MiB_, None),
        # Over the 64 MiB given, under the 728 MiB total: the pools' share is
        # not free for it.
        (664, 0, 0, 400 * MiB_, 400),
        # Nor is the twin's reserve: one MiB over the 64 given.
        (0, 332, 0, 65 * MiB_, 65),
        # The graphs' share is (they are in ``kept``); the suggestion rounds
        # the need up and takes the graphs off.
        (0, 0, 100, 164 * MiB_, None),
        (0, 0, 100, 164 * MiB_ + 1, 65),
    ],
)
def test_lane_reserve_check_leaves_out_the_tiers_pools_and_the_twin(
    monkeypatch, pools, twin, graphs, kept, least
):
    from vllm.v1.lane import prefill

    MiB = 1 << 20
    monkeypatch.setattr(torch.accelerator, "get_memory_info", lambda d: (4096 * MiB, 0))
    monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda d: 0)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda d: 0)
    monkeypatch.setattr(prefill, "_any_rank", lambda flag, config: flag)
    monkeypatch.setattr(prefill, "_max_rank", lambda value, config: value)
    reasons: list[str] = []
    monkeypatch.setattr(
        prefill, "_turn_off", lambda config, reason, fix="": reasons.append(reason)
    )
    lane = object.__new__(PrefillLane)
    lane.tiers = []
    lane._comm_timer = None
    lane.main = SimpleNamespace(
        device=torch.device("cpu"), host_history=None, vllm_config=_lane_on()
    )
    lane.tier_pools_mib = pools
    lane.twin_reserve_mib = twin
    lane.graphs_mib = graphs
    lane.post_kv_reserve = 64 + pools + twin + graphs
    lane.activation_peak = 664 * MiB
    lane.main_headroom = 0
    lane.prebuilt_bytes = 0
    lane.hang_timeout_s = 0
    lane.comm_timing = False
    lane._post_kv_placeholder = torch.empty(1)
    lane.scope = SimpleNamespace(reserved_bytes=lambda: 0)
    lane.runtime = SimpleNamespace(
        call=lambda fn: (kept, 664 * MiB, [664 * MiB]), serve=lambda: None
    )
    shut = []
    lane.shutdown = lambda: shut.append(True)
    assert lane.finish_setup() is (least is None)
    assert shut == ([] if least is None else [True])
    if least is not None:
        assert f"post_kv_reserve_mib to at least {least} to" in reasons[0]


def _lane_after_kv(monkeypatch, reserve_mib, peaks, graphs_mib=0):
    """A lane at finish_setup: 503 MiB set aside for the restricted tiers'
    pools and ``graphs_mib`` for CUDA graphs beside ``reserve_mib``, a 700
    MiB profiled peak, and the post-KV warm-ups' per-tier ``peaks`` (bytes).
    Returns it and the warnings it logs."""
    from vllm.v1.lane import prefill

    MiB = 1 << 20
    monkeypatch.setattr(torch.accelerator, "get_memory_info", lambda d: (4096 * MiB, 0))
    monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda d: 0)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda d: 0)
    monkeypatch.setattr(prefill, "_any_rank", lambda flag, config: flag)
    monkeypatch.setattr(prefill, "_max_rank", lambda value, config: value)
    warnings: list[tuple] = []
    monkeypatch.setattr(
        prefill,
        "logger",
        SimpleNamespace(info=lambda *a: None, warning=lambda *a: warnings.append(a)),
    )
    lane = object.__new__(PrefillLane)
    lane.tiers = []
    lane._comm_timer = None
    lane.main = SimpleNamespace(
        device=torch.device("cpu"), host_history=None, vllm_config=_lane_on()
    )
    lane.tier_pools_mib = 503
    lane.twin_reserve_mib = 0
    lane.graphs_mib = graphs_mib
    lane.post_kv_reserve = reserve_mib + 503 + graphs_mib
    lane.activation_peak = 700 * MiB
    lane.main_headroom = 0
    lane.prebuilt_bytes = 0
    lane.hang_timeout_s = 0
    lane.comm_timing = False
    lane._post_kv_placeholder = torch.empty(1)
    lane.scope = SimpleNamespace(reserved_bytes=lambda: 0)
    lane.runtime = SimpleNamespace(
        call=lambda fn: (0, max(peaks), peaks), serve=lambda: None
    )
    lane.shutdown = lambda: None
    return lane, warnings


@pytest.mark.parametrize(
    "reserve_mib, tier_peaks_mib, least",
    [
        # The profiled estimate held: the smaller pool fits the 503 MiB.
        (64, [664, 503], None),
        # With attention, at every chunk size (QFN: 664 MiB at runtime): 161
        # MiB over, more than the 64 MiB given.
        (64, [664, 664], 161),
        # The given reserve covers it.
        (512, [664, 664], None),
        # The largest pool is the one profiling left free, whichever tier's.
        (64, [400, 700], None),
        # 100 MiB beyond the profiled peak on top of the pools' 161.
        (200, [800, 664], 261),
    ],
)
def test_tiers_pools_measured_after_the_kv_cache_are_compared_with_the_reserve(
    monkeypatch, reserve_mib, tier_peaks_mib, least
):
    peaks = [n * MiB_ for n in tier_peaks_mib]
    lane, warnings = _lane_after_kv(monkeypatch, reserve_mib, peaks)
    # Said, not enforced: the lane stays on either way.
    assert lane.finish_setup()
    if least is None:
        assert warnings == []
        return
    ((_, pools, share, got),) = warnings
    # Two tiers: the pool beyond the largest is the smaller one.
    assert (pools, share, got) == (min(tier_peaks_mib), 503, least)
    # With the suggested reserve the same start-up says nothing.
    lane, warnings = _lane_after_kv(monkeypatch, least, peaks)
    assert lane.finish_setup()
    assert warnings == []


@pytest.mark.parametrize(
    "peaks, pools_mib",
    [
        # 164 MiB beyond the profiled peak fit the 64 MiB given and the 100
        # MiB of graphs exactly; the pools are one byte over their 503 MiB
        # share.
        ([(700 + 164) * MiB_, 503 * MiB_ + 1], 504),
        # 512 bytes short of 164 MiB beyond the peak and 1 MiB and 512 bytes
        # over the share: 165 MiB together, 166 rounded one by one.
        ([(700 + 164) * MiB_ - 512, 504 * MiB_ + 512], 505),
    ],
)
def test_tiers_pools_suggestion_rounds_the_bytes_once_and_leaves_out_graphs(
    monkeypatch, peaks, pools_mib
):
    lane, warnings = _lane_after_kv(monkeypatch, 64, peaks, graphs_mib=100)
    assert lane.finish_setup()
    ((_, pools, share, least),) = warnings
    assert (pools, share, least) == (pools_mib, 503, 65)
    lane, warnings = _lane_after_kv(monkeypatch, 65, peaks, graphs_mib=100)
    assert lane.finish_setup()
    assert warnings == []


@pytest.mark.parametrize("prebuilt_mib, ready", [(0, False), (200, True)])
def test_fixed_kv_check_leaves_out_what_was_built_before_the_kv_cache(
    monkeypatch, prebuilt_mib, ready
):
    # With a fixed KV cache size, the workspaces reserve_buffers created
    # before the KV cache are no longer free after it; the check asks only
    # for the rest of the estimate. 300 MiB free + 200 MiB cached.
    from vllm.v1.lane import prefill

    MiB = 1 << 20
    monkeypatch.setattr(torch.accelerator, "get_memory_info", lambda d: (300 * MiB, 0))
    monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda d: 600 * MiB)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda d: 400 * MiB)
    monkeypatch.setattr(prefill, "_any_rank", lambda flag, config: flag)
    monkeypatch.setattr(prefill, "_max_rank", lambda value, config: value)
    lane = object.__new__(PrefillLane)
    lane.tiers = []
    lane.tiers_ran_before_kv = False
    lane._comm_timer = None
    lane.main = SimpleNamespace(
        device=torch.device("cpu"), host_history=None, vllm_config=_lane_on()
    )
    lane.post_kv_reserve = 600
    lane.prebuilt_bytes = prebuilt_mib * MiB
    lane.activation_peak = 0
    lane.main_headroom = 0
    lane.hang_timeout_s = 0
    lane.comm_timing = False
    lane._post_kv_placeholder = torch.empty(1)
    lane.scope = SimpleNamespace(reserved_bytes=lambda: 0)
    lane.runtime = SimpleNamespace(call=lambda fn: (0, 0, [0]), serve=lambda: None)
    shut = []
    lane.shutdown = lambda: shut.append(True)
    assert lane.finish_setup() is ready
    assert shut == ([] if ready else [True])


@pytest.mark.parametrize("full_sms", [80, 78])
def test_restricted_tiers_warm_up_every_planned_chunk_size(monkeypatch, full_sms):
    # A kernel's first launch in a green context waits for the main path's
    # running kernels: every size a restricted tier runs is warmed up first.
    from contextlib import nullcontext

    from vllm.v1.lane import prefill

    monkeypatch.setattr(torch.accelerator, "get_memory_info", lambda d: (1 << 40, 0))
    monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda d: 0)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda d: 0)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext())
    monkeypatch.setattr(prefill, "_any_rank", lambda flag, config: flag)
    monkeypatch.setattr(prefill, "_max_rank", lambda value, config: value)
    seen: list[int] = []
    stream = SimpleNamespace(wait_stream=lambda other: None)
    lane = object.__new__(PrefillLane)
    lane.tiers = [
        SimpleNamespace(sms=full_sms, total_sms=80, stream=stream),
        SimpleNamespace(sms=48, total_sms=80, stream=stream),
        SimpleNamespace(sms=24, total_sms=80, stream=stream),
    ]
    lane._comm_timer = None
    lane.main = SimpleNamespace(
        device=torch.device("cpu"), host_history=None, vllm_config=_lane_on()
    )
    lane.post_kv_reserve = 512
    lane.activation_peak = 0
    lane.main_headroom = 0
    lane.prebuilt_bytes = 0
    lane.hang_timeout_s = 0
    lane.comm_timing = False
    lane.chunk_limit = lane.full_chunk_limit = 8192
    lane._post_kv_placeholder = torch.empty(1)
    lane.scope = SimpleNamespace(
        stream=stream, reserved_bytes=lambda: 0, freeze=lambda: None
    )
    lane.workspace = SimpleNamespace(lock=lambda: None)

    def warmup(num_tokens: int, profile: bool) -> int:
        seen.append(num_tokens)
        return 0

    lane.runner = SimpleNamespace(
        state_block_size=1072,
        graph_sizes=frozenset(),
        init_kv_cache_from_main=lambda n: None,
        warmup=warmup,
        _warmup_chunk=warmup,
    )
    lane.runtime = SimpleNamespace(call=lambda fn: fn(), serve=lambda: None)
    assert lane.finish_setup()
    sizes = [1072 * k for k in range(1, 8)]
    # The full tier is in a green context only when it leaves SMs over.
    full = [8192, *sizes] if full_sms < 80 else [8192]
    assert seen == [*full, 8192, *sizes, 8192, *sizes]


@pytest.mark.parametrize(
    "reserve, fixed_kv, ran",
    [
        # No reserve given: the estimate from the start-up peak, as before.
        (None, 0, False),
        # A reserve given and the KV cache sized by profiling: each restricted
        # tier runs once at its chunk limit before profiling.
        (256, 0, True),
        # A fixed KV cache size leaves no room for what they keep.
        (256, 1 << 30, False),
    ],
)
def test_restricted_tiers_run_before_the_kv_cache_with_a_given_reserve(
    monkeypatch, reserve, fixed_kv, ran
):
    import vllm.v1.worker.workspace as ws
    from vllm.v1.lane import prefill

    MiB = 1 << 20
    monkeypatch.setattr(ws, "WorkspaceManager", lambda *a, **k: None)
    monkeypatch.setattr(
        prefill,
        "LaneRuntime",
        lambda *a, **k: SimpleNamespace(call=lambda fn, *args: fn(*args)),
    )
    entered: list[object] = []

    @contextlib.contextmanager
    def stream(s):
        entered.append(s)
        try:
            yield
        finally:
            entered.pop()

    monkeypatch.setattr(torch.cuda, "stream", stream)
    monkeypatch.setattr(torch, "empty", lambda *a, **k: "held")
    allocated = [0]
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda d: allocated[0])
    warmups: list[tuple[int, bool]] = []
    reserves: list[tuple[object, int]] = []

    def reserve_buffers(n):
        reserves.append((entered[-1] if entered else "full", n))
        allocated[0] += 200 * MiB

    def warmup(num_tokens: int, profile: bool) -> int:
        warmups.append((num_tokens, profile))
        return (800 if len(warmups) == 1 else 900) * MiB

    runner = SimpleNamespace(
        # The full tier's stream is the lane thread's own (no stream entered).
        reserve_buffers=reserve_buffers,
        warmup=warmup,
        state_block_size=1072,
    )
    monkeypatch.setattr(prefill, "PrefillLaneRunner", lambda main, sizes=(): runner)
    released: list[int] = []
    tiers = [
        SimpleNamespace(
            sms=sms, stream=_FakeStream(), release=lambda s=sms: released.append(s)
        )
        for sms in (80, 48, 24)
    ]
    main = SimpleNamespace(
        device=torch.device("cpu"),
        vllm_config=SimpleNamespace(
            prefill_lane_config=SimpleNamespace(
                hang_timeout_s=0,
                comm_timing=False,
                compact_buffers=False,
                twin_pipeline=False,
                post_kv_reserve_mib=reserve,
                cuda_graphs=False,
                multimodal=False,
            ),
            cache_config=SimpleNamespace(kv_cache_memory_bytes=fixed_kv),
        ),
    )
    lane = PrefillLane(main, tiers, (4096, 8192))

    assert lane.tiers_ran_before_kv is ran
    # The full tier's, created before a fixed-size KV cache.
    assert lane.prebuilt_bytes == (200 * MiB if fixed_kv else 0)
    # A fixed KV cache size holds no placeholder: the room is checked first.
    assert lane._post_kv_placeholder == (None if fixed_kv else "held")
    if ran:
        assert warmups == [(8192, True), (4096, True), (4096, True)]
        # The lane buffers (the attention's are per stream) on every tier's
        # stream, each at its chunk limit.
        assert reserves == [
            ("full", 8192),
            (tiers[1].stream, 4096),
            (tiers[2].stream, 4096),
        ]
        assert lane.activation_peak == 900 * MiB
        # Profiling left one tier's peak free; each tier's stream keeps its
        # own pool, so the other two (800 and 900 MiB) come on top.
        assert lane.tier_pools_mib == 1700
        assert lane.post_kv_reserve == 256 + 1700
    else:
        assert warmups == [(8192, True)]
        # The restricted tiers' streams get theirs after the KV cache.
        assert reserves == [("full", 8192)]
        assert lane.activation_peak == 800 * MiB
        assert lane.tier_pools_mib == 0
        # With a fixed KV cache size the given value is no less than the
        # estimate: the restricted tiers first run after the KV cache there.
        assert lane.post_kv_reserve == 600
    # Streams that ran stay until the process exits.
    lane._release_restricted_tiers()
    assert released == ([] if ran else [48, 24])


@pytest.mark.parametrize(
    "multimodal, given, reserve",
    [
        # Three tiers: half the 810 MiB peak each.
        (False, None, 1215),
        # The twin runs text-only jobs: the encoder's share of the peak is
        # not set aside for it.
        (True, None, 1215),
        # A given value as given, 0 included.
        (False, 100, 100),
        (False, 0, 0),
    ],
)
def test_twin_reserve_default_covers_every_tiers_text_only_peak(
    monkeypatch, multimodal, given, reserve
):
    import vllm.distributed.device_communicators.peer_copy as peer_copy
    import vllm.v1.worker.workspace as ws
    from vllm.v1.lane import prefill

    MiB = 1 << 20
    monkeypatch.setattr(ws, "WorkspaceManager", lambda *a, **k: None)
    monkeypatch.setattr(
        prefill,
        "LaneRuntime",
        lambda *a, **k: SimpleNamespace(call=lambda fn, *args: fn(*args)),
    )
    monkeypatch.setattr(prefill, "lane_takes_multimodal", lambda config: multimodal)
    monkeypatch.setattr(prefill, "_twin_off_reason", lambda main, sizes: None)

    class _Twin:
        def __init__(self, scope, workspace):
            self.scope = scope

        def call(self, fn, *args):
            return fn(*args)

    monkeypatch.setattr(prefill, "_TwinThread", _Twin)
    monkeypatch.setattr(peer_copy, "_own_streams", lambda device, n: ["comm"] * n)
    monkeypatch.setattr(torch, "empty", lambda *a, **k: "held")
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda d: 0)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    runner = SimpleNamespace(
        reserve_buffers=lambda n: None,
        warmup=lambda n, profile: (800 if n == 8192 else 810) * MiB,
        state_block_size=1072,
        encoder_peak=lambda: (2000 * MiB, 137 * MiB),
        model_state=SimpleNamespace(encoder_runner=SimpleNamespace(host_staging=None)),
        held_encoder_rows=lambda chunk, n: 6000 * n,
    )
    monkeypatch.setattr(
        prefill, "PrefillLaneRunner", lambda main, sizes=(), lender=None: runner
    )
    main = SimpleNamespace(
        device=torch.device("cpu"),
        supports_mm_inputs=True,
        model_config=SimpleNamespace(
            multimodal_config=SimpleNamespace(skip_mm_profiling=False),
            dtype=torch.float16,
            get_inputs_embeds_size=lambda: 2048,
        ),
        vllm_config=SimpleNamespace(
            prefill_lane_config=SimpleNamespace(
                hang_timeout_s=0,
                comm_timing=False,
                compact_buffers=False,
                twin_pipeline=True,
                twin_reserve_mib=given,
                post_kv_reserve_mib=64,
                cuda_graphs=False,
                multimodal=multimodal,
                multimodal_max_jobs=1,
            ),
            cache_config=SimpleNamespace(kv_cache_memory_bytes=0),
            is_ec_consumer_only=False,
        ),
    )
    tiers = [
        SimpleNamespace(
            sms=sms, stream=_FakeStream(), release=lambda: None, new_stream=list
        )
        for sms in (80, 48, 24)
    ]

    lane = PrefillLane(main, tiers, (4096, 8192))

    assert lane.twin is not None
    # The encoder raises the lane's peak above the text-only 810 MiB.
    assert (lane.activation_peak > 810 * MiB) is multimodal
    assert lane.twin_reserve_mib == reserve


@pytest.mark.parametrize("jobs", [1, 2])
def test_lane_instance_encoder_peak_holds_no_handover(monkeypatch, jobs):
    """When the lane is the instance's encoder (ECCPU ec_both), its activation
    peak is the larger of the forward's and the encoder's plus the outputs
    its jobs hold (held_encoder_rows): nothing for the main path's encoder
    cache or for outputs handed over to it, which no longer exist."""
    import vllm.v1.worker.workspace as ws
    from vllm.v1.lane import prefill

    MiB = 1 << 20
    monkeypatch.setattr(ws, "WorkspaceManager", lambda *a, **k: None)
    monkeypatch.setattr(
        prefill,
        "LaneRuntime",
        lambda *a, **k: SimpleNamespace(call=lambda fn, *args: fn(*args)),
    )
    monkeypatch.setattr(prefill, "lane_takes_multimodal", lambda config: True)
    monkeypatch.setattr(torch, "empty", lambda *a, **k: "held")
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda d: 0)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    held_rows = 6000
    runner = SimpleNamespace(
        reserve_buffers=lambda n: None,
        warmup=lambda n, profile: (800 if n == 8192 else 810) * MiB,
        state_block_size=1072,
        # A 605 MiB encoder run of which 137 MiB are its outputs.
        encoder_peak=lambda: (605 * MiB, 137 * MiB),
        model_state=SimpleNamespace(
            # ec_both stages host-resident loads.
            encoder_runner=SimpleNamespace(host_staging="staging")
        ),
        held_encoder_rows=lambda chunk, n: held_rows * n,
    )
    monkeypatch.setattr(prefill, "PrefillLaneRunner", lambda main, sizes=(): runner)
    embeds = 2048
    main = SimpleNamespace(
        device=torch.device("cpu"),
        supports_mm_inputs=True,
        model_config=SimpleNamespace(
            multimodal_config=SimpleNamespace(skip_mm_profiling=False),
            dtype=torch.float16,
            get_inputs_embeds_size=lambda: embeds,
        ),
        vllm_config=SimpleNamespace(
            prefill_lane_config=SimpleNamespace(
                hang_timeout_s=0,
                comm_timing=False,
                compact_buffers=False,
                twin_pipeline=False,
                post_kv_reserve_mib=64,
                cuda_graphs=False,
                multimodal=True,
                multimodal_max_jobs=jobs,
            ),
            cache_config=SimpleNamespace(kv_cache_memory_bytes=0),
            is_ec_consumer_only=False,
        ),
    )
    tiers = [
        SimpleNamespace(sms=sms, stream=_FakeStream(), release=lambda: None)
        for sms in (80, 48)
    ]

    lane = PrefillLane(main, tiers, (4096, 8192))

    assert lane.encoder_peak_bytes == 605 * MiB
    # The outputs coexist with either tier, including the larger peak.
    assert lane._encoder_overlap == jobs * held_rows * embeds * 2
    assert lane.activation_peak == 810 * MiB + lane._encoder_overlap


def test_kv_only_draft_reserves_only_its_top_k_buffers(monkeypatch):
    # The draft's KV-only prefill reads the QSA top-k buffer but no attention
    # workspace, and runs no GDN prefill or MoE.
    from vllm.models.qwen4_exp.nvidia import model as qwen4
    from vllm.models.qwen4_exp.nvidia import mtp as qwen4_mtp

    seen: list[tuple[str, int, bool]] = []

    class _Attn(qwen4.Qwen4ExpQSAAttention):
        def __init__(self):
            torch.nn.Module.__init__(self)

        def reserve_lane_buffers(self, max_tokens, kv_only=False):
            seen.append(("qsa", max_tokens, kv_only))

    class _GDN(qwen4.QwenGatedDeltaNetAttention):
        def __init__(self):
            torch.nn.Module.__init__(self)

        def reserve_lane_native_prefill_workspace(self, tokens):
            seen.append(("gdn", tokens, False))

    class _Model(torch.nn.Module):
        def __init__(self, kv_only):
            super().__init__()
            self.attn = _Attn()
            self.gdn = _GDN()
            self.model = torch.nn.Module()
            self.model.supports_kv_only_prefill = kv_only

        # The MTP wrapper's own property: the lane holds the wrapper.
        supports_last_row_prefill = qwen4_mtp.Qwen4ExpMTP.supports_last_row_prefill

    qwen4._reserve_lane_buffers(_Model(False), 8192)
    assert seen == [("qsa", 8192, False), ("gdn", 8192, False)]
    seen.clear()
    qwen4._reserve_lane_buffers(_Model(True), 8192)
    assert seen == [("qsa", 8192, True)]


@pytest.mark.parametrize(
    "backend, original, state, reserved",
    [
        # TP4 Qwen4: K4/V8, at its own V heads.
        ("flashqla_sm70", True, torch.float32, [(8192, 8)]),
        # Triton GDN, or FlashQLA through its VLK kernels: no native prefill.
        ("triton", True, torch.float32, []),
        ("flashqla_sm70", False, torch.float32, []),
        # The native kernel takes FP32 recurrent states only.
        ("flashqla_sm70", True, torch.float16, []),
    ],
)
def test_lane_gdn_reserve_follows_the_native_prefill(
    monkeypatch, backend, original, state, reserved
):
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn

    seen: list[tuple[int, int]] = []
    monkeypatch.setattr(
        gdn, "_sm70_native_gdn_prefill_workspace", lambda t, h: seen.append((t, h))
    )
    monkeypatch.setattr(
        gdn, "_sm70_flashqla_original_prefill_enabled", lambda: original
    )
    layer = object.__new__(gdn.QwenGatedDeltaNetAttention)
    torch.nn.Module.__init__(layer)
    layer.num_k_heads, layer.num_v_heads, layer.tp_size = 16, 32, 4
    layer.head_k_dim = layer.head_v_dim = 128
    layer._sm70_native_prefill = True
    layer.gdn_prefill_backend = backend
    layer.get_state_dtype = lambda: (torch.float16, state)
    layer.reserve_lane_native_prefill_workspace(8192)
    assert seen == reserved


@pytest.mark.parametrize(
    "dcp, host_passes, kv_only, expected",
    [
        # GPU KV, or host KV gathering a prefill's union: the readers take
        # the layer's heads.
        (False, False, False, [(8192, 8, torch.float16, False)]),
        # Host KV prefill in passes takes the Triton reader (no positions).
        (False, True, False, []),
        # DCP: the heads gathered over the ranks, into FP32 partials, and
        # the all-to-all combine's buffers.
        (True, False, False, [(8192, 12, torch.float32, True), "a2a 8192"]),
        # Host KV prefill in passes: the readers take a pass of rows at a
        # time, the all-to-all the whole batch.
        (True, True, False, [(256, 12, torch.float32, True), "a2a 8192"]),
        (False, False, True, []),
    ],
)
def test_qsa_layer_reserves_the_readers_of_its_lane_prefill(
    monkeypatch, dcp, host_passes, kv_only, expected
):
    from vllm.models.qwen4_exp.nvidia import qsa as qsa_layer
    from vllm.v1.attention.ops import dcp_alltoall

    seen: list[object] = []
    monkeypatch.setattr(
        qsa_layer,
        "reserve_qsa_prefill_workspaces",
        lambda rows, heads, kv_dtype, out_dtype, device, *, dcp, **kw: seen.append(
            (rows, heads, out_dtype, dcp)
        ),
    )
    monkeypatch.setattr(
        dcp_alltoall,
        "reserve_dcp_a2a_workspace",
        lambda tokens, *a: seen.append(f"a2a {tokens}"),
    )
    layer = object.__new__(qsa_layer.Qwen4ExpQSAAttention)
    torch.nn.Module.__init__(layer)
    layer._topk_indices_buffer = torch.empty(4, 2051, dtype=torch.int32)
    layer._dcp_local_indices_buffer = torch.empty(4, 2051) if dcp else None
    layer._dcp_partial_output_buffer = torch.empty(4, 12, 256) if dcp else None
    layer._dcp_partial_lse_buffer = torch.empty(4, 12) if dcp else None
    layer.qsa_dcp_sharded = dcp
    layer.sm70_qsa_prefill_page4 = False
    layer.sm70_qsa_tuning = qsa_layer.sm70_qsa_tuning()
    layer._qsa_host_passes = host_passes
    layer._qsa_unflagged_rows = 48
    layer.kv_cache_dtype = "int8"
    layer.num_heads = 8
    layer.indexer = SimpleNamespace(token_topk=2048, compress_ratio=4)
    layer.cp_kv_cache_interleave_size = 1
    layer.impl = SimpleNamespace(
        dcp_combine=dcp_alltoall.dcp_a2a_lse_reduce, dcp_world_size=2
    )
    layer.reserve_lane_buffers(8192, kv_only=kv_only)
    assert seen == expected


@pytest.mark.parametrize(
    "heads, codec, dcp, reads",
    [
        # TP4 (H4): the rows as they are.
        (4, "int8", False, [(8192, 4)]),
        # TP2 (H8): only a prefill takes the native reader, as twice the rows
        # of H4.
        (8, "int8", False, [(16384, 4)]),
        (8, "fp8_e4m3_per_token_head", False, []),
        (12, "int8", False, [(8192, 12)]),
        # DCP: an H8 prefill takes the row reader (H12: the test below).
        (8, "int8", True, []),
        # A KV cache without a native INT8 reader.
        (8, "auto", False, []),
    ],
)
def test_qsa_prefill_reserve_follows_the_reader_routes(
    monkeypatch, heads, codec, dcp, reads
):
    from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops
    from vllm.models.qwen4_exp.nvidia.ops import qsa_int8

    monkeypatch.setattr(qsa_ops, "_SM70_QSA_GROUPED_PAGE4", True)
    # The FP16 plan is checked separately. This test records INT8 reservations.
    monkeypatch.setattr(qsa_ops, "_reserve_grouped_page4_plan", lambda *args: None)
    seen: list[tuple[int, int]] = []
    monkeypatch.setattr(
        qsa_int8,
        "_reserve_native_grouped",
        lambda rows, h, out_dtype, device: seen.append((rows, h)),
    )
    qsa_ops.reserve_qsa_prefill_workspaces(
        8192,
        heads,
        codec,
        torch.float16,
        torch.device("cpu"),
        dcp=dcp,
        unflagged_rows=48,
    )
    assert seen == reads


@pytest.mark.parametrize(
    "codec, sm70, unflagged_rows, reads",
    [
        # INT8 on SM70: flagged prefill batches take native_rows; only a
        # decode step or a capture would take native_grouped, under 256 rows.
        ("int8", True, 48, []),
        # Captured or decode batches of 256 rows and more do take it.
        ("int8", True, 512, [(512, 12)]),
        # E4M3 per token and head, or another device, have no rows reader.
        ("fp8_per_token_head", True, 48, [(8192, 12)]),
        ("int8", False, 48, [(8192, 12)]),
    ],
)
def test_dcp_grouped_reserve_leaves_out_what_the_rows_reader_reads(
    monkeypatch, codec, sm70, unflagged_rows, reads
):
    from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops
    from vllm.models.qwen4_exp.nvidia.ops import qsa_int8

    monkeypatch.setattr(
        qsa_int8.current_platform, "is_device_capability", lambda c: sm70 and c == 70
    )
    seen: list[tuple[int, int]] = []
    monkeypatch.setattr(
        qsa_int8,
        "_reserve_native_grouped",
        lambda rows, h, out_dtype, device: seen.append((rows, h)),
    )
    qsa_ops.reserve_qsa_prefill_workspaces(
        8192,
        12,
        codec,
        torch.float16,
        torch.device("cpu"),
        dcp=True,
        unflagged_rows=unflagged_rows,
    )
    assert seen == reads


@pytest.mark.parametrize(
    "heads, codec, dcp, rows, plans",
    [
        # TP4 (H4) GPU FP16 KV: the grouped plan for the rows as they are.
        (4, "auto", False, 8192, [(8192, 4)]),
        # TP2 (H8): a prefill folds to twice the rows of H4.
        (8, "auto", False, 8192, [(16384, 4)]),
        # Scalar E4M3: the page4 readers take H6 only.
        (8, "fp8_e4m3", False, 8192, []),
        # DCP: the plan of an H6 slice of the gathered H12, from 256 rows.
        (12, "auto", True, 8192, [(8192, 6)]),
        (12, "auto", True, 128, []),
    ],
)
def test_fp16_prefill_reserve_plans_the_grouped_reader(
    monkeypatch, heads, codec, dcp, rows, plans
):
    import sys

    from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops
    from vllm.models.qwen4_exp.nvidia.ops import qsa_int8

    flash = SimpleNamespace(flash_attn_v100_cuda=object())
    monkeypatch.setitem(sys.modules, "flash_attn_v100", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "flash_attn_v100.flash_attn_interface", flash)
    monkeypatch.setattr(qsa_ops, "_SM70_QSA_XQA_PAGE4", True)
    monkeypatch.setattr(qsa_ops, "_SM70_QSA_GROUPED_PAGE4", True)
    monkeypatch.setattr(
        qsa_ops.current_platform, "is_device_capability", lambda c: c == 70
    )
    monkeypatch.setattr(qsa_ops, "_qsa_grouped_page4_supported", lambda f, kv: True)
    seen: list[tuple[int, int]] = []
    monkeypatch.setattr(
        qsa_ops,
        "_reserve_grouped_page4_plan",
        lambda rows, h, device: seen.append((rows, h)),
    )
    # FP16 takes no INT8 scratch.
    monkeypatch.setattr(qsa_int8, "_reserve_native_grouped", None)
    qsa_ops.reserve_qsa_prefill_workspaces(
        rows,
        heads,
        codec,
        torch.float32,
        torch.device("cpu"),
        dcp=dcp,
        unflagged_rows=48,
    )
    assert seen == plans


def test_reserved_grouped_buffers_are_the_readers_own(monkeypatch):
    # The reserve creates the reader's per-stream buffers under the reader's
    # own keys: a later read of up to as many rows on that stream allocates
    # nothing; another stream gets its own.
    from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops
    from vllm.models.qwen4_exp.nvidia.ops import qsa_int8

    stream = SimpleNamespace(cuda_stream=1)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(qsa_ops, "_SM70_QSA_GROUPED_PAGE4_SCRATCH", {})
    monkeypatch.setattr(qsa_ops, "_SM70_QSA_GROUPED_PAGE4_WORKSPACES", {})
    device = torch.device("cpu")

    def ptrs(rows):
        q = torch.empty(rows, 4, 256, dtype=torch.float16)
        bufs = qsa_int8._grouped_buffers(q, rows, torch.float16)
        return [b.data_ptr() for b in bufs]

    qsa_int8._reserve_native_grouped(1024, 4, torch.float16, device)
    reserved = ptrs(1024)
    assert ptrs(1000) == reserved
    stream = SimpleNamespace(cuda_stream=2)
    assert ptrs(1024)[0] != reserved[0]
    # The FP16 readers' plan: the same getter, without the scratch.
    qsa_ops._reserve_grouped_page4_plan(2048, 4, device)
    plan = qsa_ops._qsa_grouped_page4_workspace(torch.empty(2048, 4, 256))
    assert plan[0].data_ptr() == ptrs(2048)[2]


def test_lane_reserves_the_draft_models_buffers_too(monkeypatch):
    # The draft's KV-only prefill only runs after the KV cache exists; its
    # scratch (an MTP layer's own top-k buffer) is created before it.
    from vllm.v1.lane import prefill

    reserved: list[tuple[str, int]] = []
    monkeypatch.setattr(
        prefill, "lane_reserve", lambda model: lambda m, n: reserved.append((m, n))
    )
    runner = object.__new__(PrefillLaneRunner)
    runner.model = "target"
    runner.speculator = SimpleNamespace(model="draft")
    runner.reserve_buffers(8192)
    assert reserved == [("target", 8192), ("draft", 8192)]
    reserved.clear()
    runner.speculator = None
    runner.reserve_buffers(8192)
    assert reserved == [("target", 8192)]


@pytest.mark.parametrize(
    "free_mib, headroom_mib, ready",
    [
        # 800 MiB profiled peak + 512 MiB reserve = 1312 MiB needed.
        (1400, 0, True),
        # Enough for the reserve alone, not for the peak on top of it.
        (1000, 0, False),
        # A fixed KV cache: the main path's later scratch and graph pools
        # come off what is free first.
        (1400, 200, False),
    ],
)
def test_lane_precheck_counts_peak_and_main_headroom(
    monkeypatch, free_mib, headroom_mib, ready
):
    from vllm.v1.lane import prefill

    MiB = 1 << 20
    monkeypatch.setattr(
        torch.accelerator, "get_memory_info", lambda d: (free_mib * MiB, 0)
    )
    monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda d: 0)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda d: 0)
    monkeypatch.setattr(prefill, "_any_rank", lambda flag, config: flag)
    monkeypatch.setattr(prefill, "_max_rank", lambda value, config: value)
    lane = object.__new__(PrefillLane)
    lane.tiers = []
    lane.tiers_ran_before_kv = False
    lane._comm_timer = None
    lane.main = SimpleNamespace(
        device=torch.device("cpu"), host_history=None, vllm_config=_lane_on()
    )
    lane.post_kv_reserve = 512
    lane.activation_peak = 800 * MiB
    lane.main_headroom = headroom_mib * MiB
    lane.prebuilt_bytes = 0
    lane.hang_timeout_s = 0
    lane.comm_timing = False
    lane._post_kv_placeholder = torch.empty(1)
    lane.scope = SimpleNamespace(reserved_bytes=lambda: 0)
    lane.runtime = SimpleNamespace(
        call=lambda fn: (100 * MiB, 800 * MiB, [800 * MiB]), serve=lambda: None
    )
    shut = []
    lane.shutdown = lambda: shut.append(True)
    assert lane.finish_setup() is ready
    assert shut == ([] if ready else [True])


@pytest.mark.parametrize(
    "free_mib, ready",
    [
        # The lane needs 800 + 512 MiB beyond the fixed KV cache less the
        # grouped plan it bills (profile_run made that plan already) and the
        # main path's headroom: 2700 - (1200 - 100) - 200 = 1400. Taking the
        # billed plan as still to come would leave 1300.
        (2700, True),
        # Really short: 2600 - 1100 - 200 = 1300.
        (2600, False),
    ],
)
def test_fixed_kv_precheck_takes_back_the_billed_grouped_plan(
    monkeypatch, free_mib, ready
):
    from vllm.v1.core import kv_cache_utils
    from vllm.v1.lane import prefill

    MiB = 1 << 20
    monkeypatch.setattr(
        torch.accelerator, "get_memory_info", lambda d: (free_mib * MiB, 0)
    )
    monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda d: 0)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda d: 0)
    monkeypatch.setattr(prefill, "_any_rank", lambda flag, config: flag)
    monkeypatch.setattr(
        kv_cache_utils,
        "long_context_fixed_kv_grouped_plan_bytes",
        lambda config, specs: 100 * MiB,
    )
    lane = object.__new__(PrefillLane)
    lane.main = SimpleNamespace(
        device=torch.device("cpu"),
        vllm_config=_lane_on(),
        get_kv_cache_spec=lambda: {},
    )
    lane.post_kv_reserve = 512
    lane.activation_peak = 800 * MiB
    lane.main_headroom = 200 * MiB
    lane.prebuilt_bytes = 0
    assert lane.fits_after_fixed_kv(1200 * MiB) is ready


class _Exited(Exception):
    pass


def _watchdog_lane(chunk):
    import threading

    lane = object.__new__(PrefillLane)

    lane.tiers = []

    lane._comm_timer = None
    lane.tiers = [SimpleNamespace(sms=80), SimpleNamespace(sms=48)]
    lane._chunk_in_flight = chunk
    lane._watchdog_stop = threading.Event()
    return lane


def test_lane_watchdog_exits_on_a_hung_chunk(monkeypatch):
    import time

    from vllm.v1.lane import prefill

    def exit_(code):
        raise _Exited(code)

    monkeypatch.setattr(prefill.os, "_exit", exit_)
    monkeypatch.setattr(prefill.faulthandler, "dump_traceback", lambda **kw: None)
    lane = _watchdog_lane((time.monotonic() - 10.0, 3, 0, 2048, 1, 2))
    with pytest.raises(_Exited) as e:
        lane._watch_hangs(0.04)
    assert e.value.args == (70,)


def test_lane_watchdog_watches_the_twin_threads_forward(monkeypatch):
    # A pipelined segment has a forward on each lane thread: the one that
    # started first is the one the watchdog times.
    import time

    from vllm.v1.lane import prefill

    def exit_(code):
        raise _Exited(code)

    monkeypatch.setattr(prefill.os, "_exit", exit_)
    monkeypatch.setattr(prefill.faulthandler, "dump_traceback", lambda **kw: None)
    lines: list[str] = []
    monkeypatch.setattr(
        prefill.logger, "critical", lambda msg, *a: lines.append(msg % a)
    )
    lane = _watchdog_lane((time.monotonic(), 3, 4096, 6144, 0, 0))
    lane._twin_in_flight = (time.monotonic() - 10.0, 3, 6144, 8192, 0, 0)
    with pytest.raises(_Exited):
        lane._watch_hangs(0.04)
    assert "chunk [6144, 8192)" in lines[0]


_ABORTED = "'tp_lane:0': peer-copy group was aborted"


@pytest.mark.parametrize(
    "first, first_error, then, raised",
    [
        # The twin's forward fails and aborts the lane's collectives; the lane
        # thread, inside a collective, then fails with the aborted group's
        # error: the segment raises the twin's error.
        (1, ValueError("the forward failed"), PeerCopyError(_ABORTED), "first"),
        # The other way round; the twin, waiting for the baton, is woken.
        (0, ValueError("the forward failed"), PipelineAborted("woken"), "first"),
        # Shutdown aborts the group under the twin's collective, then the lane
        # thread's own forward fails: its error is the one to report.
        (1, PeerCopyError(_ABORTED), RuntimeError("CUDA out of memory"), "then"),
        (0, PeerCopyError(_ABORTED), RuntimeError("CUDA out of memory"), "then"),
        # Two errors of their own: the first is kept.
        (1, ValueError("the forward failed"), RuntimeError("another"), "first"),
        # Shutdown, the other thread woken: the abort is raised.
        (1, PeerCopyError(_ABORTED), PipelineAborted("woken"), "first"),
        # Either runner out of memory, the other then failing in the aborted
        # group; and an abort, then an out-of-memory error of its own.
        (0, torch.OutOfMemoryError("oom"), PeerCopyError(_ABORTED), "first"),
        (1, torch.OutOfMemoryError("oom"), PipelineAborted("woken"), "first"),
        (0, PeerCopyError(_ABORTED), torch.OutOfMemoryError("oom"), "then"),
        (1, PeerCopyError(_ABORTED), torch.OutOfMemoryError("oom"), "then"),
    ],
)
@pytest.mark.parametrize("tier", [0, 1])
@pytest.mark.parametrize("sync_fails", [False, True])
def test_a_pipelined_segment_raises_the_first_failure(
    monkeypatch, first, first_error, then, raised, tier, sync_fails
):
    from concurrent.futures import Future

    from vllm.v1.lane import pipeline as lp

    monkeypatch.setattr(
        ps, "get_tp_group", lambda: SimpleNamespace(device_communicator=None)
    )
    monkeypatch.setattr(ps, "set_tp_lane_concurrent", lambda on: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    lane = _watchdog_lane(None)
    lane.runner = SimpleNamespace(
        enter_job=lambda *a: None, host_history=None, full_tier_mode=None
    )

    class Stream:
        def __init__(self):
            self.synced = 0

        def wait_stream(self, other):
            pass

        def synchronize(self):
            self.synced += 1
            if sync_fails:
                raise RuntimeError("CUDA error: an illegal memory access")

    compute, comm = [Stream(), Stream()], [Stream(), Stream()]
    lane.twin_runner, lane.pipeline_streams = SimpleNamespace(), comm
    lane.tiers = [SimpleNamespace(sms=80, stream=compute[0])]
    lane.tiers.append(SimpleNamespace(sms=48, stream=compute[1]))
    lane.scope = SimpleNamespace(stream=compute[0])
    seen = []

    def seat(runner, s, baton, job, spans, stream, stop, tier):
        seen.append(stream)
        with baton.seat(s):
            if s == first:
                raise first_error
            deadline = time.monotonic() + 10
            while baton.first_error is None:
                assert time.monotonic() < deadline
                time.sleep(1e-3)
            raise then

    def start(fn, *args):
        fut: Future = Future()

        def run():
            try:
                fut.set_result(fn(*args))
            except BaseException as e:  # noqa: BLE001
                fut.set_exception(e)

        threading.Thread(target=run).start()
        return fut

    lane._pipeline_seat = seat
    lane.twin = SimpleNamespace(start=start)
    job = SimpleNamespace(job_id=3, host_hot_ids=None)
    with pytest.raises(BaseException) as info:
        lane._pipelined(job, [(0, 4896), (4896, 9792)], [0, 1, 2], tier)
    assert info.value is (first_error if raised == "first" else then)
    assert not lp.active
    # Both runners queued on the tier's stream; before the failure is raised
    # its compute and collective streams are synchronized, the other tier's
    # left alone (the runtime synchronizes the full tier's).
    assert seen == [compute[tier]] * 2
    assert [compute[tier].synced, comm[tier].synced] == [1, 1]
    assert [compute[1 - tier].synced, comm[1 - tier].synced] == [0, 0]


class _SyncedStream:
    """A stream that counts its synchronizations (and may fail them)."""

    def __init__(self, fails=False):
        self.synced = 0
        self.fails = fails

    def wait_stream(self, other):
        pass

    def wait_event(self, event):
        pass

    def synchronize(self):
        self.synced += 1
        if self.fails:
            raise RuntimeError("CUDA error: an illegal memory access")


@pytest.mark.parametrize("tier", [0, 1])
def test_a_segment_that_fails_entering_the_job_is_synchronized_and_reported(
    monkeypatch, tier
):
    # The segment's first work on the tier's stream (enter_job: the Host KV
    # hot map) fails before the runners start: the tier's streams are
    # synchronized before the job is reported failed, the lane thread goes
    # on, and the error is the original one.
    from vllm.v1.lane import pipeline as lp

    monkeypatch.setattr(ps, "set_tp_lane_concurrent", lambda on: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    oom = torch.OutOfMemoryError("hot map block IDs")

    def enter_job(*args):
        raise oom

    lane = _watchdog_lane(None)
    lane.runner = SimpleNamespace(
        enter_job=enter_job, host_history=None, full_tier_mode=None
    )
    compute, comm = (
        [_SyncedStream(), _SyncedStream()],
        [_SyncedStream(), _SyncedStream()],
    )
    lane.twin_runner, lane.pipeline_streams = SimpleNamespace(), comm
    lane.tiers = [SimpleNamespace(sms=80, stream=compute[0])]
    lane.tiers.append(SimpleNamespace(sms=48, stream=compute[1]))
    lane.scope = SimpleNamespace(stream=compute[0])
    lane.twin = SimpleNamespace(start=lambda *a: pytest.fail("twin started"))
    job = SimpleNamespace(job_id=3, host_hot_ids=None)
    seen: dict[str, Any] = {}

    def run():
        try:
            lane._pipelined(job, [(0, 4896), (4896, 9792)], [0, 1, 2], tier)
        except BaseException as e:
            seen["error"] = e
            raise
        yield

    rt = _runtime()

    def completed():
        seen.setdefault("synced", [compute[tier].synced, comm[tier].synced])

    rt.on_completion = completed
    rt.submit(3, run)
    report = _wait_all(rt, 1)
    alive = rt._thread.is_alive()
    rt.shutdown()
    assert report.failed == {3} and alive
    assert seen["error"] is oom and not lp.active
    assert seen["synced"] == [1, 1]
    assert [compute[1 - tier].synced, comm[1 - tier].synced] == [0, 0]


# The exit stub ends the lane thread with SystemExit, as os._exit ends it.
@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
@pytest.mark.parametrize("completion_fails", [False, True])
@pytest.mark.parametrize("job_fails", [True, False])
def test_a_cuda_error_that_outlives_a_job_exits_the_worker(
    monkeypatch, caplog_vllm, job_fails, completion_fails
):
    # The runtime's synchronize after a job fails too (an illegal address
    # stays): the job is reported failed, with its own error logged, and only
    # then the worker exits, instead of leaving the lane thread gone and jobs
    # waiting. Also when reporting it fails (the report pipe is closed).
    from vllm.v1.lane import runtime as lr

    events: list[tuple[str, int]] = []
    exited = threading.Event()

    def exit_(code):
        events.append(("exit", code))
        exited.set()
        raise SystemExit(code)  # os._exit does not return

    monkeypatch.setattr(lr.os, "_exit", exit_)
    monkeypatch.setattr(
        torch.cuda, "Event", lambda: SimpleNamespace(record=lambda: None)
    )
    rt = _runtime()
    rt.stream = _SyncedStream(fails=True)

    def completed():
        events.append(("completion", rt._num_pending))
        if completion_fails:
            raise BrokenPipeError("the report pipe is closed")

    rt.on_completion = completed

    def run():
        if job_fails:
            raise torch.OutOfMemoryError("the job's own")
        yield from ()

    rt.submit(1, run)
    # Bounded: before the fix the lane thread died here and nothing reported.
    report = rt.take_report(wait_s=10.0)
    assert exited.wait(10)
    rt.stream = None
    rt.shutdown()
    assert report.failed == {1} and not report.finished
    assert events == [("completion", 0), ("exit", 70)]
    assert ("the job's own" in caplog_vllm.text) == job_fails
    assert "Exiting this worker" in caplog_vllm.text
    assert "illegal memory access" in caplog_vllm.text


def test_lane_watchdog_times_each_pipelined_forward_from_its_start(monkeypatch):
    # Forward 0 (lane thread) runs 0-65 s, forward 1 (twin thread) from 65 s.
    # At 125 s the lane thread waits to run forward 2: forward 1 has run 60 s,
    # under a 120 s limit, and forward 0's record is gone.
    import contextlib

    from vllm.v1.lane import prefill

    clock = [0.0]
    monkeypatch.setattr(prefill.time, "monotonic", lambda: clock[0])
    exits: list[int] = []
    monkeypatch.setattr(prefill.os, "_exit", exits.append)
    monkeypatch.setattr(prefill.faulthandler, "dump_traceback", lambda **kw: None)
    lane = _watchdog_lane(None)
    lane.tiers = [SimpleNamespace(sms=80), SimpleNamespace(sms=48)]
    lane.main_load = 0
    lane._agree_max = lambda value: value

    def acquire(n):
        if n == 2:
            clock[0] = 125.0
            lane._twin_in_flight = (65.0, 3, 4896, 9792, 0, 0)
            waits = iter([False, True])
            lane._watchdog_stop = SimpleNamespace(wait=lambda t: next(waits))
            lane._watch_hangs(120.0)

    baton = SimpleNamespace(
        seat=lambda seat: contextlib.nullcontext(),
        acquire=acquire,
        round=contextlib.nullcontext,
        end_chunk=lambda n: None,
    )

    def run_chunk(new_req, lo, hi, fresh):
        clock[0] += 65.0

    runner = SimpleNamespace(model_state=SimpleNamespace(), run_chunk=run_chunk)
    job = SimpleNamespace(job_id=3, new_req=SimpleNamespace(num_computed_tokens=0))
    spans = [(0, 4896), (4896, 9792), (9792, 14688)]
    lane._pipeline_seat(runner, 0, baton, job, spans, None, _PipelineStop(3), 0)
    assert exits == []
    assert lane._chunk_in_flight is None


def test_lane_watchdog_leaves_running_chunks_alone(monkeypatch):
    import threading
    import time

    from vllm.v1.lane import prefill

    exits: list[int] = []
    monkeypatch.setattr(prefill.os, "_exit", exits.append)
    lane = _watchdog_lane(None)
    t = threading.Thread(target=lane._watch_hangs, args=(0.04,))
    t.start()
    time.sleep(0.05)
    lane._chunk_in_flight = (time.monotonic(), 3, 0, 2048, 0, 0)
    time.sleep(0.02)
    lane._chunk_in_flight = None
    lane._watchdog_stop.set()
    t.join(1)
    assert not t.is_alive()
    assert exits == []


# -- start-up checks --------------------------------------------------------


def _layer(holds: bool, spec: bool = True):
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase

    class Layer(torch.nn.Module, AttentionLayerBase):
        lane_enter_layer = holds

        def get_attn_backend(self):
            raise NotImplementedError

        def get_kv_cache_spec(self, vllm_config):
            return object() if spec else None

    return Layer()


def _qsa_layer():
    """A Qwen4Exp QSA layer's module tree, of the real classes: the layer, its
    indexer and the indexer's two caches (attention layers with a KV spec)."""
    from vllm.models.qwen4_exp.common.qsa_cache import (
        QSACompressedKeyCache,
        QSAKeyStateCache,
    )
    from vllm.models.qwen4_exp.nvidia.indexer_qsa import QSAIndexer
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAAttention

    def bare(cls):
        module = object.__new__(cls)
        torch.nn.Module.__init__(module)
        return module

    layer, indexer = bare(Qwen4ExpQSAAttention), bare(QSAIndexer)
    indexer.raw_key_cache = bare(QSAKeyStateCache)
    indexer.compressed_key_cache = bare(QSACompressedKeyCache)
    layer.indexer = indexer
    return layer


@pytest.mark.parametrize(
    "case, reason",
    [
        ("supported", None),
        ("qsa", None),
        ("graphs", "the lane captures CUDA graphs"),
        ("reserved_sms", "main_reserved_sms"),
        ("nccl", "the lane's TP collectives are not peer-copy ones"),
        ("other_attention", "Layer layers do not hold a pipelined forward back"),
    ],
)
def test_twin_off_reasons(monkeypatch, case, reason):
    from vllm.distributed.device_communicators.peer_copy import (
        PeerCopyCommunicator,
    )
    from vllm.v1.lane import prefill

    comm = object() if case == "nccl" else object.__new__(PeerCopyCommunicator)
    monkeypatch.setattr(
        ps, "get_tp_group", lambda: SimpleNamespace(device_communicator=comm)
    )
    # Layers without a KV cache (an encoder's) do not count.
    layers = [_qsa_layer() if case == "qsa" else _layer(True)]
    layers.append(_layer(False, spec=False))
    if case == "other_attention":
        layers.append(_layer(False))
    model = torch.nn.ModuleList(layers)
    main = SimpleNamespace(
        vllm_config=SimpleNamespace(
            prefill_lane_config=SimpleNamespace(
                main_reserved_sms=2 if case == "reserved_sms" else 0
            ),
            cache_config=SimpleNamespace(kv_cache_memory_bytes=None),
            kernel_config=SimpleNamespace(
                long_context_kv=SimpleNamespace(enabled=False)
            ),
        ),
        get_model=lambda: model,
    )
    got = prefill._twin_off_reason(main, [4896] if case == "graphs" else [])
    assert got == reason or (reason and got.startswith(reason))


def _fake_main(model, enabled=True, by_default=True):
    vllm_config = SimpleNamespace(
        prefill_lane_config=SimpleNamespace(
            enabled=enabled,
            enabled_by_default=by_default,
            sm_tiers=[56],
            main_reserved_sms=2,
            main_coresident_sms=0,
            chunk_tokens=4096,
            chunk_tokens_full=6144,
            comm_backend="nccl",
            peer_copy_staging_mib=64,
            peer_copy_staging="device",
            peer_copy_one_step_kib=None,
            peer_copy_pairwise_min_kib=None,
            peer_copy_concurrent_min_kib=None,
            gil_switch_interval_s=None,
            comm_timing=False,
            hang_timeout_s=120.0,
        ),
        kernel_config=SimpleNamespace(
            long_context_kv=SimpleNamespace(enabled=False, main_kv_placement="host"),
            ple_disk_cascade_active=False,
            sm70_hcx_active=False,
            sm70_fp8=SimpleNamespace(prefill_visible_dense_mm=None),
            sm70_awq=SimpleNamespace(enabled=None, prefill_exact_dense=None),
        ),
        quant_config=None,
        model_config=SimpleNamespace(enable_return_routed_experts=False),
        kv_transfer_config=None,
        speculative_config=None,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8192, max_num_seqs=16),
        parallel_config=SimpleNamespace(cpu_distributed_timeout_seconds=None),
    )
    main = SimpleNamespace(model=model, speculator=None, _ple_offload_connector=None)
    return main, vllm_config


class _UndeclaredModel:
    pass


def test_lane_stays_off_for_undeclared_models(monkeypatch):
    from vllm.v1.lane import prefill

    def no_partition(*args, **kwargs):
        raise AssertionError("must not get as far as the partition")

    monkeypatch.setattr("vllm.v1.lane.partition.create_partition", no_partition)
    monkeypatch.setattr(prefill, "_any_rank", lambda flag, config: flag)
    assert PrefillLane.create(*_fake_main(_UndeclaredModel())) is None
    assert PrefillLane.create(*_fake_main(_UndeclaredModel(), enabled=False)) is None


def test_lane_stays_off_when_unsupported(monkeypatch):
    from vllm.v1.lane import prefill

    class Declared:
        pass

    monkeypatch.setattr(prefill, "_any_rank", lambda flag, config: flag)
    monkeypatch.setitem(ls._LANE_SUPPORT, Declared, (("x",), None))
    main, vllm_config = _fake_main(Declared())
    vllm_config.kernel_config.long_context_kv.enabled = True
    vllm_config.kernel_config.long_context_kv.main_kv_placement = "gpu"
    assert PrefillLane.create(main, vllm_config) is None
    # Turned on explicitly: start-up fails, naming the reason.
    vllm_config.prefill_lane_config.enabled_by_default = False
    with pytest.raises(RuntimeError, match="cannot run: long_context_kv with GPU"):
        PrefillLane.create(main, vllm_config)


def test_main_reserved_sms_default():
    from vllm.config.lane import PrefillLaneConfig

    config = PrefillLaneConfig(enabled=True)
    config.resolve({})
    assert config.comm_backend == "peer_copy"
    assert config.main_reserved_sms == 0
    config = PrefillLaneConfig(enabled=True, comm_backend="nccl")
    config.resolve({})
    assert config.main_reserved_sms == 2
    config = PrefillLaneConfig(enabled=True)
    config.resolve({"main_reserved_sms": 4})
    assert config.main_reserved_sms == 4
    config = PrefillLaneConfig(enabled=True)
    config.resolve({})
    assert config.main_coresident_sms == 0
    assert config.gil_switch_interval_s == 1e-4
    assert config.peer_copy_staging_mib == 64
    assert config.peer_copy_pairwise_min_kib is None  # decided when the lane starts
    config = PrefillLaneConfig(enabled=True, gil_switch_interval_s=0.005)
    config.resolve({})
    assert config.gil_switch_interval_s == 0.005
    config = PrefillLaneConfig(enabled=True, main_reserved_sms=0)
    config.resolve({"main_reserved_sms": 4})
    assert config.main_reserved_sms == 0


def _stub_partitions(monkeypatch, released):
    # V100 sizes: 80 SMs, 2-SM granularity, as full_partition/create_partition.
    from vllm.v1.lane import partition as lp

    granularity = lp.sm_granularity(7)

    class Part(lp.SmPartition):
        def release(self):
            released.append(self.sms)

    def full(device, reserved):
        return Part(
            sms=granularity.round_down(80 - reserved), total_sms=80, stream=None
        )

    def restricted(device, sms):
        return Part(sms=granularity.round_up(sms), total_sms=80, stream=None)

    monkeypatch.setattr(lp, "full_partition", full)
    monkeypatch.setattr(lp, "create_partition", restricted)


def _declared_main(monkeypatch, any_rank):
    from vllm.v1.lane import prefill

    class Declared:
        pass

    warnings: list[str] = []
    monkeypatch.setitem(ls._LANE_SUPPORT, Declared, (("x",), None, None))
    monkeypatch.setattr(prefill, "_any_rank", any_rank)
    monkeypatch.setattr(
        prefill.logger, "warning", lambda msg, *a: warnings.append(msg % a)
    )
    main, vllm_config = _fake_main(Declared())
    main.device = torch.device("cpu")
    return main, vllm_config, warnings


def test_lane_off_when_a_tier_exceeds_the_full_tier(monkeypatch):
    # Every tier leaves main_reserved_sms to the main path: 77 rounds up to
    # 78, more than the 76 SMs the full tier keeps with 4 reserved.
    released: list[int] = []
    _stub_partitions(monkeypatch, released)
    main, vllm_config, warnings = _declared_main(monkeypatch, lambda flag, config: flag)
    vllm_config.prefill_lane_config.main_reserved_sms = 4
    vllm_config.prefill_lane_config.sm_tiers = [77]
    assert PrefillLane.create(main, vllm_config) is None
    assert "larger than the full tier (76 of 80 SMs" in warnings[-1]
    assert released == [76, 78]


@pytest.mark.parametrize("coresident,cap", [(20, 16), (1, 32), (0, 32), (80, 1)])
def test_lane_caps_its_nccl_ctas(monkeypatch, coresident, cap):
    # 80 SMs: half of what the main path's all-at-once kernel leaves, rounded
    # down to a power of two (Flash-Next 20 -> 30 -> 16, Qwen4 1 -> 39 -> 32).
    from vllm.distributed import parallel_state

    class Stop(Exception):
        pass

    caps: list[int] = []

    def init_lane(nccl_max_ctas=None, peer_copy=None):
        assert peer_copy is None
        caps.append(nccl_max_ctas)
        raise Stop

    _stub_partitions(monkeypatch, [])
    main, vllm_config, _ = _declared_main(monkeypatch, lambda flag, config: flag)
    vllm_config.prefill_lane_config.main_coresident_sms = coresident
    monkeypatch.setattr(parallel_state, "init_tp_lane_group", init_lane)
    with pytest.raises(Stop):
        PrefillLane.create(main, vllm_config)
    assert caps == [cap]


def test_lane_off_with_hcx(monkeypatch):
    released: list[int] = []
    _stub_partitions(monkeypatch, released)
    main, vllm_config, warnings = _declared_main(monkeypatch, lambda flag, config: flag)
    vllm_config.kernel_config.sm70_hcx_active = True
    assert PrefillLane.create(main, vllm_config) is None
    assert "HCX" in warnings[-1] and released == []


def _stub_peer_copy_queries(
    monkeypatch, reachable=True, pairwise=None, concurrent=None
):
    from vllm.v1.lane import prefill

    monkeypatch.setattr(prefill, "_peer_access", lambda d, t: (reachable, None))
    monkeypatch.setattr(prefill, "_raise_on_any_rank", lambda failure, config: None)
    monkeypatch.setattr(prefill, "_default_pairwise_min_kib", lambda nvlink: pairwise)
    monkeypatch.setattr(
        prefill, "_default_concurrent_min_kib", lambda nvlink: concurrent
    )


@pytest.mark.parametrize(
    "ca_comm,nvlink,expected,concurrent",
    [
        # Custom all-reduce on: its interconnect mode decides.
        (
            SimpleNamespace(disabled=False, interconnect_mode="pex_p2p"),
            None,
            1024,
            None,
        ),
        (
            SimpleNamespace(disabled=False, interconnect_mode="tp2_pex_p2p"),
            None,
            1024,
            None,
        ),
        (SimpleNamespace(disabled=False, interconnect_mode="nvlink"), None, None, 2048),
        # Off (by policy, or a group without P2P: disabled, mode no_p2p), or
        # absent: the platform's NVLink check from the IPC probe decides. On
        # PCIe the lane's SP reduce-scatters still exchange in pairs.
        (SimpleNamespace(disabled=True, interconnect_mode="no_p2p"), False, 1024, None),
        (SimpleNamespace(disabled=True, interconnect_mode="no_p2p"), True, None, 2048),
        (None, False, 1024, None),
        (None, True, None, 2048),
        # TP8 hierarchical custom all-reduce over PCIe: _peer_access probes,
        # and concurrent reads follow its answer, not the mode.
        (
            SimpleNamespace(disabled=False, interconnect_mode="tp8_hierarchical"),
            False,
            None,
            None,
        ),
    ],
)
def test_pairwise_default_follows_the_interconnect(
    monkeypatch, ca_comm, nvlink, expected, concurrent
):
    from vllm.distributed import parallel_state
    from vllm.v1.lane import prefill

    tp = SimpleNamespace(device_communicator=SimpleNamespace(ca_comm=ca_comm))
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: tp)
    assert prefill._default_pairwise_min_kib(nvlink) == expected
    # Concurrent peer reads are for NVLink between every pair.
    assert prefill._default_concurrent_min_kib(nvlink) == concurrent


def _peer_access_world(monkeypatch, ca_comm, probe, rank, peer_answers, nvlink=False):
    """One TP rank of two (devices 3 and 5, physical 13 and 15) running
    _peer_access with a 30 s CPU group timeout; the other rank's
    contributions to the two gathers are given."""
    from vllm.distributed import parallel_state
    from vllm.distributed.device_communicators import all_reduce_utils
    from vllm.platforms import current_platform
    from vllm.v1.lane import prefill

    tp = SimpleNamespace(
        device_communicator=SimpleNamespace(ca_comm=ca_comm),
        world_size=2,
        rank_in_group=rank,
        cpu_group=None,
    )
    probes: list[tuple[list[int], float | None]] = []
    gathers = iter([3 if rank else 5, peer_answers])

    def fresh(indices, timeout_s):
        probes.append((list(indices), timeout_s))
        if isinstance(probe, Exception):
            raise probe
        return probe

    def gather(out, obj, group=None):
        other = next(gathers)
        out[:] = [obj, other] if rank == 0 else [other, obj]

    def fully_connected(ids):
        probes.append((list(ids), None))
        if isinstance(nvlink, Exception):
            raise nvlink
        return nvlink

    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: tp)
    monkeypatch.setattr(all_reduce_utils, "gpu_p2p_access_check_fresh", fresh)
    monkeypatch.setattr(current_platform, "is_fully_connected", fully_connected)
    monkeypatch.setattr(
        current_platform, "device_id_to_physical_device_id", lambda i: i + 10
    )
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    monkeypatch.setattr(prefill.logger, "warning", lambda *a: None)
    device = torch.device("cuda", 5 if rank else 3)
    return prefill._peer_access(device, 30.0), probes


@pytest.mark.parametrize(
    "ca_comm,probe,expected,probed",
    [
        # Custom all-reduce on: it already maps the peers through CUDA IPC.
        (SimpleNamespace(disabled=False, tp8_hierarchical=False), None, True, False),
        # Except the TP8 hierarchical mode, which maps only some of them.
        (SimpleNamespace(disabled=False, tp8_hierarchical=True), True, True, True),
        # Off (no P2P, or by policy): rank 0 probes IPC and shares the answer.
        (SimpleNamespace(disabled=True, tp8_hierarchical=False), True, True, True),
        (None, False, False, True),
        (None, RuntimeError("probe"), False, True),
    ],
)
def test_peer_access_check_on_rank0(monkeypatch, ca_comm, probe, expected, probed):
    # The probe stays within half of the CPU group's 30 s timeout; the NVLink
    # check takes the physical GPUs.
    (reachable, nvlink), probes = _peer_access_world(
        monkeypatch, ca_comm, probe, 0, None
    )
    assert reachable is expected
    assert probes == ([([3, 5], 15.0), ([13, 15], None)] if probed else [])
    assert nvlink is (False if probed else None)


@pytest.mark.parametrize("nvlink, expected", [(True, True), (RuntimeError(), False)])
def test_peer_access_nvlink_check_on_rank0(monkeypatch, nvlink, expected):
    # A failed NVLink query counts as no NVLink, as for custom all-reduce.
    (_, found), _ = _peer_access_world(monkeypatch, None, True, 0, None, nvlink)
    assert found is expected


@pytest.mark.parametrize("answer", [(True, False), (False, True)])
def test_peer_access_check_on_rank1_takes_rank0s_answer(monkeypatch, answer):
    # Rank 1 does not probe; it returns what rank 0 found.
    found, probes = _peer_access_world(monkeypatch, None, True, 1, answer)
    assert found == answer and probes == []


def test_peer_copy_lane_groups_take_no_nccl_cap(monkeypatch):
    # The peer-copy timeout stays below the hang check, which would otherwise
    # end the worker before every rank has left the failed job.
    from vllm.distributed import parallel_state

    class Stop(Exception):
        pass

    calls: list[tuple] = []

    def init_lane(nccl_max_ctas=None, peer_copy=None):
        calls.append((nccl_max_ctas, peer_copy))
        raise Stop

    _stub_partitions(monkeypatch, [])
    main, vllm_config, _ = _declared_main(monkeypatch, lambda flag, config: flag)
    _stub_peer_copy_queries(monkeypatch)
    vllm_config.prefill_lane_config.comm_backend = "peer_copy"
    vllm_config.prefill_lane_config.hang_timeout_s = 40.0
    monkeypatch.setattr(parallel_state, "init_tp_lane_group", init_lane)
    with pytest.raises(Stop):
        PrefillLane.create(main, vllm_config)
    assert calls == [
        (None, {"capacity_bytes": 64 << 20, "timeout_s": 20.0, "staging": "device"})
    ]


@pytest.mark.parametrize(
    "staging,reachable,expected",
    [("host", False, "host"), ("host", True, "host"), ("device", True, "device")],
)
def test_peer_copy_lane_staging(monkeypatch, staging, reachable, expected):
    # Host staging runs without peer access and never reads the peers at once.
    from vllm.distributed import parallel_state

    class Stop(Exception):
        pass

    calls: list[dict] = []

    def init_lane(nccl_max_ctas=None, peer_copy=None):
        calls.append(peer_copy)
        raise Stop

    _stub_partitions(monkeypatch, [])
    main, vllm_config, _ = _declared_main(monkeypatch, lambda flag, config: flag)
    _stub_peer_copy_queries(monkeypatch, reachable=reachable, concurrent=2048)
    vllm_config.prefill_lane_config.comm_backend = "peer_copy"
    vllm_config.prefill_lane_config.peer_copy_staging = staging
    monkeypatch.setattr(parallel_state, "init_tp_lane_group", init_lane)
    with pytest.raises(Stop):
        PrefillLane.create(main, vllm_config)
    assert calls[0]["staging"] == expected
    assert ("concurrent_min_bytes" in calls[0]) == (expected == "device")


@pytest.mark.parametrize("staging", ["host", "device"])
def test_peer_copy_lane_setup_failure_reaches_every_rank(monkeypatch, staging):
    # With host staging, a rank whose lane communicators fail reports before
    # raising, so the other ranks (in other DCP groups too) raise with its
    # reason. Device staging raises at once, as before: its ranks can fail
    # apart, and one sitting in the report would leave the others waiting
    # in the group's IPC exchange.
    from vllm.distributed import parallel_state
    from vllm.v1.lane import prefill

    def init_lane(nccl_max_ctas=None, peer_copy=None):
        raise RuntimeError("peer-copy host staging failed (rank 1: no memory)")

    reported: list[str] = []
    _stub_partitions(monkeypatch, [])
    main, vllm_config, _ = _declared_main(monkeypatch, lambda flag, config: flag)
    _stub_peer_copy_queries(monkeypatch)
    monkeypatch.setattr(
        prefill, "_raise_on_any_rank", lambda failure, config: reported.append(failure)
    )
    vllm_config.prefill_lane_config.comm_backend = "peer_copy"
    vllm_config.prefill_lane_config.peer_copy_staging = staging
    monkeypatch.setattr(parallel_state, "init_tp_lane_group", init_lane)
    with pytest.raises(RuntimeError, match="rank 1: no memory"):
        PrefillLane.create(main, vllm_config)
    assert reported == (
        ["peer-copy host staging failed (rank 1: no memory)"]
        if staging == "host"
        else []
    )


def test_lane_sets_switch_interval_and_one_step(monkeypatch):
    import sys

    from vllm.distributed import parallel_state

    class Stop(Exception):
        pass

    calls: list[dict] = []

    def init_lane(nccl_max_ctas=None, peer_copy=None):
        calls.append(peer_copy)
        raise Stop

    intervals: list[float] = []
    monkeypatch.setattr(sys, "setswitchinterval", intervals.append)
    _stub_partitions(monkeypatch, [])
    main, vllm_config, _ = _declared_main(monkeypatch, lambda flag, config: flag)
    _stub_peer_copy_queries(monkeypatch, pairwise=1024, concurrent=2048)
    config = vllm_config.prefill_lane_config
    config.comm_backend = "peer_copy"
    config.peer_copy_one_step_kib = 16 << 10
    config.peer_copy_pairwise_min_kib = 4 << 10
    config.peer_copy_concurrent_min_kib = 2 << 10
    config.gil_switch_interval_s = 1e-4
    monkeypatch.setattr(parallel_state, "init_tp_lane_group", init_lane)
    with pytest.raises(Stop):
        PrefillLane.create(main, vllm_config)
    assert intervals == [1e-4]
    assert calls[0]["one_step_bytes"] == 16 << 20
    assert calls[0]["pairwise_min_bytes"] == 4 << 20
    assert calls[0]["concurrent_min_bytes"] == 2 << 20
    # An explicit 0 turns it off; None takes the interconnect's default.
    config.peer_copy_pairwise_min_kib = 0
    with pytest.raises(Stop):
        PrefillLane.create(main, vllm_config)
    assert "pairwise_min_bytes" not in calls[1]
    config.peer_copy_pairwise_min_kib = None
    with pytest.raises(Stop):
        PrefillLane.create(main, vllm_config)
    assert calls[2]["pairwise_min_bytes"] == 1024 << 10
    config.peer_copy_concurrent_min_kib = 0
    with pytest.raises(Stop):
        PrefillLane.create(main, vllm_config)
    assert "concurrent_min_bytes" not in calls[3]
    config.peer_copy_concurrent_min_kib = None
    with pytest.raises(Stop):
        PrefillLane.create(main, vllm_config)
    assert calls[4]["concurrent_min_bytes"] == 2048 << 10


@pytest.mark.parametrize("nvlink, expected", [(False, 1024 << 10), (True, None)])
def test_pcie_lane_pairs_without_custom_all_reduce(monkeypatch, nvlink, expected):
    # The main path's custom all-reduce off on PCIe (no interconnect mode to
    # read): the IPC probe's NVLink check still turns pairwise exchange on,
    # so the lane's SP reduce-scatters pair as with it on.
    from vllm.distributed import parallel_state
    from vllm.v1.lane import prefill

    class Stop(Exception):
        pass

    calls: list[dict] = []

    def init_lane(nccl_max_ctas=None, peer_copy=None):
        calls.append(peer_copy)
        raise Stop

    _stub_partitions(monkeypatch, [])
    main, vllm_config, _ = _declared_main(monkeypatch, lambda flag, config: flag)
    monkeypatch.setattr(prefill, "_peer_access", lambda d, t: (True, nvlink))
    monkeypatch.setattr(prefill, "_raise_on_any_rank", lambda failure, config: None)
    tp = SimpleNamespace(device_communicator=SimpleNamespace(ca_comm=None))
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: tp)
    vllm_config.prefill_lane_config.comm_backend = "peer_copy"
    monkeypatch.setattr(parallel_state, "init_tp_lane_group", init_lane)
    with pytest.raises(Stop):
        PrefillLane.create(main, vllm_config)
    assert calls[0].get("pairwise_min_bytes") == expected


def test_comm_timer_splits_inside_and_between(monkeypatch):
    from vllm.v1.lane import prefill

    clock = iter([0.0, 1.0, 1.5, 3.0, 10.0, 11.0])
    monkeypatch.setattr(prefill.time, "perf_counter", lambda: next(clock))
    comm = SimpleNamespace(all_reduce=lambda x: x)
    timer = prefill._CommTimer([SimpleNamespace(device_communicator=comm)])
    timer.start_chunk()
    comm.all_reduce(1)  # 0.0 -> 1.0
    comm.all_reduce(2)  # 1.5 -> 3.0 (0.5 between)
    timer.start_chunk()
    comm.all_reduce(3)  # 10.0 -> 11.0 (a new chunk: nothing between)
    assert timer.take() == "; collectives 3 calls, 3.50 s inside, 0.50 s between"
    assert (timer.calls, timer.inside, timer.between) == (0, 0.0, 0.0)


def test_comm_timer_times_the_in_place_gather(monkeypatch):
    from vllm.v1.lane import prefill

    clock = iter([0.0, 2.0])
    monkeypatch.setattr(prefill.time, "perf_counter", lambda: next(clock))
    comm = SimpleNamespace(all_gather_filled=lambda out: None)
    timer = prefill._CommTimer([SimpleNamespace(device_communicator=comm)])
    timer.start_chunk()
    comm.all_gather_filled(None)
    assert timer.take() == "; collectives 1 calls, 2.00 s inside, 0.00 s between"


def test_comm_timer_reads_backend_counters():
    from vllm.v1.lane import prefill

    counters = {"rounds": 10, "local_ns": 2_000_000_000, "peer_ns": 0}
    comm = SimpleNamespace(all_reduce=lambda x: x, stats=lambda: dict(counters))
    timer = prefill._CommTimer([SimpleNamespace(device_communicator=comm)])
    counters.update(rounds=40, local_ns=3_500_000_000, peer_ns=250_000_000)
    assert timer.take().endswith("(native: 30 rounds, 1.50 s own queue, 0.25 s peers)")


def test_peer_copy_lane_off_without_peer_access(monkeypatch):
    released: list[int] = []
    _stub_partitions(monkeypatch, released)
    main, vllm_config, warnings = _declared_main(monkeypatch, lambda flag, config: flag)
    _stub_peer_copy_queries(monkeypatch, reachable=False)
    vllm_config.prefill_lane_config.comm_backend = "peer_copy"
    assert PrefillLane.create(main, vllm_config) is None
    reason = (
        "the GPUs have no peer-to-peer access between them (the tensor-parallel "
        "GPUs cannot all map each other's memory through CUDA IPC, which the "
        "lane's collectives need; the experimental "
        '{"peer_copy_staging": "host"} works without it)'
    )
    assert warnings[-1] == f"Prefill lane disabled: {reason}"
    assert released == []
    # Turned on explicitly: start-up fails on every rank alike.
    vllm_config.prefill_lane_config.enabled_by_default = False
    with pytest.raises(RuntimeError) as e:
        PrefillLane.create(main, vllm_config)
    assert str(e.value) == (
        f"Prefill lane cannot run: {reason}. It was turned on with "
        'prefill_lane_config {"enabled": true}. To serve without the lane, '
        """start with --prefill-lane-config '{"enabled": false}'."""
    )


def test_lane_shutdown_restores_the_switch_interval(monkeypatch):
    import sys
    import threading

    from vllm.distributed import parallel_state

    monkeypatch.setattr(parallel_state, "abort_tp_lane_collectives", lambda: None)
    intervals: list[float] = []
    monkeypatch.setattr(sys, "setswitchinterval", intervals.append)
    lane = object.__new__(PrefillLane)
    lane.tiers = []
    lane.runtime = SimpleNamespace(shutdown=lambda stop_jobs: None)
    lane._watchdog_stop = threading.Event()
    lane._switch_interval_before = 0.005
    lane.runner = SimpleNamespace(
        host_history=None, _hc_sp_enabled=False, graph_compilation=None
    )
    lane.scope = SimpleNamespace(state=SimpleNamespace(clear=lambda: None))
    lane.shutdown()
    assert intervals == [0.005]


def test_lane_shutdown_releases_its_sp_view(monkeypatch):
    # A lane that stops (also when it turns itself off after its warm-up)
    # drops its compiled SP view once its thread has exited.
    import threading

    from vllm.distributed import parallel_state

    monkeypatch.setattr(parallel_state, "abort_tp_lane_collectives", lambda: None)
    order: list[str] = []
    lane = object.__new__(PrefillLane)
    lane.tiers = []
    lane.runtime = SimpleNamespace(shutdown=lambda stop_jobs: order.append("join"))
    lane._watchdog_stop = threading.Event()
    lane._switch_interval_before = None
    model = SimpleNamespace(release_hc_sp_lane_model=lambda: order.append("release"))
    lane.runner = SimpleNamespace(
        host_history=None, _hc_sp_enabled=True, model=model, graph_compilation=None
    )
    lane.scope = SimpleNamespace(state=SimpleNamespace(clear=lambda: None))
    lane.shutdown()
    assert order == ["join", "release"]


def test_lane_shutdown_drops_its_streams_page4_buffers(monkeypatch):
    # A lane that turns itself off (or stops) leaves the main path's entries.
    import threading

    from vllm.distributed import parallel_state
    from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops

    monkeypatch.setattr(parallel_state, "abort_tp_lane_collectives", lambda: None)
    scratch = {("cpu", 1, torch.float16, 4): 0, ("cpu", 9, torch.float16, 4): 0}
    plans = {(0, 1, 4): 0, (0, 2, 4): 0, (0, 9, 4): 0}
    monkeypatch.setattr(qsa_ops, "_SM70_QSA_GROUPED_PAGE4_SCRATCH", scratch)
    monkeypatch.setattr(qsa_ops, "_SM70_QSA_GROUPED_PAGE4_WORKSPACES", plans)
    lane = object.__new__(PrefillLane)
    lane.tiers = [
        SimpleNamespace(stream=SimpleNamespace(cuda_stream=s)) for s in (1, 2)
    ]
    lane.runtime = SimpleNamespace(shutdown=lambda stop_jobs: None)
    lane._watchdog_stop = threading.Event()
    lane._switch_interval_before = None
    lane.runner = SimpleNamespace(
        host_history=None, _hc_sp_enabled=False, graph_compilation=None
    )
    lane.scope = SimpleNamespace(state=SimpleNamespace(clear=lambda: None))
    lane.shutdown()
    assert list(scratch) == [("cpu", 9, torch.float16, 4)]
    assert list(plans) == [(0, 9, 4)]


def test_lane_off_on_every_rank_when_one_rank_fails(monkeypatch):
    # The partitions came up here, but another rank could not create its own:
    # this rank must not go on to create the lane groups alone.
    released: list[int] = []
    _stub_partitions(monkeypatch, released)
    main, vllm_config, warnings = _declared_main(monkeypatch, lambda flag, config: True)
    assert PrefillLane.create(main, vllm_config) is None
    assert "another rank" in warnings[-1]
    assert released == [78, 56]


def test_lane_off_when_host_kv_has_no_lane_view(monkeypatch):
    # The geometry fell back to the static hot pool: no rank warms up.
    lane = object.__new__(PrefillLane)
    lane.tiers = []
    lane.tiers_ran_before_kv = False
    lane._comm_timer = None
    lane.main = SimpleNamespace(
        device=torch.device("cpu"),
        host_history=SimpleNamespace(lane_view=None),
        vllm_config=_lane_on(),
    )
    lane._post_kv_placeholder = torch.empty(1)
    calls = []
    lane.runtime = SimpleNamespace(call=lambda fn: calls.append(fn))
    lane.shutdown = lambda: calls.append("shutdown")
    assert lane.finish_setup() is False
    assert calls == ["shutdown"]


@pytest.mark.parametrize(
    "case, reason",
    [
        ("plain", None),
        ("mtp", None),
        ("host_kv", None),
        ("host_kv_other_connector", "KV connectors"),
        ("static_hot_pool", "static hot pool"),
        ("gpu_main_kv", "GPU main K/V"),
        ("gpu_kv_offload", None),
        ("kv_connector", "KV connectors"),
        ("dflash", None),
        ("dflash_no_kv_only", None),
        ("eagle3", "'eagle3'"),
        ("no_kv_only", "KV-only"),
        ("deferred_commit", None),
        ("native_verify", None),
        ("visible_dense_mm", "visible dense"),
        ("online_qpn8", "online QPN8"),
        ("awq_g32", None),
        ("awq_g128", "AWQ g128 exact-dense"),
    ],
)
def test_lane_unsupported_reason(monkeypatch, case, reason):
    from vllm.v1.lane import lane_unsupported_reason, prefill_lane_chunk_tokens

    _, vllm_config = _fake_main(None)
    monkeypatch.setenv(
        "VLLM_SM70_MTP_KV_ONLY_PREFILL", "0" if case.endswith("no_kv_only") else "1"
    )
    monkeypatch.setenv(
        "VLLM_SM70_QWEN4_EXP_ONLINE_QPN8", "1" if case == "online_qpn8" else "0"
    )
    if case == "visible_dense_mm":
        vllm_config.kernel_config.sm70_fp8.prefill_visible_dense_mm = True
    if case.startswith("awq"):
        # Resolved AWQ policy (both on by default); exact-dense is g128 only.
        vllm_config.kernel_config.sm70_awq.enabled = True
        vllm_config.kernel_config.sm70_awq.prefill_exact_dense = True
        vllm_config.quant_config = SimpleNamespace(group_size=int(case[5:]))
    monkeypatch.setenv(
        "VLLM_SM70_MTP_GDN_NATIVE_VERIFY", "1" if case == "native_verify" else "0"
    )
    host_kv = case.startswith("host_kv") or case in ("static_hot_pool", "gpu_main_kv")
    connector = {
        "host_kv_other_connector": "LMCacheConnectorV1",
        "kv_connector": "LMCacheConnectorV1",
    }.get(case, "OffloadingConnector")
    if host_kv or case in ("kv_connector", "gpu_kv_offload"):
        # Host KV comes with the OffloadingConnector it requires; CPU KV
        # offload (--kv-offloading-size) brings it with GPU KV.
        vllm_config.kv_transfer_config = SimpleNamespace(
            kv_connector=connector,
            kv_connector_extra_config={
                "connectors": [{"kv_connector": "OffloadingConnector"}] * 2
            },
        )
    long_context = vllm_config.kernel_config.long_context_kv
    long_context.enabled = host_kv
    if case == "gpu_main_kv":
        long_context.main_kv_placement = "gpu"
    monkeypatch.setenv(
        "VLLM_SM70_HOST_KV_STATIC_HOT_POOL", "1" if case == "static_hot_pool" else "0"
    )
    if case != "plain":
        vllm_config.speculative_config = SimpleNamespace(
            method=case.split("_")[0]
            if case.startswith(("dflash", "eagle3"))
            else "mtp",
            gdn_deferred_commit_metadata=case == "deferred_commit",
        )
    got = lane_unsupported_reason(vllm_config)
    assert got is None if reason is None else reason in got
    # A lane that cannot run reserves no PLE lane channel.
    # Sized for the full-GPU tier's chunks.
    assert prefill_lane_chunk_tokens(vllm_config) == (6144 if reason is None else 0)


def test_qfn_declares_lane_support():
    model_mod = pytest.importorskip("vllm.models.qwen4_exp.nvidia.model")
    ok, why = ls.lane_support(object.__new__(model_mod.Qwen4ExpForCausalLM))
    assert ok, why
    # QFN checkpoints load the multimodal wrapper; it runs in a lane unless it
    # has deepstack layers (per-step buffers).
    wrapper = object.__new__(model_mod.Qwen4ExpForConditionalGeneration)
    object.__setattr__(wrapper, "use_deepstack", False)
    ok, why = ls.lane_support(wrapper)
    assert ok, why
    object.__setattr__(wrapper, "use_deepstack", True)
    ok, why = ls.lane_support(wrapper)
    assert not ok and "deepstack" in why


def test_worker_reports_jobs_it_cannot_run():
    from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT
    from vllm.v1.worker.gpu_worker import Worker

    worker = SimpleNamespace(_prefill_lane=None, _lane_rejected=set())
    jobs = [SimpleNamespace(job_id=4), SimpleNamespace(job_id=5)]
    Worker._submit_lane_jobs(worker, jobs)
    out = Worker._attach_lane_report(worker, EMPTY_MODEL_RUNNER_OUTPUT, idle=True)
    assert out is not EMPTY_MODEL_RUNNER_OUTPUT
    assert out.lane_report.failed == {4, 5} and not out.lane_report.finished
    assert EMPTY_MODEL_RUNNER_OUTPUT.lane_report is None  # shared object untouched
    # Reported once.
    again = Worker._attach_lane_report(worker, EMPTY_MODEL_RUNNER_OUTPUT, idle=True)
    assert again is EMPTY_MODEL_RUNNER_OUTPUT


def test_small_chunk_limit_turns_the_lane_off():
    from types import SimpleNamespace

    from vllm.v1.lane import (
        lane_unsupported_reason,
        prefill_lane_chunk_limits,
        prefill_lane_chunk_tokens,
    )

    cfg = SimpleNamespace(
        kernel_config=SimpleNamespace(
            long_context_kv=SimpleNamespace(enabled=False),
            sm70_fp8=SimpleNamespace(prefill_visible_dense_mm=None),
            sm70_awq=SimpleNamespace(enabled=None, prefill_exact_dense=None),
        ),
        quant_config=None,
        model_config=SimpleNamespace(enable_return_routed_experts=False),
        kv_transfer_config=None,
        speculative_config=None,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=256, max_num_seqs=16),
        prefill_lane_config=SimpleNamespace(
            enabled=True, chunk_tokens=2048, chunk_tokens_full=None, comm_backend="nccl"
        ),
    )
    assert "under 257" in lane_unsupported_reason(cfg)
    assert prefill_lane_chunk_tokens(cfg) == 0
    cfg.scheduler_config.max_num_batched_tokens = 8192
    assert lane_unsupported_reason(cfg) is None
    # Full-GPU chunks default to max_num_batched_tokens.
    assert prefill_lane_chunk_limits(cfg) == (2048, 8192)
    assert prefill_lane_chunk_tokens(cfg) == 8192


@pytest.mark.parametrize(
    "main_sp, has_hook, expected",
    [(True, True, True), (False, True, False), (True, False, False)],
)
def test_lane_runner_takes_its_own_sp_view(monkeypatch, main_sp, has_hook, expected):
    # The lane builds its own HC sequence-parallel view (compiled later by its
    # warm-up on the lane thread) only where the main runner runs SP and the
    # model offers a lane view.
    from vllm.v1.lane import prefill

    calls: list[str] = []
    model = SimpleNamespace()
    if has_hook:
        model.prepare_hc_sp_lane_model = lambda sizes: calls.append("lane view")
    runner = object.__new__(PrefillLaneRunner)
    runner.main = SimpleNamespace(
        model=model, _hc_sp_enabled=main_sp, _ple_offload_connector=None
    )
    runner.speculator = None
    runner.vllm_config = runner.encoder_cache = None
    runner.device = torch.device("cpu")
    monkeypatch.setattr(prefill, "init_model_state", lambda *a: SimpleNamespace())
    runner.load_model()
    assert runner._hc_sp_enabled is expected
    assert calls == (["lane view"] if expected else [])


@pytest.mark.parametrize("profile", [True, False])
@pytest.mark.parametrize(
    "sp, graphs, sp_min, tokens, chunks",
    [
        (True, False, 4096, 8192, [(8192, True), (4095, False)]),
        (True, False, 4096, 4096, [(4096, True), (4095, False)]),
        (True, False, 4096, 3264, [(3264, False)]),
        (True, False, 1632, 8192, [(8192, True), (1631, False)]),
        (True, False, 1632, 3264, [(3264, True), (1631, False)]),
        (True, False, 1632, 1632, [(1632, True), (1631, False)]),
        (True, True, 1632, 8192, [(8192, True)]),
        (False, False, 4096, 8192, [(8192, False)]),
    ],
)
def test_lane_warmup_covers_both_forward_paths(
    profile, sp, graphs, sp_min, tokens, chunks
):
    from vllm.config.compilation import CUDAGraphMode

    runner = object.__new__(PrefillLaneRunner)
    runner._hc_sp_enabled = sp
    runner.vllm_config = SimpleNamespace(
        prefill_lane_config=SimpleNamespace(hc_sp_min_tokens=sp_min)
    )
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    runner.full_tier_mode = CUDAGraphMode.NONE if graphs else None
    seen = []

    def chunk(n, is_profile):
        assert is_profile is profile
        threshold = runner.hc_sp_min_tokens
        sharded = threshold is not None and n >= threshold
        seen.append((n, sharded))
        return n if sharded else 2 * n

    runner._warmup_chunk = chunk
    assert runner.warmup(tokens, profile) == max(n if sh else 2 * n for n, sh in chunks)
    assert seen == chunks


@pytest.mark.parametrize("profile", [True, False])
def test_lane_warmup_chunks_select_sp_before_and_after_the_kv_cache(
    monkeypatch, profile
):
    # A dummy batch is no prefill: both warm-up phases ask for the SP view
    # explicitly, so the one after the KV cache (attention included, in every
    # tier's context) runs it too, not the plain model twice.
    import numpy as np

    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu import model_runner

    monkeypatch.setattr(torch.accelerator, "reset_peak_memory_stats", lambda d: None)

    class Stop(Exception):
        pass

    runner = object.__new__(PrefillLaneRunner)
    runner.device = torch.device("cpu")
    seen: list[dict] = []

    def execute_model(out, **kwargs):
        seen.append(kwargs)
        raise Stop

    runner.execute_model = execute_model
    with pytest.raises(Stop):
        runner._warmup_chunk(7504, profile)
    (kwargs,) = seen
    assert kwargs["dummy_run"] and kwargs["is_profile"] is profile
    batch = SimpleNamespace(
        num_tokens=7504, num_draft_tokens=0, is_prefilling_np=np.zeros(1, bool)
    )
    assert model_runner._should_use_hc_sp(
        batch,
        CUDAGraphMode.NONE,
        model_runner.HC_SP_MIN_TOKENS,
        skip_compiled=False,
        profile_hc_sp=kwargs["profile_hc_sp"] and kwargs["dummy_run"],
    )


@pytest.mark.parametrize(
    "sp_min, tokens, sharded",
    [
        (1632, 1631, False),
        (1632, 1632, True),
        (1632, 3264, True),
        (4096, 3264, False),
        (4096, 4095, False),
        (4096, 4096, True),
    ],
)
def test_lane_chunk_takes_the_sp_view_from_the_lane_threshold(sp_min, tokens, sharded):
    # A real lane chunk: pure prefill, no draft tokens, no graph dispatch.
    import numpy as np

    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu import model_runner

    runner = object.__new__(PrefillLaneRunner)
    runner._hc_sp_enabled = True
    runner.full_tier_mode = None
    runner.vllm_config = SimpleNamespace(
        prefill_lane_config=SimpleNamespace(hc_sp_min_tokens=sp_min)
    )
    batch = SimpleNamespace(
        num_tokens=tokens, num_draft_tokens=0, is_prefilling_np=np.ones(1, bool)
    )
    assert (
        bool(
            model_runner._should_use_hc_sp(
                batch,
                CUDAGraphMode.NONE,
                runner.hc_sp_min_tokens,
                skip_compiled=False,
                profile_hc_sp=False,
            )
        )
        is sharded
    )


def test_mtp_projection_counts_toward_activations_but_not_graph_pool(monkeypatch):
    from vllm.v1.lane import prefill

    runner = object.__new__(PrefillLaneRunner)
    runner.device = torch.device("cpu")
    runner.speculator = object.__new__(prefill.EagleSpeculator)
    calls = []

    def execute(out, **kwargs):
        runner.execute_model_state = SimpleNamespace(
            attn_metadata=None if kwargs["skip_attn_for_dummy_run"] else {},
            slot_mappings_by_layer=None,
        )

    def draft(n, metadata, slots, dp):
        calls.append((n, metadata))

    runner.execute_model = execute
    runner.speculator.run_kv_only_prefill = draft
    monkeypatch.setattr(torch.cuda, "current_stream", _FakeStream)
    monkeypatch.setattr(torch.accelerator, "reset_peak_memory_stats", lambda d: None)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda d: 50)
    monkeypatch.setattr(torch.accelerator, "max_memory_allocated", lambda d: 100)
    assert runner._warmup_chunk(8192, True) == 50
    assert calls == [(8192, None)]
    runner.graph_view_peak(8160)
    assert calls == [(8192, None)]
    runner.run_graphs(8160)
    assert calls == [(8192, None), (8160, {})]


@pytest.mark.parametrize("capture", [512, 8192])
@pytest.mark.parametrize("sp_min", [1632, 4096])
def test_lane_sp_threshold_ignores_the_main_paths_graphs(capture, sp_min):
    # The lane captures no CUDA graphs: its own threshold before and after
    # its KV cache, whatever the main path's capture sizes.
    runner = object.__new__(PrefillLaneRunner)
    runner.compilation_config = SimpleNamespace(max_cudagraph_capture_size=capture)
    runner.cudagraph_manager = None
    runner.vllm_config = SimpleNamespace(
        prefill_lane_config=SimpleNamespace(hc_sp_min_tokens=sp_min)
    )
    runner._hc_sp_enabled = True
    assert runner.hc_sp_min_tokens == sp_min
    runner._hc_sp_enabled = False
    assert runner.hc_sp_min_tokens is None


# -- Taking turns between jobs -------------------------------------------------


def _stepper(log, name, steps, gate=None):
    """A job that records one entry per forward (``steps`` of them); its
    first forward waits for ``gate``."""

    def run():
        for k in range(steps):
            if gate is not None and k == 0:
                assert gate.wait(10)
            log.append((name, k))
            if k < steps - 1:
                yield

    return run


def test_jobs_take_turns_one_forward_at_a_time():
    # A short job that arrives while a long one runs is done after a few of
    # the long one's forwards, not after all of them.
    rt = _runtime()
    log: list[tuple[str, int]] = []
    gate = threading.Event()
    rt.submit(1, _stepper(log, "long", 6, gate))
    rt.submit(2, _stepper(log, "short", 2))
    # The short job is queued before the long one's first forward ends.
    gate.set()
    report = _wait_all(rt, 2)
    rt.shutdown()
    assert report.finished == {1, 2} and not report.failed
    assert [name for name, _ in log].index("short") < 3
    assert log.index(("short", 1)) < log.index(("long", 5))
    assert [k for name, k in log if name == "long"] == list(range(6))


def _two_ranks(aborted=None, on_agree=None):
    """Two lanes whose ``agree_max`` is a MAX over both, like the lane's
    group; it raises once ``aborted`` is set, as after a peer-copy abort.
    ``on_agree(rank, value)`` is called with each rank's result."""
    agreed: dict[int, list[int]] = {}
    lock = threading.Condition()
    calls = [0, 0]

    def agree(rank):
        def agree_max(value):
            if aborted is not None and aborted.is_set():
                raise PeerCopyError("'tp_lane:0': peer-copy group was aborted")
            with lock:
                k = calls[rank]
                calls[rank] += 1
                agreed.setdefault(k, []).append(value)
                while len(agreed[k]) < 2:
                    # An abort also ends a wait for a rank that has left.
                    if aborted is not None and aborted.is_set():
                        raise PeerCopyError("'tp_lane:0': peer-copy group was aborted")
                    lock.wait(0.05)
                lock.notify_all()
                value = max(agreed[k])
            if on_agree is not None:
                on_agree(rank, value)
            return value

        return agree_max

    runtimes = [_runtime(), _runtime()]
    for rank, rt in enumerate(runtimes):
        rt.agree_max = agree(rank)
    return runtimes


def test_ranks_step_the_same_job_when_jobs_arrive_at_different_times():
    # Two ranks' lanes agree on the newest job before each forward: a rank
    # that has not received it yet waits for it, so both step the same job.
    logs: list[list[tuple[str, int]]] = [[], []]
    runtimes = _two_ranks()
    for rt, log in zip(runtimes, logs):
        rt.submit(1, _stepper(log, "a", 4))
    # Rank 1 gets job 2 only after rank 0 has gone on with job 1.
    runtimes[0].submit(2, _stepper(logs[0], "b", 3))
    time.sleep(0.05)
    runtimes[1].submit(2, _stepper(logs[1], "b", 3))
    reports = [_wait_all(rt, 2) for rt in runtimes]
    for rt in runtimes:
        rt.shutdown()
    assert logs[0] == logs[1]
    assert all(r.finished == {1, 2} for r in reports)


def test_a_failed_forward_fails_every_waiting_job():
    # A failure aborts the lane's collectives: the next agreement raises on
    # every rank, and the jobs still waiting are reported failed and closed.
    rt = _runtime()
    log: list[tuple[str, int]] = []
    aborted = threading.Event()
    queued = threading.Event()
    closed = []

    def agree_max(value):
        if aborted.is_set():
            raise PeerCopyError("'tp_lane:0': peer-copy group was aborted")
        return value

    def failing():
        # Job 2 is queued by the end of this first forward, so it takes its
        # own first forward before this job fails.
        assert queued.wait(10)
        log.append(("bad", 0))
        yield
        log.append(("bad", 1))
        yield
        aborted.set()
        raise RuntimeError("lane forward failure (expected by the test)")

    def waiting():
        try:
            for k in range(5):
                log.append(("ok", k))
                yield
        finally:
            closed.append(True)

    rt.agree_max = agree_max
    rt.submit(1, failing)
    rt.submit(2, waiting)
    queued.set()
    report = _wait_all(rt, 2)
    rt.shutdown()
    assert report.failed == {1, 2} and not report.finished
    assert closed == [True]


def test_shutdown_fails_the_running_and_queued_jobs_on_every_rank():
    # Shutdown does not drain the lane: it aborts the lane's collectives, so
    # job 1 (in a forward) and job 2 (queued behind it) fail on both ranks
    # and both threads exit.
    aborted = threading.Event()
    runtimes = _two_ranks(aborted)
    started = [threading.Event(), threading.Event()]

    def running(rank):
        def run():
            # Stands in for a forward blocked in a lane collective.
            started[rank].set()
            aborted.wait(10)
            raise PeerCopyError("'tp_lane:0': peer-copy group was aborted")
            yield

        return run

    queued_ran: list[bool] = []
    for rank, rt in enumerate(runtimes):
        rt.submit(1, running(rank))
    assert all(event.wait(10) for event in started)
    for rt in runtimes:
        rt.submit(2, _whole(queued_ran.append, True))
    for rt in runtimes:
        rt.shutdown(stop_jobs=aborted.set)
    for rt in runtimes:
        assert not rt._thread.is_alive()
        report = rt.take_report()
        assert report.failed == {1, 2} and not report.finished
    assert not queued_ran


def test_a_rank_that_stops_before_receiving_the_voted_job_exits(caplog_vllm):
    caplog_vllm.set_level(logging.INFO, logger="vllm")
    # Rank 0 has received job 2 and the ranks agreed on it, but rank 1's worker
    # shuts down before job 2 is submitted there: rank 1 must not wait for it.
    aborted, voted = threading.Event(), threading.Event()

    def on_agree(rank, value):
        if rank == 1 and value == 2:
            voted.set()

    runtimes = _two_ranks(aborted, on_agree)
    go = threading.Event()

    def two_forwards():
        go.wait(10)
        yield

    for rt in runtimes:
        rt.submit(1, two_forwards)
    runtimes[0].submit(2, _whole(lambda: None))
    go.set()
    # Rank 1 has job 1 and the ranks' vote for job 2.
    assert voted.wait(10)
    runtimes[1].shutdown(stop_jobs=aborted.set)
    runtimes[0].shutdown(stop_jobs=aborted.set)
    for rt in runtimes:
        assert not rt._thread.is_alive()
    assert runtimes[1].take_report().failed == {1}
    # Rank 1's job 1 was stopped by its shutdown, not failed.
    stops = [
        r
        for r in caplog_vllm.records
        if "stopped before receiving job 2" in r.getMessage()
    ]
    assert stops and all(r.levelno == logging.INFO for r in stops)
    report = runtimes[0].take_report()
    assert report.failed | report.finished == {1, 2} and 1 in report.failed


def test_lane_runner_switches_host_history_between_jobs():
    # A→B→A: the job leaving saves its hot-pool state, the one coming back
    # restores it; a job's first forward starts it on its lent slots.
    calls: list[tuple] = []

    def save_job():
        calls.append(("save",))
        return ("state", len(calls))

    view = SimpleNamespace(
        begin_job=lambda hot_ids: calls.append(("begin", tuple(hot_ids))),
        save_job=save_job,
        restore_job=lambda saved: calls.append(("restore", saved)),
    )
    runner = object.__new__(PrefillLaneRunner)
    runner.host_history = view
    runner._host_job, runner._host_saved = None, {}
    runner.enter_job(1, [3])
    runner.enter_job(1, [3])  # same job: nothing to do
    runner.enter_job(2, [4])
    runner.enter_job(1, [3])
    runner.end_job(1)
    runner.enter_job(2, [4])  # job 1 is gone: nothing saved for it
    assert calls == [
        ("begin", (3,)),
        ("save",),
        ("begin", (4,)),
        ("save",),
        ("restore", ("state", 2)),
        ("restore", ("state", 4)),
    ]
    assert runner._host_job == 2 and not runner._host_saved


def test_host_history_job_state_round_trips_in_place():
    # The layers hold views of these tensors: restore writes into them.
    from vllm.models.qwen4_exp.nvidia.host_kv.history import HostHistoryRunnerView

    names = HostHistoryRunnerView._JOB_STATE
    view = SimpleNamespace(
        _JOB_STATE=names,
        shared=False,
        active=None,
        available_slots=12,
        **{n: torch.arange(6) for n in names},
    )
    held = {n: getattr(view, n) for n in names}
    saved = HostHistoryRunnerView.save_job(view)
    for n in names:
        getattr(view, n).fill_(-7)
    view.available_slots = 4
    HostHistoryRunnerView.restore_job(view, saved)
    assert view.available_slots == 12
    for n in names:
        assert getattr(view, n) is held[n]
        assert torch.equal(getattr(view, n), torch.arange(6))


def _mm_runner(encoded, budget=1000, mtp=False):
    """A lane runner stub for the encoder routing: a real encoder cache and a
    model state that records each batch encoded before the forward."""
    from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache

    def execute_mm_encoder(inputs):
        ((req_id, ids),) = inputs.items()
        encoded.append(ids)
        features = runner.encoder_cache.mm_features[req_id]
        for i in ids:
            runner.encoder_cache.encoder_outputs[features[i].identifier] = i

    runner = SimpleNamespace(
        speculator=SimpleNamespace(supports_mm_inputs=True) if mtp else None,
        encoder_cache=EncoderCache(),
        profiled_encoder_budget=budget,
        model_state=SimpleNamespace(execute_mm_encoder=execute_mm_encoder),
        _job_encoder_ends={},
        _job_ec_pending={},
        _job_ec_loads={},
        _job_ec_saves={},
        encodes_for_main=False,
        _cache_loads={},
        ec_steps=[],
    )
    for name in (
        "_encoder_inputs",
        "_mm_lookahead",
        "held_encoder_rows",
        "hold_encoder_outputs",
        "load_encoder_outputs",
        "free_encoder_outputs",
        "hand_over_encoder_outputs",
        "save_encoder_outputs",
    ):
        setattr(runner, name, getattr(PrefillLaneRunner, name).__get__(runner))
    runner._ec_load = runner.ec_steps.append
    runner.ec_saves = []
    runner._ec_save = lambda mm_hashes, meta, record_stream: runner.ec_saves.append(
        mm_hashes
    )
    return runner


def _mm_req(items, req_id="L"):
    """A lane request with one item per (identifier, offset, length)."""
    from vllm.multimodal.inputs import PlaceholderRange

    features = [
        SimpleNamespace(
            identifier=identifier,
            mm_position=PlaceholderRange(offset=offset, length=length),
        )
        for identifier, offset, length in items
    ]
    return SimpleNamespace(req_id=req_id, num_computed_tokens=0, mm_features=features)


@pytest.mark.parametrize("mtp", [False, True])
def test_lane_chunk_schedules_the_items_it_reaches(mtp):
    """As the main scheduler: items overlapping the chunk, plus the one the
    drafter's lookahead reaches; not those already cached or passed."""
    encoded: list[list[int]] = []
    runner = _mm_runner(encoded, mtp=mtp)
    req = _mm_req([("a", 10, 100), ("b", 500, 100), ("c", 1000, 100)])

    assert runner._encoder_inputs(req, 0, 500) == {"L": [0, 1] if mtp else [0]}
    runner.encoder_cache.encoder_outputs["b"] = "cached"
    assert runner._encoder_inputs(req, 500, 1000) == ({"L": [2]} if mtp else {})
    assert runner._encoder_inputs(req, 600, 1000) == ({"L": [2]} if mtp else {})
    assert not encoded


def test_lane_encodes_in_batches_of_the_main_step_budget():
    """Items past the budget are encoded before the forward, a budget at a
    time."""
    encoded: list[list[int]] = []
    runner = _mm_runner(encoded, budget=250)
    req = _mm_req([("a", 0, 100), ("b", 100, 100), ("c", 200, 100), ("d", 300, 100)])

    assert runner._encoder_inputs(req, 0, 400) == {"L": [2, 3]}
    assert encoded == [[0, 1]]
    assert set(runner.encoder_cache.encoder_outputs) == {"a", "b"}


def test_lane_chunk_encodes_in_batches_of_the_profiled_encoder_batch():
    """An encoder cache set to one image's rows, below the per-step compute
    budget: the encoder profile runs one image, so two of them in one chunk
    are encoded one at a time, not in one tower forward."""
    from vllm.config.scheduler import SchedulerConfig
    from vllm.multimodal.encoder_budget import MultiModalBudget
    from vllm.v1.core.encoder_cache_manager import compute_mm_encoder_budget

    config = SchedulerConfig(
        max_model_len=16384,
        is_encoder_decoder=False,
        max_num_batched_tokens=16384,
        encoder_cache_size=2048,
    )
    compute, cache = compute_mm_encoder_budget(config, {"image": 2048})
    assert compute > cache == 2048
    budget = SimpleNamespace(encoder_compute_budget=compute, encoder_cache_size=cache)
    encoded: list[list[int]] = []
    runner = _mm_runner(encoded, budget=MultiModalBudget.get_encoder_budget(budget))
    req = _mm_req([("a", 0, 2048), ("b", 2048, 2048)])

    assert runner._encoder_inputs(req, 0, 4096) == {"L": [1]}
    assert encoded == [[0]]


def test_lane_encodes_a_repeated_item_once():
    encoded: list[list[int]] = []
    runner = _mm_runner(encoded, budget=150)
    req = _mm_req([("a", 0, 100), ("b", 100, 100), ("a", 200, 100), ("c", 300, 100)])

    assert runner._encoder_inputs(req, 0, 400) == {"L": [3]}
    assert encoded == [[0], [1]]


def _mm_job(job_id, req, end, ec_loads=None, handover=()):
    from vllm.distributed.ec_transfer.ec_connector.cpu.common import (
        ECCPUConnectorMetadata,
    )

    meta = None
    if ec_loads:
        meta = ECCPUConnectorMetadata(
            loads={h: (tid, [tid], (1, 1)) for h, tid in ec_loads.items()}
        )
    return LaneJob(
        job_id=job_id, new_req=req, end=end, ec_metadata=meta, handover=handover
    )


def test_lane_frees_encoder_outputs_once_passed():
    """An output leaves the cache once the job has passed its placeholder,
    the rest at the job's end."""
    runner = _mm_runner([])
    cache = runner.encoder_cache.encoder_outputs
    req = _mm_req([("x", 0, 100), ("y", 250, 100), ("w", 400, 100)])
    runner.hold_encoder_outputs(_mm_job(0, req, 999))
    cache.update(x=0, y=1, w=3)

    runner.free_encoder_outputs(0, 300)
    assert set(cache) == {"y", "w"}  # y crosses the chunk's end.
    runner.free_encoder_outputs(0)
    assert not cache
    assert not runner._job_encoder_ends


def test_lane_keeps_a_recurring_output_until_its_last_place():
    runner = _mm_runner([])
    cache = runner.encoder_cache.encoder_outputs
    req = _mm_req([("x", 0, 100), ("y", 150, 50), ("x", 400, 100)])
    runner.hold_encoder_outputs(_mm_job(0, req, 999))
    cache.update(x=0, y=1)

    runner.free_encoder_outputs(0, 300)
    assert set(cache) == {"x"}
    runner.free_encoder_outputs(0, 500)
    assert not cache


def _held_peak(runner, req, chunk, rows=None):
    """Run one job over the request's prompt as the lane does (encode what
    each chunk reaches, the forward the last batch, then free what the chunk
    passed) and return the most encoder output rows its cache held (by
    ``rows``, else the request's own placeholder lengths)."""
    cache = runner.encoder_cache
    cache.add_request(req.req_id, None)
    cache.mm_features[req.req_id] = req.mm_features
    rows = rows or {f.identifier: f.mm_position.length for f in req.mm_features}
    end = max(f.mm_position.offset + f.mm_position.length for f in req.mm_features)
    runner.hold_encoder_outputs(_mm_job(0, req, end))
    peak = 0
    for lo in range(0, end, chunk):
        hi = min(lo + chunk, end)
        for inputs in runner._encoder_inputs(req, lo, hi).items():
            runner.model_state.execute_mm_encoder(dict([inputs]))
        peak = max(peak, sum(rows[h] for h in cache.encoder_outputs))
        runner.free_encoder_outputs(0, hi)
    return peak


def _held_runner(limit, item, mtp=False):
    """A lane runner stub whose budget allows ``limit`` inputs of ``item``
    rows each, as PrefillLaneRunner.__init__ derives it."""
    runner = _mm_runner([], budget=10**6, mtp=mtp)
    runner.prompt_encoder_rows = limit * item
    runner.held_extra_rows = 2 * item + limit // 2 * item
    return runner


@pytest.mark.parametrize("mtp", [False, True])
def test_lane_holds_the_inputs_a_chunk_reaches(mtp):
    """Small inputs back to back: a job holds those the chunk reaches and
    one across each end, far fewer than the prompt's."""
    runner = _held_runner(limit=64, item=10, mtp=mtp)
    req = _mm_req([(f"i{k}", 10 * k, 10) for k in range(64)])
    held = runner.held_encoder_rows(100, 1)
    assert held == 100 + mtp + 2 * 10 + 32 * 10
    assert 100 <= _held_peak(runner, req, 100) <= held < runner.prompt_encoder_rows


def test_lane_holds_an_input_larger_than_the_chunk():
    """An input longer than a chunk is held whole while chunks cross it,
    with the next one the last chunk reaches."""
    runner = _held_runner(limit=4, item=300)
    req = _mm_req([("a", 50, 300), ("b", 350, 300), ("c", 650, 300)])
    assert _held_peak(runner, req, 100) == 600 <= runner.held_encoder_rows(100, 1)


def test_lane_holds_the_inputs_a_prompt_repeats_until_their_last_place():
    """Inputs the prompt repeats at its end stay held between their places:
    beyond a chunk's reach, within the bound for repeats."""
    runner = _held_runner(limit=40, item=10)
    first = [(f"i{k}", 10 * k, 10) for k in range(20)]
    again = [(f"i{k}", 1000 + 10 * k, 10) for k in range(20)]
    req = _mm_req(first + again)
    held = runner.held_encoder_rows(100, 1)
    assert 100 + 2 * 10 < _held_peak(runner, req, 100) <= held < 400


def test_lane_jobs_at_once_hold_what_another_encoded_ahead_of_them():
    """With two multimodal jobs, one keeps the outputs another encoded for
    places it has yet to reach: beyond two jobs' chunk bounds, within two
    prompts'."""
    runner = _held_runner(limit=16, item=10)
    images = [(f"i{k}", 10 * k, 10) for k in range(16)]
    ahead = _mm_req([(h, 1000 + offset, n) for h, offset, n in images], "A")
    runner.hold_encoder_outputs(_mm_job(9, ahead, 1200))  # Still before them.
    _held_peak(runner, _mm_req(images, "B"), 10)
    assert len(runner.encoder_cache.encoder_outputs) == 16  # A keeps them.
    halves = [(f"c{k}", 10 * k, 10) for k in range(8)]
    repeat = halves + [(h, 80 + offset, n) for h, offset, n in halves]
    rows = dict.fromkeys([h for h, _, _ in images + halves], 10)
    peak = _held_peak(runner, _mm_req(repeat, "C"), 10, rows)
    assert 2 * runner.held_encoder_rows(10, 1) < peak
    assert peak <= runner.held_encoder_rows(10, 2)


def test_job_that_only_encodes_holds_one_profiled_batch():
    """The lane as the instance's encoder, its full-tier chunks smaller than
    the main path's per-step encoder budget, and an encoder cache of a third
    of it: a job that only encodes encodes the batch the encoder profile runs
    (the cache's) and holds only it until its save has copied it out. It may
    run beside the previous chunk's saves still in flight, so the rows held
    count it on top of what a chunk reaches, each within a prompt's."""
    batches: list[list[int]] = []
    runner = _mm_runner(batches, budget=1200)
    runner.prompt_encoder_rows = 36 * 100
    runner.held_extra_rows = 2 * 100 + 6 * 100
    reach = runner.held_encoder_rows(300, 1)
    runner.encodes_for_main = True
    held = runner.held_encoder_rows(300, 1)
    assert reach < 1200 and held == reach + 1200 < runner.prompt_encoder_rows

    req = _mm_req([(f"i{k}", 100 * k, 100) for k in range(36)])
    job = _mm_job(0, req, 0, handover=tuple(range(36)))
    runner.hand_over_encoder_outputs(job)
    assert [100 * len(batch) for batch in batches] == [1200, 1200, 1200]

    runner.prompt_encoder_rows = 1000
    assert runner.held_encoder_rows(300, 1) == 1000 + 1000


def test_job_that_only_encodes_saves_each_batch_before_the_next():
    """Each batch's save is waited for before the next batch is encoded, and
    the last one before the job returns; the batch's sources stay in the
    lane's cache, not handed to the save stream, until their copy ended."""
    log: list[Any] = []
    runner = _mm_runner(log, budget=100)
    cache = runner.encoder_cache.encoder_outputs

    class End:
        def __init__(self, mm_hashes):
            self.mm_hashes = mm_hashes

        def synchronize(self):
            # The sources are still held while their copy runs.
            assert all(h in cache for h in self.mm_hashes)
            log.append(("wait", self.mm_hashes))

    def ec_save(mm_hashes, meta, record_stream):
        assert not record_stream
        log.append(("save", mm_hashes))
        return End(mm_hashes)

    runner._ec_save = ec_save
    req = _mm_req([(f"i{k}", 100 * k, 100) for k in range(3)])
    runner._job_ec_saves[0] = (None, {f"i{k}" for k in range(3)})
    runner.hand_over_encoder_outputs(_mm_job(0, req, 0, handover=(0, 1, 2)))
    assert log == [
        [0],
        ("save", ["i0"]),
        ("wait", ["i0"]),
        [1],
        ("save", ["i1"]),
        ("wait", ["i1"]),
        [2],
        ("save", ["i2"]),
        ("wait", ["i2"]),
    ]
    assert not cache  # Freed once copied; nothing left in flight.


def test_lane_frees_an_output_jobs_share_once_every_job_passed_it():
    runner = _mm_runner([])
    cache = runner.encoder_cache.encoder_outputs
    a = _mm_req([("x", 0, 100), ("y", 100, 100)], "A")
    b = _mm_req([("y", 50, 100), ("z", 300, 100)], "B")
    runner.hold_encoder_outputs(_mm_job(0, a, 999))
    runner.hold_encoder_outputs(_mm_job(1, b, 999))
    cache.update(x=0, y=1, z=2)

    runner.free_encoder_outputs(0, 300)
    assert set(cache) == {"y", "z"}  # B still holds y.
    runner.free_encoder_outputs(1, 300)
    assert set(cache) == {"z"}
    runner.free_encoder_outputs(1)
    assert not cache


def test_lane_job_that_only_encodes_runs_without_a_forward(monkeypatch):
    """A job ending where it starts runs no chunk: it adds the request to the
    lane's encoder cache, encodes its inputs a budget at a time on the lane
    thread's stream, and forgets the request."""
    encoded: list[list[int]] = []
    runner = _mm_runner(encoded, budget=150)
    runner.state_block_size = None
    runner.host_history = None
    runner.end_job = lambda job_id: None
    runner.run_chunk = lambda *args: pytest.fail("no forward")
    # No forward added it to the runner.
    runner._remove_request = lambda req_id: False
    lane = object.__new__(PrefillLane)
    lane.runner = runner
    lane.chunk_limit = lane.full_chunk_limit = 2048
    lane._comm_timer = None
    lane.tiers = []
    stream = _FakeStream()
    lane.scope = ls.RunnerScope(name="test_lane", stream=stream)
    streams: list[Any] = []

    @contextlib.contextmanager
    def on(s):
        streams.append(s)
        yield

    monkeypatch.setattr(torch.cuda, "stream", on)
    req = _mm_req([("a", 100, 100), ("b", 300, 100), ("c", 500, 100)])
    req.num_computed_tokens = 150
    job = _mm_job(4, req, 150, handover=(0, 1, 2))

    assert sum(1 for _ in lane._run_job(job)) == 0

    assert streams == [stream]
    assert encoded == [[0], [1], [2]]
    assert not runner.encoder_cache.encoder_outputs
    assert not runner.encoder_cache.mm_features
    assert not runner._job_encoder_ends


def test_lane_holds_only_what_the_job_reaches():
    runner = _mm_runner([])
    req = _mm_req([("p", 0, 100), ("q", 200, 100), ("r", 600, 100)])
    req.num_computed_tokens = 150
    runner.hold_encoder_outputs(_mm_job(0, req, 600))
    # Before the prefix hit: no; at the job's end (lookahead): yes.
    assert runner._job_encoder_ends[0] == {"q": 300, "r": 700}


@pytest.mark.parametrize("mtp", [False, True])
def test_lane_loads_shared_directory_outputs_with_their_chunk(mtp):
    """With the shared-directory connector, a job loads the files it reaches
    chunk by chunk, by the encoder's rule, and releases nothing: the one at
    its end only with a drafter that reads it."""
    from vllm.distributed.ec_transfer.ec_connector.example_connector import (
        ECExampleConnectorMetadata,
        MMMeta,
    )

    runner = _mm_runner([], mtp=mtp)
    req = _mm_req([("a", 0, 100), ("b", 500, 100), ("c", 999, 100)])
    meta = ECExampleConnectorMetadata()
    for mm_hash in ("a", "b", "c"):
        meta.add_mm_data(MMMeta.make_meta(mm_hash, 100))
    runner.hold_encoder_outputs(
        LaneJob(job_id=3, new_req=req, end=999, ec_metadata=meta)
    )
    assert not runner.ec_steps

    runner.load_encoder_outputs(3, 200)
    assert isinstance(runner.ec_steps[-1], ECExampleConnectorMetadata)
    assert [m.mm_hash for m in runner.ec_steps[-1].mm_datas] == ["a"]
    runner.free_encoder_outputs(3, 200)
    runner.load_encoder_outputs(3, 999)
    loaded = ["b", "c"] if mtp else ["b"]
    assert [m.mm_hash for m in runner.ec_steps[-1].mm_datas] == loaded
    runner.free_encoder_outputs(3)
    assert len(runner.ec_steps) == 2
    assert not runner._job_ec_loads and not runner._job_ec_pending


def test_lane_loads_each_ec_output_with_its_chunk_and_releases_it_once_passed():
    """A job loads its pinned outputs chunk by chunk (those starting by the
    chunk's end) and releases its own transfer ids as it passes them, the rest
    at its end."""
    runner = _mm_runner([])
    req = _mm_req([("a", 0, 100), ("b", 500, 100), ("c", 999, 100)])
    job = _mm_job(3, req, 999, ec_loads={"a": 7, "b": 8, "c": 9})
    runner.hold_encoder_outputs(job)
    assert not runner.ec_steps

    runner.load_encoder_outputs(3, 200)
    assert set(runner.ec_steps[-1].loads) == {"a"}
    runner.free_encoder_outputs(3, 200)
    assert runner.ec_steps[-1].releases == [7] and not runner.ec_steps[-1].loads
    runner.load_encoder_outputs(3, 999)
    # The output at the job's end too (the drafter's lookahead).
    assert set(runner.ec_steps[-1].loads) == {"b", "c"}
    runner.free_encoder_outputs(3, 999)
    assert runner.ec_steps[-1].releases == [8]
    runner.free_encoder_outputs(3)
    assert runner.ec_steps[-1].releases == [9]
    assert not runner._job_ec_loads and not runner._job_ec_pending


def test_lane_keeps_a_load_while_another_job_reads_the_cached_output():
    """Job D was dispatched while the shared output h was still being saved,
    so it has no load (pin) of h; job C, dispatched once h was ready, loads
    it into the lane's cache and D reads that entry. When C passes h, its
    load must stay with the entry until D has passed h too: released
    earlier, the scheduler could evict h's host blocks and reuse them for
    another output while D still reads them."""
    import numpy as np

    from vllm.v1.worker.gpu.mm.encoder_cache import HostEncoderOutput

    runner = _mm_runner([])
    cache = runner.encoder_cache.encoder_outputs
    d = _mm_req([("h", 100, 100), ("n", 300, 100)], "D")
    c = _mm_req([("h", 0, 100)], "C")
    runner.hold_encoder_outputs(_mm_job(1, d, 999))
    runner.hold_encoder_outputs(_mm_job(2, c, 999, ec_loads={"h": 7}))

    runner.load_encoder_outputs(2, 200)
    assert set(runner.ec_steps[-1].loads) == {"h"}
    # C's load; D finds it cached.
    cache["h"] = HostEncoderOutput(
        shape=(100, 1),
        dtype=torch.float16,
        run_starts=np.array([0]),
        run_ends=np.array([200]),
        run_addrs=np.array([0]),
    )
    assert runner._encoder_inputs(d, 0, 250) == {}

    runner.free_encoder_outputs(2)
    assert "h" in cache  # D still holds it ...
    assert not any(step.releases for step in runner.ec_steps)  # ... pinned.

    runner.free_encoder_outputs(1, 250)
    assert "h" not in cache
    assert runner.ec_steps[-1].releases == [7]
    runner.free_encoder_outputs(1)
    assert not runner._cache_loads


def test_lane_keeps_one_load_per_cached_output_across_hand_offs():
    """Jobs keep passing a shared host-resident output on to later readers:
    the entry keeps one load, each further load is released as its job
    passes the output, and the kept one once, when the last reader leaves."""
    import numpy as np

    from vllm.v1.worker.gpu.mm.encoder_cache import HostEncoderOutput

    runner = _mm_runner([])
    cache = runner.encoder_cache.encoder_outputs
    reader = _mm_req([("h", 0, 100)], "R")
    runner.hold_encoder_outputs(_mm_job(0, reader, 999))  # holds h throughout
    for k in range(1, 4):
        runner.hold_encoder_outputs(_mm_job(k, _mm_req([("h", 0, 100)]), 999, {"h": k}))
        runner.load_encoder_outputs(k, 200)
        cache.setdefault(
            "h",
            HostEncoderOutput(
                shape=(100, 1),
                dtype=torch.float16,
                run_starts=np.array([0]),
                run_ends=np.array([200]),
                run_addrs=np.array([0]),
            ),
        )
        before = len(runner.ec_steps)
        runner.free_encoder_outputs(k)
        released = [t for s in runner.ec_steps[before:] for t in s.releases]
        # The first load stays with the entry; each later one goes at once.
        assert released == ([] if k == 1 else [k])
        assert runner._cache_loads == {"h": 1}

    before = len(runner.ec_steps)
    runner.free_encoder_outputs(0)
    assert [t for s in runner.ec_steps[before:] for t in s.releases] == [1]
    assert "h" not in cache and not runner._cache_loads


def test_lane_peak_encoder_beside_held_outputs():
    """The encoder's activations and the forward's come one after the other
    on the lane's stream: the larger one is counted, and the encoded outputs
    are not counted twice when they are held rows."""
    MiB = 1 << 20
    # Measured on V100 (one rank): a 605.5 MiB encoder peak of which 137 MiB
    # are the outputs, beside a 900 MiB forward.
    assert lane_peak_with_encoder(900 * MiB, 605 * MiB, 137 * MiB) == 900 * MiB
    # An encoder whose activations exceed the forward's sets the peak.
    assert lane_peak_with_encoder(300 * MiB, 605 * MiB, 137 * MiB) == 468 * MiB
    # Host resident outputs are no held rows: the whole run comes on top.
    assert lane_peak_with_encoder(900 * MiB, 605 * MiB, None) == 1505 * MiB


def test_lane_saves_what_it_encodes():
    """On a producer, the job saves each output it encodes once the lane's
    cache has it and before it lets go of it."""
    from vllm.distributed.ec_transfer.ec_connector.example_connector import (
        ECExampleConnectorMetadata,
    )

    runner = _mm_runner([])
    cache = runner.encoder_cache.encoder_outputs
    req = _mm_req([("a", 100, 100)])
    meta = ECExampleConnectorMetadata()
    meta.saves = ["a"]
    job = _mm_job(2, req, 1000)
    job.ec_metadata = meta
    runner.hold_encoder_outputs(job)

    cache["a"] = "a-out"  # Its chunk encoded it.
    runner.save_encoder_outputs(2)
    runner.free_encoder_outputs(2, 500)
    assert runner.ec_saves == [["a"]] and "a" not in cache
    runner.free_encoder_outputs(2)
    assert not runner.ec_steps and not runner._job_ec_saves


def test_lane_that_is_the_instance_encoder_writes_to_the_host_region_only():
    """When the lane is the instance's encoder, a job that only encodes
    encodes its inputs a budget at a time, saves each batch to the EC
    connector's host region and lets go of it before the next (the lane
    holds one budget of them), and keeps nothing for the main thread: the
    main path loads them from the region once the saves have landed."""
    from vllm.distributed.ec_transfer.ec_connector.cpu.common import (
        ECCPUConnectorMetadata,
    )

    encoded: list[list[int]] = []
    runner = _mm_runner(encoded, budget=150)
    req = _mm_req([("a", 100, 100), ("b", 300, 100)])
    req.num_computed_tokens = 50
    job = _mm_job(4, req, 50, handover=(0, 1))
    job.ec_metadata = ECCPUConnectorMetadata(saves={"a": [0], "b": [1]})
    runner.hold_encoder_outputs(job)
    cache = runner.encoder_cache.encoder_outputs
    held = []
    execute = runner.model_state.execute_mm_encoder

    def execute_mm_encoder(batch):
        held.append(sorted(cache))
        execute(batch)

    runner.model_state.execute_mm_encoder = execute_mm_encoder

    runner.hand_over_encoder_outputs(job)

    # Each batch was saved and let go of before the next was encoded.
    assert encoded == [[0], [1]]
    assert held == [[], []]
    assert runner.ec_saves == [["a"], ["b"]]
    assert not cache
    runner.free_encoder_outputs(4)
    assert not runner.encoder_cache.encoder_outputs


def test_lane_load_keeps_an_output_another_job_holds():
    """multimodal_max_jobs=2: job A encoded X and still needs it (its GPU
    output; A holds no pin on X's host blocks). Job B's load of X does not
    replace A's output, and B still releases its load once it passes X, so
    A never reads host blocks B's release lets go of."""
    runner = _mm_runner([])
    cache = runner.encoder_cache.encoder_outputs
    req_a = _mm_req([("x", 0, 100), ("x", 600, 100)], req_id="A")
    req_b = _mm_req([("x", 0, 100)], req_id="B")
    runner.hold_encoder_outputs(_mm_job(1, req_a, 999))
    cache["x"] = "a-gpu"
    runner.hold_encoder_outputs(_mm_job(2, req_b, 999, ec_loads={"x": 7}))

    runner.load_encoder_outputs(2, 200)
    assert cache["x"] == "a-gpu" and not runner.ec_steps
    runner.free_encoder_outputs(2)
    assert runner.ec_steps[-1].releases == [7] and not runner.ec_steps[-1].loads
    assert cache["x"] == "a-gpu"
    runner.free_encoder_outputs(1)
    assert not cache
