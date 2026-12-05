# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill lane: chunk planning, SM tiers, the lane thread, start-up checks."""

import contextlib
import threading
from types import SimpleNamespace

import pytest
import torch

from vllm.distributed import parallel_state as ps
from vllm.v1.lane import scope as ls
from vllm.v1.lane.jobs import (
    MIN_LANE_CHUNK_TOKENS,
    LaneJob,
    LaneReport,
    next_chunk_end,
    plan_chunks,
)
from vllm.v1.lane.prefill import PrefillLane, select_tier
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
    # 816-token state blocks, 4096-token chunks: stride 4080 (5 blocks). The
    # scheduler's end is a state checkpoint (12 blocks).
    end = 12 * 816
    chunks = plan_chunks(0, end, limit=4096, state_block_size=816)
    assert [hi for _, hi in chunks] == [4080, 8160, end]
    _contiguous(chunks, 0, end)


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


def test_state_block_larger_than_limit():
    chunks = plan_chunks(0, 20000, limit=4096, state_block_size=8192)
    _contiguous(chunks, 0, 20000)
    ends = [hi for _, hi in chunks]
    assert 8192 in ends and 16384 in ends
    assert all(MIN <= hi - lo <= 4096 for lo, hi in chunks)


def test_single_chunk():
    assert plan_chunks(0, MIN, limit=4096) == [(0, MIN)]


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


def _wait_all(rt, n):
    report = LaneReport()
    while len(report.finished) + len(report.failed) < n:
        got = rt.take_report(wait_s=1.0)
        report.finished |= got.finished
        report.failed |= got.failed
    return report


def test_jobs_run_in_order_on_one_thread_inside_the_scope():
    rt = _runtime()
    seen = []
    main_thread = threading.get_ident()

    def job(i):
        def run():
            assert ls.in_lane() and threading.get_ident() != main_thread
            seen.append(i)

        return run

    for i in range(20):
        rt.submit(i, job(i))
    report = _wait_all(rt, 20)
    rt.shutdown()
    assert seen == list(range(20))
    assert report.finished == set(range(20)) and not report.failed
    assert not rt.take_report()


def test_failed_job_is_reported_and_the_queue_goes_on():
    rt = _runtime()
    seen = []

    def boom():
        raise RuntimeError("lane job failure (expected by the test)")

    rt.submit(1, lambda: seen.append(1))
    rt.submit(2, boom)
    rt.submit(3, lambda: seen.append(3))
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

    rt.submit(1, reuse)
    rt.submit(2, new)
    report = _wait_all(rt, 2)
    rt.shutdown()
    assert got["buf"] is reserved
    assert report.finished == {1} and report.failed == {2}
    assert scope.reserved_bytes() == nbytes


def test_take_report_waits_only_while_jobs_are_pending():
    rt = _runtime()
    gate = threading.Event()
    rt.submit(7, gate.wait)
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
    rt.submit(1, lambda: out.copy_(src))
    assert _wait_all(rt, 1).finished == {1}
    rt.shutdown()
    assert bool((out == 3.0).all())


# -- SM tiers ---------------------------------------------------------------


def test_select_tier():
    # Full GPU, then restricted tiers from the largest down.
    assert select_tier(0, 3) == 0
    assert select_tier(1, 3) == 1
    assert select_tier(2, 3) == 2
    assert select_tier(9, 3) == 2
    assert select_tier(0, 2) == 0 and select_tier(5, 2) == 1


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


def _tier_lane(monkeypatch, loads, end=20000, rank_loads=None):
    """A lane with a full-GPU tier and one 48-SM tier whose fake runner
    records each forward. ``loads[k]`` is this rank's main-path load seen
    before forward k; ``rank_loads`` the other TP rank's, if any."""
    tiers = [
        SimpleNamespace(sms=80, stream=_FakeStream()),
        SimpleNamespace(sms=48, stream=_FakeStream()),
    ]
    lane = object.__new__(PrefillLane)
    lane.tiers = tiers
    lane.scope = ls.RunnerScope(name="test_lane", stream=tiers[0].stream)
    lane.chunk_limit, lane.full_chunk_limit = 2048, 8192
    lane.main_load = loads[0]
    current: list[int] = []
    forwards = []

    def run_chunk(new_req, lo, hi):
        forwards.append((lo, hi, current[-1]))
        lane.main_load = loads[min(len(forwards), len(loads) - 1)]

    lane.runner = SimpleNamespace(
        state_block_size=None,
        run_chunk=run_chunk,
        _remove_request=lambda req_id: None,
    )

    @contextlib.contextmanager
    def on(stream):
        current.append(next(t.sms for t in tiers if t.stream is stream))
        yield

    monkeypatch.setattr(torch.cuda, "stream", on)
    if rank_loads is not None:
        calls: list[int] = []
        monkeypatch.setattr(
            ps, "get_tp_group", lambda: SimpleNamespace(world_size=2, cpu_group=None)
        )

        def all_reduce(value, op, group):
            other = rank_loads[min(len(calls), len(rank_loads) - 1)]
            calls.append(other)
            value[0] = max(int(value[0]), other)

        monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    else:
        monkeypatch.setattr(ps, "get_tp_group", lambda: SimpleNamespace(world_size=1))
    job = LaneJob(
        job_id=0,
        new_req=SimpleNamespace(req_id="L", num_computed_tokens=0),
        end=end,
    )
    lane._run_job(job)
    return forwards


def test_chunks_follow_the_tier_chosen_before_each_one(monkeypatch):
    # Idle, then a decode arrives, then it is gone.
    forwards = _tier_lane(monkeypatch, [0, 1, 0, 0])
    assert forwards == [
        (0, 8192, 80),
        (8192, 10240, 48),
        (10240, 18432, 80),
        (18432, 20000, 80),
    ]


def test_ranks_agree_on_tiers_from_different_readings(monkeypatch):
    # Each rank reads the shared signal at its own time; they agree on the
    # largest reading, so both run the same chunks on the same tiers.
    a, b = [0, 0, 2, 0, 0], [0, 1, 0, 0, 0]
    on_a = _tier_lane(monkeypatch, a, rank_loads=b)
    on_b = _tier_lane(monkeypatch, b, rank_loads=a)
    assert on_a == on_b
    assert on_a == _tier_lane(monkeypatch, [max(x, y) for x, y in zip(a, b)])
    assert [tier for _, _, tier in on_a] == [80, 48, 48, 80]


# -- start-up checks --------------------------------------------------------


def _fake_main(model, enabled=True):
    vllm_config = SimpleNamespace(
        prefill_lane_config=SimpleNamespace(
            enabled=enabled,
            lane_sms=56,
            sm_tiers=[56],
            chunk_tokens=4096,
            chunk_tokens_full=6144,
        ),
        kernel_config=SimpleNamespace(
            long_context_kv=SimpleNamespace(enabled=False),
            ple_disk_cascade_active=False,
        ),
        kv_transfer_config=None,
        speculative_config=None,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8192),
    )
    return SimpleNamespace(model=model, speculator=None), vllm_config


class _UndeclaredModel:
    pass


def test_lane_stays_off_for_undeclared_models(monkeypatch):
    def no_partition(*args, **kwargs):
        raise AssertionError("must not get as far as the partition")

    monkeypatch.setattr("vllm.v1.lane.partition.create_partition", no_partition)
    assert PrefillLane.create(*_fake_main(_UndeclaredModel())) is None
    assert PrefillLane.create(*_fake_main(_UndeclaredModel(), enabled=False)) is None


def test_lane_stays_off_with_host_kv(monkeypatch):
    class Declared:
        pass

    monkeypatch.setitem(ls._LANE_SUPPORT, Declared, (("x",), None))
    main, vllm_config = _fake_main(Declared())
    vllm_config.kernel_config.long_context_kv.enabled = True
    assert PrefillLane.create(main, vllm_config) is None


@pytest.mark.parametrize(
    "case, reason",
    [
        ("plain", None),
        ("mtp", None),
        ("kv_connector", "KV connectors"),
        ("dflash", "'dflash'"),
        ("no_kv_only", "KV-only"),
        ("deferred_commit", "deferred commit"),
        ("native_verify", "native MTP verifier"),
    ],
)
def test_lane_unsupported_reason(monkeypatch, case, reason):
    from vllm.v1.lane import lane_unsupported_reason, prefill_lane_chunk_tokens

    _, vllm_config = _fake_main(None)
    monkeypatch.setenv(
        "VLLM_SM70_MTP_KV_ONLY_PREFILL", "0" if case == "no_kv_only" else "1"
    )
    monkeypatch.setenv(
        "VLLM_SM70_MTP_GDN_NATIVE_VERIFY", "1" if case == "native_verify" else "0"
    )
    if case == "kv_connector":
        vllm_config.kv_transfer_config = object()
    if case != "plain":
        vllm_config.speculative_config = SimpleNamespace(
            method="dflash" if case == "dflash" else "mtp",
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
        kernel_config=SimpleNamespace(long_context_kv=SimpleNamespace(enabled=False)),
        kv_transfer_config=None,
        speculative_config=None,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=256),
        prefill_lane_config=SimpleNamespace(
            enabled=True, chunk_tokens=2048, chunk_tokens_full=None
        ),
    )
    assert "under 257" in lane_unsupported_reason(cfg)
    assert prefill_lane_chunk_tokens(cfg) == 0
    cfg.scheduler_config.max_num_batched_tokens = 8192
    assert lane_unsupported_reason(cfg) is None
    # Full-GPU chunks default to max_num_batched_tokens.
    assert prefill_lane_chunk_limits(cfg) == (2048, 8192)
    assert prefill_lane_chunk_tokens(cfg) == 8192


def test_tier_defaults():
    from vllm.config import PrefillLaneConfig

    config = PrefillLaneConfig(enabled=True)
    config.resolve({})
    assert config.sm_tiers == [48] and config.chunk_tokens_full is None
    config = PrefillLaneConfig(enabled=True, lane_sms=40)
    config.resolve({"sm_tiers": [64, 32], "chunk_tokens_full": 6144})
    assert config.sm_tiers == [64, 32] and config.chunk_tokens_full == 6144
