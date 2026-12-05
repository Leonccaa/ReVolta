# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill lane: chunk planning, the lane thread, start-up checks."""

import threading
from types import SimpleNamespace

import pytest
import torch

from vllm.v1.lane import scope as ls
from vllm.v1.lane.jobs import MIN_LANE_CHUNK_TOKENS, LaneReport
from vllm.v1.lane.prefill import PrefillLane, plan_chunks
from vllm.v1.lane.runtime import LaneRuntime

MIN = MIN_LANE_CHUNK_TOKENS


@pytest.fixture
def should_do_global_cleanup_after_test() -> bool:
    return False  # CPU-only tests


def _contiguous(chunks, start, end):
    assert chunks[0][0] == start and chunks[-1][1] == end
    assert all(a[1] == b[0] for a, b in zip(chunks, chunks[1:]))


# -- chunk planning ---------------------------------------------------------


def test_chunks_on_state_blocks_with_checkpoint():
    # 816-token state blocks, 4096-token chunks: stride 4080 (5 blocks).
    end = 10000 - 1
    chunks = plan_chunks(0, end, limit=4096, state_block_size=816)
    _contiguous(chunks, 0, end)
    # The checkpoint (9792) is dropped: the tail after it (207) is too short
    # to stand alone.
    assert [hi for _, hi in chunks] == [4080, 8160, end]
    end = 10300 - 1
    chunks = plan_chunks(0, end, limit=4096, state_block_size=816)
    assert [hi for _, hi in chunks] == [4080, 8160, end - end % 816, end]


def test_eagle_checkpoint_is_one_block_earlier():
    end = 10000 - 1
    chunks = plan_chunks(0, end, limit=4096, state_block_size=816, use_eagle=True)
    _contiguous(chunks, 0, end)
    ckpt = end - end % 816 - 816  # 8976
    assert [hi for _, hi in chunks] == [4080, 8160, ckpt, end]
    assert all(hi - lo <= 4096 for lo, hi in chunks)


def test_all_chunks_within_bounds_and_aligned_where_possible():
    for start in (0, 816, 1632):
        for end in range(start + MIN, start + 30000, 997):
            for eagle in (False, True):
                chunks = plan_chunks(
                    start, end, limit=8192, state_block_size=816, use_eagle=eagle
                )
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


# -- the lane thread --------------------------------------------------------


def _runtime(scope=None):
    return LaneRuntime(
        scope or ls.RunnerScope(name="test_lane"), lane_collectives=False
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


# -- start-up checks --------------------------------------------------------


def _fake_main(model, enabled=True):
    vllm_config = SimpleNamespace(
        prefill_lane_config=SimpleNamespace(
            enabled=enabled, lane_sms=56, chunk_tokens=4096
        ),
        kernel_config=SimpleNamespace(
            long_context_kv=SimpleNamespace(enabled=False),
            ple_disk_cascade_active=False,
        ),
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

    monkeypatch.setitem(ls._LANE_SUPPORT, Declared, ("x",))
    main, vllm_config = _fake_main(Declared())
    vllm_config.kernel_config.long_context_kv.enabled = True
    assert PrefillLane.create(main, vllm_config) is None


def test_qfn_declares_lane_support():
    model_mod = pytest.importorskip("vllm.models.qwen4_exp.nvidia.model")
    ok, why = ls.lane_support(object.__new__(model_mod.Qwen4ExpForCausalLM))
    assert ok, why
    ok, _ = ls.lane_support(object.__new__(model_mod.Qwen4ExpForConditionalGeneration))
    assert not ok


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
