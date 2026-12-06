# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import logging
import os
from collections import deque
from contextlib import nullcontext
from queue import Queue
from types import SimpleNamespace

import pytest
import torch

import vllm.distributed as distributed
from tests.v1.lane.test_lane_scheduler import _issue, _output, _scheduler
from tests.v1.lane.test_prefill_lane import _FakeStream, _runtime
from tests.v1.lane.test_prefill_lane import tp_groups as tp_groups
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    _log_replica_write_differences,
)
from vllm.models.qwen4_exp.nvidia.host_kv.history import (
    HostHistoryRunnerView,
    HostHistoryShape,
    HostHistoryStore,
)
from vllm.models.qwen4_exp.nvidia.host_kv.replica_debug import ReplicaWriteDebug
from vllm.v1.attention.kv_codecs import INT8
from vllm.v1.core.sched.lane import LaneReportAggregator
from vllm.v1.engine.core import EngineCore
from vllm.v1.executor.multiproc_executor import FutureWrapper
from vllm.v1.lane.prefill import PrefillLane
from vllm.v1.metrics.store import StoreMetrics
from vllm.v1.request import RequestStatus

pytestmark = pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1",
    reason="Host KV debug hashes run on the CPU interpreter here",
)


@pytest.mark.parametrize("private", [False, True], ids=["shared", "mtp"])
def test_replica_hashes_compare_staged_and_uva_encoded_sources(caplog, private):
    shape = HostHistoryShape(
        num_blocks=4,
        kernel_blocks_per_block=2,
        kernel_block_tokens=8,
        num_layers=1,
        kv_heads=1,
        head_dim=16,
        dtype=torch.int8,
        hot_slots=64,
        max_requests=2,
        selection_width=4,
        max_write_rows=3,
        row_groups=2,
        layout_cache_dtype=INT8.name,
        staged_writethrough=True,
    )
    name = "mtp.qsa" if private else "model.qsa"
    names = [name]
    stores = [HostHistoryStore(shape, names, device="cpu") for _ in range(2)]
    try:
        for store in stores:
            assert store.replica_debug is None
            store.replica_debug = ReplicaWriteDebug(shape, names, store.device, 3)
            store.bind_pages([(1, 3)])
        slots = [17, 25, 26]
        source = torch.arange(48, dtype=torch.float32).view(3, 1, 16) / 32
        key, ks = INT8.encode(source)
        value, vs = INT8.encode(source.flip(-1))
        slots_tensor = torch.tensor(slots)

        for step in (1, 2):
            reports = []
            for rank, store in enumerate(stores):
                debug = store.replica_debug
                assert debug is not None
                debug.begin_step()
                if rank == 0:
                    store.prepare_write(slots)
                value_scale = vs.clone()
                if step == 2 and rank == 1:
                    # Change one encoded scale bit without changing K or V.
                    value_scale.view(torch.int32)[0, 0] ^= 1
                store.layers[0].write_encoded(
                    key,
                    value,
                    slots_tensor,
                    key_scale=ks,
                    value_scale=value_scale,
                )
                # Recursive MTP writes use UVA and have at most one row per
                # request, even when the decode replay is padded.
                store.write_plan = None
                draft_batches = ([17, 27, -1], [18, 28, -1]) if private else ()
                for draft_slots in draft_batches:
                    store.layers[0].write_encoded(
                        key,
                        value,
                        torch.tensor(draft_slots),
                        key_scale=ks,
                        value_scale=vs,
                        decode=True,
                    )
                hashes = debug.finish_step()
                rows = (1, 2, 9, 10, 11, 12) if private else (1, 9, 10)
                assert hashes.keys() == {(name, 3, row) for row in rows}
                if private:
                    assert len(hashes[name, 3, 1]) == 2
                    assert hashes[name, 3, 1][-1] == hashes[name, 3, 2][0]
                metadata = OffloadingWorkerMetadata()
                metadata.replica_write_hashes = {(step, rank): hashes}
                reports.append(metadata)
            merged = reports[0].aggregate(reports[1])
            assert isinstance(merged, OffloadingWorkerMetadata)
            assert merged.replica_write_hashes is not None
            with caplog.at_level(logging.INFO):
                _log_replica_write_differences(merged.replica_write_hashes)
            if step == 1:
                assert not any("Host KV" in r.message for r in caplog.records)
        logs = [r for r in caplog.records if "step=2 ranks=0/1" in r.message]
        [record] = logs
        assert record.levelno == (logging.INFO if private else logging.WARNING)
        assert record.message.endswith(f"step=2 ranks=0/1 page=3 layer={name} rows=1")
    finally:
        for store in stores:
            store.close()


def _lane_report(monkeypatch, job, rank, case):
    names = ["model.qsa", "mtp.qsa"]
    shape = HostHistoryShape(
        num_blocks=4,
        kernel_blocks_per_block=2,
        kernel_block_tokens=8,
        num_layers=len(names),
        kv_heads=1,
        head_dim=16,
        dtype=torch.int8,
        hot_slots=64,
        max_requests=2,
        selection_width=4,
        max_write_rows=3,
        row_groups=2,
        layout_cache_dtype=INT8.name,
        staged_writethrough=True,
    )
    store = HostHistoryStore(shape, names, device="cpu")
    runtime = _runtime()
    try:
        lane = object.__new__(PrefillLane)
        lane.runtime = runtime
        lane.scope = runtime.scope
        lane.tiers = [SimpleNamespace(stream=_FakeStream(), sms=80)]
        lane.chunk_limit, lane.full_chunk_limit = 512, 1024
        lane._agreed_main_load = lambda: 0
        view = HostHistoryRunnerView(store)
        if case == "off":
            assert view.replica_debug is store.replica_debug is None
        else:
            store.replica_debug = ReplicaWriteDebug(shape, names, store.device, 3)
            runtime.call(view.init_replica_debug, lane.full_chunk_limit)
            assert view.replica_debug is not store.replica_debug
            assert [len(r) for r in view.replica_debug.records] == [1024, 1024]
            assert [len(r) for r in store.replica_debug.records] == [3, 7]
        store.bind_pages([(1, 3)])
        source = torch.arange(48, dtype=torch.float32).view(3, 1, 16) / 32
        key, ks = INT8.encode(source)
        value, vs = INT8.encode(source.flip(-1))
        lane_value = value.clone()
        if rank == 1 and case in ("different", "failed", "aborted"):
            lane_value[0, 0, 0] ^= 1

        def write(layer, payload, slots):
            layer.write_encoded(
                key, payload, torch.tensor(slots), key_scale=ks, value_scale=vs
            )

        def run_chunk(_, lo, hi):
            assert (lo, hi) == (job.new_req.num_computed_tokens, job.end)
            write(view.layers[0], lane_value, [27, 28, 29])
            # The main window both opens and closes inside the lane window.
            debug = store.replica_debug
            if debug is not None:
                debug.begin_step()
                write(store.layers[0], value, [17, 25, 26])
                assert debug.finish_step().keys() == {
                    ("model.qsa", 3, row) for row in (1, 9, 10)
                }
            write(view.layers[1], lane_value, [27, 28, 29])
            if case == "failed" and rank == 1:
                raise RuntimeError("test lane job failure")

        lane.runner = SimpleNamespace(
            host_history=view,
            state_block_size=None,
            begin_job=lambda _: None,
            run_chunk=run_chunk,
            _remove_request=lambda _: None,
        )
        monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
        monkeypatch.setattr(
            distributed, "get_world_group", lambda: SimpleNamespace(rank_in_group=rank)
        )
        lane.submit([job])
        runtime.call(lambda: None)
        report = lane.take_report(idle=False)
        if case == "failed" and rank == 1:
            assert report.failed == {job.job_id}
        else:
            assert report.finished == {job.job_id}
        if case == "off":
            assert report.replica_write_hashes is None
        else:
            [(window, (rows, dropped))] = report.replica_write_hashes[
                job.job_id
            ].items()
            assert window == (job.new_req.num_computed_tokens, rank)
            assert dropped == 0
            assert rows.keys() == {
                (name, 3, row) for name in names for row in (11, 12, 13)
            }
        return report
    finally:
        runtime.shutdown()
        store.close()


@pytest.mark.parametrize("case", ["same", "different", "off"])
def test_lane_replica_hashes(monkeypatch, caplog, case):
    scheduler = _scheduler()
    scheduler.lane.store_metrics = metrics = StoreMetrics()
    _, issued = _issue(scheduler)
    (job,) = issued.lane_jobs
    reports = [_lane_report(monkeypatch, job, rank, case) for rank in range(2)]
    aggregator = LaneReportAggregator(world_size=2)
    out = aggregator.aggregate([_output(issued, reports[0]), _output(issued)])
    assert out.lane_report is None
    out = aggregator.aggregate([_output(issued), _output(issued, reports[1])])
    assert out.lane_report.finished == {job.job_id}

    with caplog.at_level(logging.INFO):
        scheduler.lane.update(out.lane_report)
        counters = metrics.export(0.0)["counters"]
    logs = [r for r in caplog.records if r.message.startswith("Host KV")]
    if case == "off":
        assert out.lane_report.replica_write_hashes is None
        assert not logs and not counters
        assert "host_kv_replica_" not in caplog.text
    else:
        assert out.lane_report.replica_write_hashes == {}
        assert counters == {
            "host_kv_replica_matched": 4 if case == "different" else 6,
            "host_kv_replica_mismatched": 2 if case == "different" else 0,
            "host_kv_replica_unpaired": 0,
            "host_kv_replica_dropped": 0,
        }
        assert "Store stats: counters=" in caplog.text
        assert "host_kv_replica_matched" in caplog.text
        if case == "different":
            shared, mtp = logs
            suffix = f"job={job.job_id} lo=0 ranks=0/1 page=3"
            assert shared.levelno == logging.WARNING
            assert shared.message == (
                f"Host KV replica write mismatch: {suffix} layer=model.qsa rows=1"
            )
            assert mtp.levelno == logging.INFO
            assert mtp.message == (
                f"Host KV MTP private write differences: {suffix} layer=mtp.qsa rows=1"
            )
        else:
            assert not logs


@pytest.mark.parametrize("case", ["failed", "aborted"])
def test_lane_unpaired_hashes_on_failure_or_same_step_abort(monkeypatch, caplog, case):
    scheduler = _scheduler()
    scheduler.lane.store_metrics = metrics = StoreMetrics()
    request, issued = _issue(scheduler)
    (job,) = issued.lane_jobs
    reports = [_lane_report(monkeypatch, job, rank, case) for rank in range(2)]
    aggregator = LaneReportAggregator(world_size=2)
    engine = EngineCore.__new__(EngineCore)
    engine.scheduler = scheduler
    engine.vllm_config = scheduler.vllm_config
    engine.aborts_queue = Queue()
    futures: deque[FutureWrapper] = deque()

    def execute_model(step, *, non_block):
        assert non_block

        def get_response():
            if case == "aborted":
                engine.aborts_queue.put([request.request_id])
            return [_output(step, report) for report in reports]

        def merge(outputs):
            result = aggregator.aggregate(outputs)
            assert not scheduler.lane.jobs[job.job_id].aborted
            if case == "aborted":
                assert result.lane_report.finished == {job.job_id}
            else:
                assert result.lane_report.failed == {job.job_id}
            assert metrics.counters == {}
            return result

        return FutureWrapper(futures, get_response, merge)

    engine.model_executor = SimpleNamespace(execute_model=execute_model)
    with caplog.at_level(logging.INFO):
        engine.step()
    if case == "aborted":
        assert request.status == RequestStatus.FINISHED_ABORTED
        assert job.job_id not in scheduler.lane.jobs
    assert metrics.counters["host_kv_replica_unpaired"] == 12
    assert metrics.counters["host_kv_replica_matched"] == 0
    assert metrics.counters["host_kv_replica_mismatched"] == 0
    assert metrics.counters["host_kv_replica_dropped"] == 0
    assert not any(r.message.startswith("Host KV") for r in caplog.records)
