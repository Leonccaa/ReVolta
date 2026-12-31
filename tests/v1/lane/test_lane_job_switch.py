# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host job call boundaries, without model forwards or Host KV tables."""

from contextlib import closing, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, call, sentinel

import pytest
import torch

from vllm.distributed import parallel_state as ps
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.lane.jobs import LaneJob
from vllm.v1.lane.prefill import PrefillLane, PrefillLaneRunner, _TwinThread
from vllm.v1.lane.scope import RunnerScope, lane_scope

ROWS = 1072


@pytest.fixture
def should_do_global_cleanup_after_test() -> bool:
    return False  # CPU-only tests


def _runner(view=None):
    runner = object.__new__(PrefillLaneRunner)
    runner.host_history = view
    runner._host_job, runner._host_saved = None, {}
    return runner


def _job(job_id, n_chunks, hot_ids=(), *, handover=()):
    end = n_chunks * ROWS
    req = NewRequestData(
        req_id=str(job_id),
        prompt_token_ids=[0] * (end + ROWS),
        mm_features=[Mock()] if handover else [],
        sampling_params=None,
        pooling_params=None,
        block_ids=(),
        num_computed_tokens=0,
        lora_request=None,
    )
    return LaneJob(job_id, req, end, list(hot_ids), handover=handover)


@pytest.fixture
def lane_calls(monkeypatch):
    """Keep job/seat control flow real; record calls at the device boundary."""
    monkeypatch.setattr(torch.cuda, "stream", nullcontext)
    monkeypatch.setattr(ps, "use_tp_lane", nullcontext)
    monkeypatch.setattr(ps, "abort_tp_lane_collectives", lambda: None)
    monkeypatch.setattr(ps, "set_tp_lane_concurrent", lambda enabled: None)
    # Model the ranks agreeing on the same load, without a collective.
    comm = SimpleNamespace(agree_max=lambda load: load)
    group = SimpleNamespace(world_size=4, device_communicator=comm)
    monkeypatch.setattr(ps, "get_tp_group", lambda: group)
    calls = Mock()
    calls.host.replica_debug = None
    lane = object.__new__(PrefillLane)
    full = SimpleNamespace(synchronize=lambda: None)
    restricted = SimpleNamespace(wait_stream=calls.wait_ready, synchronize=lambda: None)
    lane.tiers = [
        SimpleNamespace(sms=80, stream=full),
        SimpleNamespace(sms=48, stream=restricted),
    ]
    lane.pipeline_streams = [
        SimpleNamespace(synchronize=lambda: None) for _ in lane.tiers
    ]
    lane.scope = RunnerScope(name="lane", stream=full)
    lane.chunk_limit, lane.full_chunk_limit = ROWS, 2 * ROWS
    lane.main_load = 1
    lane._comm_timer = None
    lane.graph_tiers = set()
    lane.runtime = SimpleNamespace(_stopping=False)

    def runner_for_seat(seat, view):
        def run_chunk(req, lo, hi, fresh=False):
            if seat == 0 and lo == 4 * ROWS:
                calls.resume(lane.runner._host_job, dict(lane.runner._host_saved))
            calls.forward(seat, req.req_id, lo, hi, fresh=fresh)

        runner = _runner(view)
        runner.state_block_size = ROWS
        runner.model_state = SimpleNamespace()
        runner._remove_request = lambda req_id: True
        runner.run_chunk = run_chunk
        return runner

    lane.runner = runner_for_seat(0, calls.host)
    lane.twin_runner = runner_for_seat(1, calls.twin_host)
    lane.runner.hold_encoder_outputs = lambda job: None
    lane.runner.load_encoder_outputs = lambda job_id, hi: None
    lane.runner.save_encoder_outputs = lambda job_id: None
    lane.runner.free_encoder_outputs = lambda job_id, before=None: None
    lane.runner.hand_over_encoder_outputs = lambda job: calls.encode(job.job_id)
    lane.twin = _TwinThread(RunnerScope(name="twin"), workspace_manager=None)
    start = lane.twin.start

    def start_twin(fn, *args):
        calls.launch_twin()
        return start(fn, *args)

    lane.twin.start = start_twin
    try:
        with lane_scope(lane.scope, workspace_manager=None):
            yield lane, calls
    finally:
        lane.twin.stop()


@pytest.mark.parametrize("host", [True, False], ids=["host-kv", "no-host-kv"])
def test_twin_follows_restored_job_before_running_again(lane_calls, host):
    lane, calls = lane_calls
    if not host:
        lane.runner.host_history = lane.twin_runner.host_history = None
    calls.host.save_job.return_value = sentinel.x_snapshot
    x = _job(1, 6, [3, 4] if host else [])
    y = _job(2, 2, [5] if host else [])

    with closing(lane._run_job(x)) as steps:
        next(steps)  # First four forwards of X overlap on the restricted tier.
        assert calls.mock_calls == [
            call.wait_ready(lane.scope.stream),
            *(
                [call.host.begin_job([3, 4]), call.twin_host.follow(calls.host)]
                if host
                else []
            ),
            call.launch_twin(),
            call.forward(0, "1", 0, ROWS, fresh=False),
            call.forward(1, "1", ROWS, 2 * ROWS, fresh=True),
            call.forward(0, "1", 2 * ROWS, 3 * ROWS, fresh=True),
            call.forward(1, "1", 3 * ROWS, 4 * ROWS, fresh=True),
        ]
        calls.reset_mock()

        lane.main_load = 0  # Y fits in one full-tier forward, so no twin.
        assert list(lane._run_job(y)) == []
        assert lane.runner._host_job is None
        assert lane.runner._host_saved == ({1: sentinel.x_snapshot} if host else {})
        assert calls.mock_calls == [
            *([call.host.save_job(), call.host.begin_job([5])] if host else []),
            call.forward(0, "2", 0, 2 * ROWS, fresh=False),
        ]
        calls.reset_mock()

        lane.main_load = 1
        assert list(steps) == []
        assert calls.mock_calls == [
            call.wait_ready(lane.scope.stream),
            *(
                [
                    call.host.restore_job(sentinel.x_snapshot),
                    call.twin_host.follow(calls.host),
                ]
                if host
                else []
            ),
            call.launch_twin(),
            call.resume(1 if host else None, {}),
            call.forward(0, "1", 4 * ROWS, 5 * ROWS, fresh=True),
            call.forward(1, "1", 5 * ROWS, 6 * ROWS, fresh=True),
        ]
    assert lane.runner._host_job is None and not lane.runner._host_saved


def test_ending_suspended_job_only_discards_its_snapshot():
    view = Mock()
    view.save_job.side_effect = [sentinel.x_snapshot, sentinel.y_snapshot]
    runner = _runner(view)
    runner.enter_job(1, [3])
    runner.enter_job(2, [4])
    runner.enter_job(3, [5])
    assert runner._host_job == 3
    assert runner._host_saved == {1: sentinel.x_snapshot, 2: sentinel.y_snapshot}
    view.reset_mock()

    runner.end_job(1)

    assert not view.mock_calls
    assert runner._host_job == 3
    assert runner._host_saved == {2: sentinel.y_snapshot}


def test_encode_only_job_does_not_open_host_history(lane_calls):
    lane, calls = lane_calls
    lane.runner.enter_job(1, [3])
    calls.reset_mock()
    # The scheduler's encode-only handover has no text range or lent IDs.
    job = _job(2, 0, handover=(0,))

    assert list(lane._run_job(job)) == []

    assert calls.mock_calls == [call.encode(job.job_id)]
    assert lane.runner._host_job == 1 and not lane.runner._host_saved


@pytest.mark.parametrize("end,expected", [(4896, [9, 4, 2]), (4897, [9, 4, 2, 8])])
def test_compact_job_binds_cached_and_new_history_once(end, expected):
    view = Mock(active=sentinel.directory)
    view.shape = SimpleNamespace(
        kernel_block_tokens=272, kernel_blocks_per_block=3, dcp_world_size=2
    )
    runner = _runner(view)
    runner._host_write_group = 1
    job = _job(0, 7, [15, 16])
    job.new_req.num_computed_tokens = 1632
    job.end = end
    job.new_req.block_ids = ([22], [9, 4, 2, 8, 7])

    for _ in range(2):
        runner.enter_job(job.job_id, job.host_hot_ids, job)
    view.begin_job.assert_called_once_with([15, 16], expected)


@pytest.mark.parametrize("twin", [False, True])
@pytest.mark.parametrize("remote", [False, True])
def test_cancel_between_turns_stops_only_the_aborted_job(lane_calls, twin, remote):
    lane, calls = lane_calls
    if not twin:
        lane.twin_runner = None
    steps = lane._run_job(_job(1, 12, [3, 4]))
    next(steps)
    assert calls.forward.call_count == (4 if twin else 1)
    calls.reset_mock()

    # Only one rank has seen the abort when the next tier is chosen.
    if remote:
        lane._agree_max = Mock(return_value=len(lane.tiers))
    else:
        lane.aborted_job_ids = (1,)
    assert list(steps) == []
    calls.forward.assert_not_called()
    assert lane.runner._host_job is None
    assert not lane.runner._host_saved

    lane._agree_max = lambda value: value
    assert list(lane._run_job(_job(2, 1, [5]))) == []
    calls.forward.assert_called_once_with(0, "2", 0, ROWS, fresh=False)


def test_cancel_stops_twin_before_starting_the_next_forward(lane_calls):
    lane, calls = lane_calls

    def cancel(*args, **kwargs):
        lane.aborted_job_ids = (1,)

    calls.forward.side_effect = cancel
    # No yield back to the queue: an unrelated job may run for seconds.
    assert list(lane._run_job(_job(1, 12, [3, 4]))) == []
    calls.forward.assert_called_once_with(0, "1", 0, ROWS, fresh=False)
    assert lane.runner._host_job is None
