# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import queue
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm.config import ParallelConfig, SchedulerConfig, VllmConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.v1.engine import EngineCoreRequestType as Kind
from vllm.v1.engine import core


def test_idle_batch_option():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    assert parser.parse_args([]).idle_batch_wait_ms == 0
    args = parser.parse_args(["--idle-batch-wait-ms", "1.5"])
    assert EngineArgs.from_cli_args(args).idle_batch_wait_ms == 1.5
    with pytest.raises(ValueError, match="idle_batch_wait_ms"):
        SchedulerConfig.default_factory(idle_batch_wait_ms=-1)


@pytest.mark.parametrize(
    "messages,limit,waits",
    [
        ([Kind.ADD], 4, [6]),
        ([Kind.ADD, Kind.ADD], 4, [6, 4]),
        ([Kind.ADD, Kind.ADD, Kind.ADD], 3, [6, 4]),
        ([Kind.ADD, Kind.ABORT], 4, [6]),
        ([Kind.ADD, Kind.WAKEUP], 4, [6]),
        ([Kind.ADD], 1, []),
        ([Kind.ADD, Kind.UTILITY], 4, [6]),
        ([Kind.ADD] * 5, 8, [6, 4, 2]),
    ],
)
def test_idle_batch_deadline(monkeypatch, messages, limit, waits):
    engine = object.__new__(core.EngineCoreProc)
    engine._idle_batch_wait_s = 0.006
    engine.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=limit)
    )
    engine.scheduler = Mock()
    engine.scheduler.get_idle_stats.return_value = None, None
    engine.scheduler.get_kv_connector.return_value = None
    engine.is_running = lambda: True
    handled: list[Kind] = []
    engine.has_work = lambda: Kind.ADD in handled
    engine.scheduler.get_num_unfinished_requests.side_effect = lambda: handled.count(
        Kind.ADD
    )
    engine._notify_idle_state_callbacks = Mock()
    engine.process_input_queue_block = True
    engine._can_block_for_lane = lambda: False
    engine._handle_client_request = lambda kind, data: handled.append(kind)
    clock = 0.0
    timeouts = []

    class Inputs(queue.Queue):
        def get(self, block=True, timeout=None):
            nonlocal clock
            if timeout is not None:
                timeouts.append(timeout * 1000)
                clock += 0.002
            return super().get(block=False)

    engine.input_queue = Inputs()
    for kind in messages:
        engine.input_queue.put((kind, None))
    monkeypatch.setattr(core, "time", SimpleNamespace(monotonic=lambda: clock))
    monkeypatch.setattr(
        core,
        "get_watch_dog",
        lambda: SimpleNamespace(disable=nullcontext, feed=lambda: None),
    )
    engine._process_input_queue()
    assert handled == messages
    assert timeouts == pytest.approx(waits)


@pytest.mark.parametrize(
    "dp,rank,asynchronous,expected",
    [(1, 0, False, 6), (1, 0, True, 0), (2, 0, False, 0), (2, 1, False, 0)],
)
def test_idle_batch_config(dp, rank, asynchronous, expected):
    config = VllmConfig(
        parallel_config=ParallelConfig(
            data_parallel_size=dp, data_parallel_rank=rank, is_moe_model=False
        ),
        scheduler_config=SchedulerConfig.default_factory(
            async_scheduling=asynchronous, idle_batch_wait_ms=6
        ),
    )
    assert config.scheduler_config.idle_batch_wait_ms == expected


@pytest.mark.parametrize("timeout", [0, 8])
def test_shutdown_during_collection(timeout):
    engine = object.__new__(core.EngineCoreProc)
    engine.vllm_config = SimpleNamespace(shutdown_timeout=timeout)
    engine.shutdown_state = core.EngineShutdownState.RUNNING
    engine.scheduler = Mock(host_history_pool=None)
    engine.scheduler.get_num_unfinished_requests.return_value = 1
    pending = ["A"]
    engine.has_work = lambda: bool(pending)
    engine.scheduler.finish_requests.side_effect = lambda *_: pending[:]
    engine._send_abort_outputs = Mock(side_effect=lambda _: pending.clear())
    engine._process_engine_step = Mock(side_effect=pending.clear)
    # A wakeup interrupts the blocking read after accepting A.
    engine._process_input_queue = engine.request_shutdown
    with pytest.raises(SystemExit):
        engine.run_busy_loop()
    if timeout:
        engine._process_engine_step.assert_called_once()
        engine.scheduler.finish_requests.assert_not_called()
    else:
        engine._process_engine_step.assert_not_called()
        engine._send_abort_outputs.assert_called_once_with(["A"])
