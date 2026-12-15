# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest import mock

import pytest
import zmq

from vllm.distributed.device_communicators import shm_broadcast
from vllm.distributed.device_communicators.shm_broadcast import MessageQueue


def test_wait_until_ready_can_abort():
    with zmq.Context() as context, context.socket(zmq.SUB) as socket:
        socket.connect("inproc://ready")
        socket.setsockopt(zmq.RCVTIMEO, 1000)
        reader = MessageQueue.__new__(MessageQueue)
        reader._is_writer = False
        reader._is_local_reader = True
        reader.local_socket = socket

        should_abort = mock.Mock(side_effect=[False, True])
        with pytest.raises(RuntimeError, match="^cancelled$"):
            reader.wait_until_ready(should_abort=should_abort)


def test_wait_until_ready_default():
    with (
        zmq.Context() as context,
        context.socket(zmq.XPUB) as pub,
        context.socket(zmq.SUB) as sub,
    ):
        pub.bind("inproc://ready")
        pub.setsockopt(zmq.RCVTIMEO, 1000)
        sub.setsockopt(zmq.RCVTIMEO, 1000)
        sub.setsockopt(zmq.SUBSCRIBE, b"")
        sub.connect("inproc://ready")

        writer = MessageQueue.__new__(MessageQueue)
        writer._is_writer = True
        writer.local_socket = pub
        writer.n_local_reader = 1
        writer.n_remote_reader = 0
        reader = MessageQueue.__new__(MessageQueue)
        reader._is_writer = False
        reader._is_local_reader = True
        reader.local_socket = sub

        writer.wait_until_ready()
        reader.wait_until_ready()


@pytest.fixture
def local_broadcast(monkeypatch, request):
    count = getattr(request, "param", 1)
    # Use inproc sockets and let the shared context own their cleanup.
    with zmq.Context() as context:
        monkeypatch.setattr(shm_broadcast, "Context", lambda: context)
        monkeypatch.setattr(
            shm_broadcast,
            "get_open_zmq_ipc_path",
            shm_broadcast.get_open_zmq_inproc_path,
        )
        with mock.patch.object(MessageQueue, "_close_zmq_on_collect"):
            writer = MessageQueue(
                n_reader=count, n_local_reader=count, max_chunk_bytes=1024, max_chunks=2
            )
            readers = [
                MessageQueue.create_from_handle(writer.export_handle(), rank=i)
                for i in range(count)
            ]
        writer.wait_until_ready()
        for reader in readers:
            reader.wait_until_ready()
        yield writer, *readers


@pytest.mark.parametrize("local_broadcast", [2], indirect=True)
@pytest.mark.parametrize("native", [False, True])
def test_worker_only_polls_during_solo_lane_work(local_broadcast, monkeypatch, native):
    from vllm.v1.executor.multiproc_executor import WorkerProc

    writer, reader, peer = local_broadcast
    runtime = SimpleNamespace(has_pending=True)
    lane = SimpleNamespace(main_load=0, runtime=runtime)
    worker = SimpleNamespace(_prefill_lane=lane)
    proc = SimpleNamespace(worker=worker, rpc_broadcast_mq=reader, rank=0)

    def start_decode(load):
        lane.main_load = load

    worker.start_decode = start_decode
    cond = reader._spin_condition

    real_poll = cond.poller.poll
    command = ("start_decode", (), {"load": 1}, 1)

    def wake(timeout):
        assert poll.call_count == 1
        writer.enqueue(command)
        events = real_poll(timeout=1000)
        assert cond.local_notify_socket in dict(events)
        return events

    monkeypatch.setattr(shm_broadcast.envs, "VLLM_USE_SPINLOOP_EXT", native)
    poll = mock.Mock(side_effect=wake)
    monkeypatch.setattr(cond.poller, "poll", poll)
    spin = mock.Mock(side_effect=InterruptedError)
    monkeypatch.setattr(
        shm_broadcast, "spinloop" if native else "sched_yield", spin, raising=False
    )

    # First wait polls. The received RPC starts decode, so the next wait spins.
    cond.record_read()
    with pytest.raises(InterruptedError):
        WorkerProc.worker_busy_loop(proc)
    poll.assert_called_once()
    assert lane.main_load == 1
    assert peer.dequeue(timeout=1) == command

    # This rank can be idle even if other ranks are still finishing lane work.
    lane.main_load = 0
    runtime.has_pending = False
    for current in (lane, None):
        worker._prefill_lane = current
        cond.record_read()
        with pytest.raises(InterruptedError):
            WorkerProc.worker_busy_loop(proc)
    poll.assert_called_once()
    assert spin.call_count == 3


@pytest.mark.parametrize("should_warn", [False, True])
def test_reader_timeout_caps_indefinite_waits(monkeypatch, should_warn):
    monkeypatch.setattr(shm_broadcast, "VLLM_RINGBUFFER_WARNING_INTERVAL", 60)
    timeout = MessageQueue.ReadTimeoutWithWarnings(
        timeout=None, should_warn=should_warn
    )
    assert timeout.timeout_ms() == 5000


def test_reader_timeout_respects_deadline_and_warnings(monkeypatch):
    monkeypatch.setattr(shm_broadcast, "VLLM_RINGBUFFER_WARNING_INTERVAL", 2)
    with mock.patch.object(shm_broadcast, "time") as clock:
        clock.monotonic.return_value = 10.0
        timeout = MessageQueue.ReadTimeoutWithWarnings(timeout=3, should_warn=True)
        assert timeout.timeout_ms() == 2000
        assert not timeout.should_warn()

        clock.monotonic.return_value = 12.0
        assert timeout.should_warn()
        assert not timeout.should_warn()
        assert timeout.timeout_ms() == 1000

        clock.monotonic.return_value = 13.0
        with pytest.raises(TimeoutError):
            timeout.timeout_ms()


def test_reader_rechecks_shm_after_idle_wait_timeout_without_notify(
    local_broadcast,
):
    writer, reader = local_broadcast
    reader._spin_condition.last_read = 0
    reader._spin_condition.busy_loop_s = 0

    def poll_timeout(*, timeout):
        # Publish after the reader checks SHM. acquire_write does not notify.
        with writer.acquire_write(timeout=0.1) as buf:
            buf[0] = 123
        return []

    with mock.patch.object(
        reader._spin_condition.poller, "poll", side_effect=poll_timeout
    ) as poll:
        with reader.acquire_read(indefinite=True) as buf:
            assert buf[0] == 123
        poll.assert_called_once_with(timeout=5000)


def test_acquire_read_releases_slot_when_reader_raises(local_broadcast):
    writer, reader = local_broadcast
    writer.enqueue("first", timeout=0.1)
    writer.enqueue("second", timeout=0.1)

    error = RuntimeError("reader failed")
    with pytest.raises(RuntimeError) as raised, reader.acquire_read(timeout=0.1):
        raise error
    assert raised.value is error

    with writer.buffer.get_metadata(0) as metadata:
        assert metadata[0] == 1
        assert metadata[1] == 1

    writer.enqueue("third", timeout=0.1)
    assert reader.dequeue(timeout=0.1) == "second"
    assert reader.dequeue(timeout=0.1) == "third"
