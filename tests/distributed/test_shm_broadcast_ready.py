# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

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
def local_broadcast_pair(monkeypatch):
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
                n_reader=1, n_local_reader=1, max_chunk_bytes=1024, max_chunks=2
            )
            reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
        writer.wait_until_ready()
        reader.wait_until_ready()
        yield writer, reader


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
    local_broadcast_pair,
):
    writer, reader = local_broadcast_pair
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


def test_acquire_read_releases_slot_when_reader_raises(local_broadcast_pair):
    writer, reader = local_broadcast_pair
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
