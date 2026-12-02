# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for NIXL producer and consumer sessions."""

from unittest.mock import MagicMock

import pytest

from vllm.distributed.ec_transfer.ec_connector.cpu.protocol import (
    XferAck,
    XferReq,
    XferStatus,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.scheduler.embedding_cache import (
    EmbeddingCache,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.session import (
    ConsumerSession,
    ConsumerXfer,
    ProducerSession,
    XferState,
)

# ── helpers ───────────────────────────────────────────────────────────────────


def _make_data(xfer_state: str = "PROC") -> MagicMock:
    data = MagicMock()
    data.check_xfer_state.return_value = xfer_state
    data.post_read.return_value = 99
    return data


def _ok_ack(
    mm_hash: str = "h1",
    session_id: str = "sess-1",
    src_indices: list | None = None,
) -> XferAck:
    return XferAck(
        mm_hash=mm_hash,
        status=XferStatus.OK,
        session_id=session_id,
        src_block_indices=src_indices or [0, 1],
        agent_metadata=b"meta",
        mem_descriptor=b"desc",
    )


def _xfer(
    data: MagicMock | None = None,
    consumer_session_id: str = "sess-1",
) -> ConsumerXfer:
    return ConsumerXfer(
        mm_hash="h1",
        block_indices=[10, 11],
        data=data or _make_data(),
        consumer_session_id=consumer_session_id,
    )


def _started(data: MagicMock | None = None) -> ConsumerXfer:
    """ConsumerXfer that has already received an OK XferAck."""
    x = _xfer(data)
    x.handle_ack(_ok_ack(session_id="sess-1", src_indices=[5, 6]), agent_name="agent-1")
    return x


# ── ProducerSession ───────────────────────────────────────────────────────────


def _xfer_req(mm_hash: str = "h1", session_id: str = "sess-1") -> XferReq:
    return XferReq(
        mm_hash=mm_hash, compatibility_hash="hash-abc", session_id=session_id
    )


def _make_producer_session(cache: EmbeddingCache | None = None) -> ProducerSession:
    data = _make_data()
    data.get_agent_metadata.return_value = b"meta"
    data.get_mem_descriptor.return_value = b"desc"
    return ProducerSession(
        transport=MagicMock(),
        data=data,
        cache=cache or EmbeddingCache(num_blocks=8),
        compat_hash="hash-abc",
    )


def test_producer_session_grant_pins_ready_entry_and_returns_blocks():
    cache = EmbeddingCache(num_blocks=8)
    cache.alloc("h1", 2)
    cache.mark_ready("h1")
    s = _make_producer_session(cache)

    ack = s._grant_or_nack(_xfer_req(mm_hash="h1"))

    assert ack.status == XferStatus.OK
    entry = cache.get("h1")
    assert not entry.evictable  # pinned by the grant
    assert list(ack.src_block_indices) == list(entry.block_ids)


def test_producer_session_grant_nacks_missing_entry():
    s = _make_producer_session()
    ack = s._grant_or_nack(_xfer_req(mm_hash="nope"))
    assert ack.status == XferStatus.NACK_MISSING


def test_producer_session_grant_nacks_not_ready_entry_as_retryable():
    """An announced entry whose save is still in flight is distinguished from a
    miss, so the consumer retries instead of falling back to local compute."""
    cache = EmbeddingCache(num_blocks=8)
    cache.alloc("h1", 2)  # not ready
    s = _make_producer_session(cache)
    ack = s._grant_or_nack(_xfer_req(mm_hash="h1"))
    assert ack.status == XferStatus.NACK_NOT_READY


def test_producer_session_grant_nacks_version_mismatch():
    cache = EmbeddingCache(num_blocks=8)
    cache.alloc("h1", 2)
    cache.mark_ready("h1")
    s = _make_producer_session(cache)
    req = XferReq(
        mm_hash="h1",
        compatibility_hash="hash-abc",
        session_id="sess-1",
        connector_version=-1,
    )

    ack = s._grant_or_nack(req)

    assert ack.status == XferStatus.NACK_VERSION
    entry = cache.get("h1")
    assert entry.evictable  # nothing was pinned


def test_producer_session_grant_nacks_compat_hash_mismatch():
    cache = EmbeddingCache(num_blocks=8)
    cache.alloc("h1", 2)
    cache.mark_ready("h1")
    s = _make_producer_session(cache)
    req = XferReq(mm_hash="h1", compatibility_hash="wrong-hash", session_id="sess-1")

    ack = s._grant_or_nack(req)

    assert ack.status == XferStatus.NACK_INCOMPAT
    entry = cache.get("h1")
    assert entry.evictable  # nothing was pinned


def test_producer_session_notif_unpins_via_cache():
    cache = EmbeddingCache(num_blocks=8)
    cache.alloc("h1", 2)
    cache.mark_ready("h1")
    s = _make_producer_session(cache)
    s._grant_or_nack(_xfer_req(mm_hash="h1", session_id="sess-1"))
    entry = cache.get("h1")
    assert not entry.evictable  # pinned

    # Reissuing an unanswered grant on reconnect keeps a single source pin.
    assert s._grant_or_nack(_xfer_req()).status == XferStatus.OK
    s._data.get_new_notifs.return_value = {"agent": [b"sess-1:h1"]}
    s._drain_notifs()

    assert entry.evictable  # unpinned via cache
    assert s._active_xfers == {}


def test_producer_session_close_unpins_outstanding_grants():
    cache = EmbeddingCache(num_blocks=8)
    cache.alloc("h1", 2)
    cache.mark_ready("h1")
    s = _make_producer_session(cache)
    s._grant_or_nack(_xfer_req(mm_hash="h1", session_id="sess-1"))

    s.close()

    assert cache.get("h1").evictable
    assert s._active_xfers == {}


# ── ConsumerXfer.handle_ack ───────────────────────────────────────────────────


def test_consumer_xfer_handle_ack_ok_starts_read():
    data = _make_data()
    x = _xfer(data)
    x.handle_ack(_ok_ack(), agent_name="agent-1")
    assert x.transfer_handle == 99


def test_consumer_xfer_handle_ack_notif_msg_is_session_id_colon_mm_hash():
    data = _make_data()
    x = _xfer(data, consumer_session_id="my-sess")
    x.handle_ack(_ok_ack(mm_hash="h1"), agent_name="agent-1")
    _, kwargs = data.post_read.call_args
    assert kwargs["notif_msg"] == b"my-sess:h1"


def test_consumer_xfer_handle_ack_forwards_correct_args():
    data = _make_data()
    x = _xfer(data)
    x.handle_ack(_ok_ack(src_indices=[5, 6]), agent_name="agent-1")
    args, _ = data.post_read.call_args
    assert args[0] == [10, 11]  # local block_indices
    assert args[1] == "agent-1"  # agent_name (not a raw handle)
    assert args[2] == [5, 6]  # remote src_block_indices


# ── ConsumerXfer.poll — WAITING_ACK ──────────────────────────────────────────


def test_consumer_xfer_poll_waiting_ack():
    assert _xfer().poll() == XferState.WAITING_ACK


# ── ConsumerXfer.poll — READING ───────────────────────────────────────────────


def test_consumer_xfer_poll_reading_proc():
    assert _started().poll() == XferState.READING


def test_consumer_xfer_poll_reading_done_releases_handle():
    data = _make_data(xfer_state="DONE")
    x = _started(data)
    assert x.poll() == XferState.DONE
    data.release_xfer_handle.assert_called_once_with(99)
    assert x.transfer_handle is None


def test_consumer_xfer_poll_reading_unexpected_state_fails():
    data = _make_data(xfer_state="ERR")
    x = _started(data)
    with pytest.raises(RuntimeError, match="EC NIXL READ failed"):
        x.poll()
    data.release_xfer_handle.assert_not_called()


# ── ConsumerXfer.release ────────────────────────────────────────────


def test_consumer_xfer_release_releases_handle():
    data = _make_data()
    x = _started(data)
    x.release()
    data.release_xfer_handle.assert_called_once_with(99)


def test_consumer_xfer_release_noop_when_no_handle():
    data = _make_data()
    _xfer(data).release()
    data.release_xfer_handle.assert_not_called()


# ── ConsumerSession ───────────────────────────────────────────────────────────


def _make_consumer_session(data=None):
    zmq_conn = MagicMock()
    zmq_conn.recv.return_value = []
    return ConsumerSession(
        addr=("host", 1234),
        zmq_conn=zmq_conn,
        transport=MagicMock(),
        data=data or _make_data(),
        compat_hash="hash-abc",
    )


def test_consumer_session_has_stable_session_id():
    s = _make_consumer_session()
    assert isinstance(s._session_id, str) and len(s._session_id) > 0
    assert s._session_id == s._session_id  # stable


def test_consumer_session_start_xfer_sends_req_with_session_id():
    import msgspec

    s = _make_consumer_session()
    s.start_xfer("h1", [0, 1])
    raw = s._zmq.send.call_args[0][0]
    req = msgspec.msgpack.decode(raw, type=XferReq)
    assert req.mm_hash == "h1"
    assert req.session_id == s._session_id


def test_consumer_session_poll_done_goes_to_completed():
    import msgspec

    data = _make_data(xfer_state="PROC")
    s = _make_consumer_session(data)
    s.start_xfer("h1", [0, 1])

    ack = XferAck(
        mm_hash="h1",
        status=XferStatus.OK,
        session_id=s._session_id,
        src_block_indices=[5, 6],
        agent_metadata=b"meta",
        mem_descriptor=b"desc",
    )
    data.add_remote_peer.return_value = "agent-1"
    raw_ack = msgspec.msgpack.encode(ack)

    data.check_xfer_state.return_value = "DONE"
    s.poll([raw_ack])

    results = s.take_results()
    assert "h1" in results.completed
    assert not results.tombstoned


def test_consumer_session_poll_nack_goes_to_tombstoned():
    import msgspec

    s = _make_consumer_session()
    s.start_xfer("h1", [0, 1])
    nack = XferAck(mm_hash="h1", status=XferStatus.NACK_MISSING)
    s.poll([msgspec.msgpack.encode(nack)])
    results = s.take_results()
    assert "h1" in results.tombstoned
    assert not results.completed


def test_consumer_session_poll_not_ready_nack_goes_to_retryable():
    """A not-ready NACK must leave the request waiting for the remote cache."""
    import msgspec

    s = _make_consumer_session()
    s.start_xfer("h1", [0, 1])
    nack = XferAck(mm_hash="h1", status=XferStatus.NACK_NOT_READY)
    s.poll([msgspec.msgpack.encode(nack)])
    results = s.take_results()
    assert "h1" in results.retryable
    assert not results.tombstoned
    assert not results.completed


def test_consumer_session_take_results_clears_state():
    s = _make_consumer_session()
    s.start_xfer("h1", [0, 1])
    s.on_peer_down()
    r1 = s.take_results()
    assert "h1" in r1.retryable
    r2 = s.take_results()
    assert not r2.retryable


def test_consumer_session_on_peer_down_cancels_waiting_ack():
    s = _make_consumer_session()
    s.start_xfer("h1", [0, 1])
    s.on_peer_down()
    results = s.take_results()
    assert "h1" in results.retryable
    assert not results.tombstoned


def test_consumer_session_on_peer_down_leaves_posted_read_in_flight():
    import msgspec

    data = _make_data(xfer_state="PROC")
    s = _make_consumer_session(data)
    s.start_xfer("h1", [0, 1])
    s.poll([msgspec.msgpack.encode(_ok_ack(session_id=s._session_id))])

    s.on_peer_down()
    assert not s.take_results().retryable
    data.release_xfer_handle.assert_not_called()

    data.check_xfer_state.return_value = "DONE"
    s.poll([])
    assert s.take_results().completed == {"h1"}
    data.release_xfer_handle.assert_called_once_with(99)
