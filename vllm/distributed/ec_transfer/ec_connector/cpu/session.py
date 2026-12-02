# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Session objects for the ECCPUConnector.

Layer hierarchy:  connector → session → transport (connection)

Two long-lived sessions:

  ProducerSession — owns ZmqServerTransport. The connector calls poll_step()
      once per engine step, which drains the transport without blocking and
      feeds the raw bytes to poll(). poll() decodes XferReqs, grants or NACKs
      them, pins source blocks, sends XferAck replies, drains NIXL completion
      notifications.

  ConsumerSession — owns one ZmqClientConnection and the NIXL agent
      registration for that peer. The connector calls poll(messages)
      once per engine step with the raw bytes collected for this peer.
      poll() decodes XferAcks, dispatches them to ConsumerXfer objects,
      and advances all active xfer state machines.

Internal data classes:

  ConsumerXfer — state machine for one NIXL READ, keyed by mm_hash.
"""

import enum
import logging
import uuid
from dataclasses import dataclass
from typing import Any

import msgspec

from vllm.distributed.ec_transfer.ec_connector.cpu.control.zmq import (
    ZmqClientConnection,
    ZmqClientTransport,
    ZmqServerTransport,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.data.base import (
    DataTransport,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.protocol import (
    EC_CONNECTOR_VERSION,
    EXPECTED_NACKS,
    RETRYABLE_NACKS,
    XferAck,
    XferReq,
    XferStatus,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.scheduler.embedding_cache import (
    EmbeddingCache,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.utils import PeerAddr
from vllm.logger import init_logger

logger = init_logger(__name__)


class XferState(enum.Enum):
    """Lifecycle states of a single ConsumerXfer."""

    WAITING_ACK = "waiting_ack"  # XferReq sent, awaiting XferAck
    READING = "reading"  # NIXL READ in flight
    DONE = "done"  # READ completed; promote to local cache


@dataclass
class ConsumerXfer:
    """State machine for one NIXL READ on the consumer side.

    transfer_handle is the in-flight NIXL handle returned by post_read() —
    used for check_xfer_state() / release_xfer_handle(). The dlist handle
    for the remote peer lives inside DataTransport, not here.
    """

    mm_hash: str
    block_indices: list[int]
    data: DataTransport
    consumer_session_id: str  # session identity; combined with mm_hash for notif_msg

    transfer_handle: Any | None = None

    def handle_ack(self, ack: XferAck, agent_name: str) -> None:
        """Issue the NIXL READ after the producer grants it."""
        notif_msg = f"{self.consumer_session_id}:{self.mm_hash}".encode()
        self.transfer_handle = self.data.post_read(
            self.block_indices,
            agent_name,
            ack.src_block_indices,
            notif_msg=notif_msg,
        )
        logger.debug(
            "EC consumer: NIXL READ posted mm_hash=%s agent=%s local_blocks=%d "
            "remote_blocks=%d",
            self.mm_hash,
            agent_name,
            len(self.block_indices),
            len(ack.src_block_indices),
        )

    def poll(self) -> XferState:
        if self.transfer_handle is None:
            return XferState.WAITING_ACK
        state = self.data.check_xfer_state(self.transfer_handle)
        if state == "PROC":
            return XferState.READING
        if state != "DONE":
            raise RuntimeError(f"EC NIXL READ failed for {self.mm_hash}: {state}")
        self.release()
        logger.debug("EC consumer: NIXL READ completed mm_hash=%s", self.mm_hash)
        return XferState.DONE

    def release(self) -> None:
        """Release the transfer handle after completion or at shutdown."""
        if self.transfer_handle is not None:
            self.data.release_xfer_handle(self.transfer_handle)
            self.transfer_handle = None


# ── ProducerSession ───────────────────────────────────────────────────────────


class ProducerSession:
    """Long-lived producer session. Owns ZmqServerTransport.

    poll_step() runs once per engine step: drains the transport without
    blocking, decodes XferReqs, grants or NACKs each one, drains NIXL completion
    notifications.
    """

    def __init__(
        self,
        transport: ZmqServerTransport,
        data: DataTransport,
        cache: EmbeddingCache,
        compat_hash: str,
    ) -> None:
        self._transport = transport
        self._data = data
        self._cache = cache  # EmbeddingCache — single block owner
        self._compat_hash = compat_hash

        # Key: "{consumer_session_id}:{mm_hash}" — matches the NIXL notif_msg exactly,
        # so completion notification lookup is a direct dict pop with no parsing.
        self._active_xfers: dict[bytes, str] = {}

        self._req_decoder = msgspec.msgpack.Decoder(XferReq)
        self._req_encoder = msgspec.msgpack.Encoder()

    def close(self) -> None:
        for mm_hash in self._active_xfers.values():
            self._cache.unpin(mm_hash)
        self._active_xfers.clear()
        self._transport.close()

    def poll_step(self) -> None:
        """Drain the transport without blocking and process what arrived."""
        self.poll(self._transport.poll())

    def poll(self, messages: list[tuple[bytes, bytes]]) -> None:
        """Drain completions, then handle inbound (identity, payload) pairs."""
        self._drain_notifs()
        for identity, payload in messages:
            req = self._req_decoder.decode(payload)
            ack = self._grant_or_nack(req)
            self._transport.send(identity, self._req_encoder.encode(ack))

    def _grant_or_nack(self, req: XferReq) -> XferAck:
        if req.connector_version != EC_CONNECTOR_VERSION:
            logger.warning(
                "EC Connector: incompatible version for mm_hash=%s", req.mm_hash
            )
            return XferAck(mm_hash=req.mm_hash, status=XferStatus.NACK_VERSION)
        if req.compatibility_hash != self._compat_hash:
            logger.warning(
                "EC Connector: incompatible compat hash for mm_hash=%s", req.mm_hash
            )
            return XferAck(mm_hash=req.mm_hash, status=XferStatus.NACK_INCOMPAT)
        entry = self._cache.pin_if_ready(req.mm_hash)
        if entry is None or not entry.ready:
            status = (
                XferStatus.NACK_MISSING if entry is None else XferStatus.NACK_NOT_READY
            )
            logger.log(
                logging.INFO if status in EXPECTED_NACKS else logging.WARNING,
                "EC Connector: mm_hash=%s not serveable in local cache (%s); NACKing",
                req.mm_hash,
                status.name,
            )
            return XferAck(mm_hash=req.mm_hash, status=status)
        block_indices = list(entry.block_ids)
        key = f"{req.session_id}:{req.mm_hash}".encode()
        if key in self._active_xfers:
            # A reconnect can re-send a request whose grant was already pinned.
            self._cache.unpin(req.mm_hash)
        self._active_xfers[key] = req.mm_hash
        logger.debug(
            "EC producer: serving NIXL READ request mm_hash=%s key=%s blocks=%d",
            req.mm_hash,
            key,
            len(block_indices),
        )
        return XferAck(
            mm_hash=req.mm_hash,
            status=XferStatus.OK,
            session_id=req.session_id,  # echo consumer's session_id back
            src_block_indices=block_indices,
            agent_metadata=self._data.get_agent_metadata(),
            mem_descriptor=self._data.get_mem_descriptor(),
        )

    def _drain_notifs(self) -> None:
        for msgs in self._data.get_new_notifs().values():
            for key in msgs:
                mm_hash = self._active_xfers.pop(key, None)
                if mm_hash is not None:
                    self._cache.unpin(mm_hash)
                    logger.debug("EC producer: NIXL READ completed mm_hash=%s", mm_hash)


# ── ConsumerSession ───────────────────────────────────────────────────────────


@dataclass
class ConsumerSessionResults:
    """Results from ConsumerSession.take_results()."""

    completed: set[str]  # promote to local cache
    tombstoned: set[str]  # free blocks + prevent retry this step
    retryable: set[str]  # save not ready or disconnected before ACK


class ConsumerSession:
    """Long-lived per-producer session on the consumer side.

    Owns the ZMQ DEALER connection and the NIXL agent registration for one
    producer peer. The connector calls poll(messages) once per engine
    step with the raw bytes collected from this peer's DEALER socket.

    poll() decodes XferAcks, dispatches them to the right ConsumerXfer,
    advances all active reads.
    Results accumulate in internal sets; call take_results() to collect them.
    """

    def __init__(
        self,
        addr: PeerAddr,
        zmq_conn: ZmqClientConnection,
        transport: ZmqClientTransport,
        data: DataTransport,
        compat_hash: str,
    ) -> None:
        self._addr = addr
        self._zmq = zmq_conn
        self._transport = transport
        self._data = data
        self._compat_hash = compat_hash
        self._session_id = str(
            uuid.uuid4()
        )  # stable identity for (session_id:mm_hash) keys

        self._nixl_agent_name: str | None = None
        self._nixl_metadata_bytes: bytes | None = None

        self._xfers: dict[str, ConsumerXfer] = {}  # mm_hash → xfer

        self._completed: set[str] = set()
        self._tombstoned: set[str] = set()
        self._retryable: set[str] = set()

        self._encoder = msgspec.msgpack.Encoder()
        self._decoder = msgspec.msgpack.Decoder(XferAck)

    def start_xfer(self, mm_hash: str, block_indices: list[int]) -> None:
        """Create a ConsumerXfer and send the XferReq over the connection."""
        xfer = ConsumerXfer(
            mm_hash=mm_hash,
            block_indices=block_indices,
            data=self._data,
            consumer_session_id=self._session_id,
        )
        self._zmq.send(
            self._encoder.encode(
                XferReq(
                    mm_hash=mm_hash,
                    compatibility_hash=self._compat_hash,
                    session_id=self._session_id,
                )
            )
        )
        self._xfers[mm_hash] = xfer
        logger.debug(
            "EC Connector: XferReq sent mm_hash=%s to %s:%d",
            mm_hash,
            self._addr[0],
            self._addr[1],
        )

    def poll(self, messages: list[bytes]) -> None:
        """Apply inbound ACKs and advance reads without blocking."""
        for raw in messages:
            self._dispatch_ack(self._decoder.decode(raw))

        for mm_hash, xfer in list(self._xfers.items()):
            if xfer.poll() == XferState.DONE:
                self._completed.add(mm_hash)
                del self._xfers[mm_hash]

    def _dispatch_ack(self, ack: XferAck) -> None:
        xfer = self._xfers.get(ack.mm_hash)
        if xfer is None or xfer.transfer_handle is not None:
            return  # unknown mm_hash or duplicate ack

        if ack.status != XferStatus.OK:
            logger.log(
                logging.INFO if ack.status in EXPECTED_NACKS else logging.WARNING,
                "EC Connector: NACK %s from %s:%d for mm_hash=%s",
                ack.status.name,
                self._addr[0],
                self._addr[1],
                ack.mm_hash,
            )
            del self._xfers[ack.mm_hash]
            # The producer announced this encoding and its save is still in
            # flight, so another attempt on a later step can be granted. Every
            # other NACK is terminal for this mm_hash.
            if ack.status in RETRYABLE_NACKS:
                self._retryable.add(ack.mm_hash)
            else:
                self._tombstoned.add(ack.mm_hash)
            return

        agent_name = self._ensure_registered(ack.agent_metadata, ack.mem_descriptor)
        xfer.handle_ack(ack, agent_name)

    def _ensure_registered(self, metadata: bytes, mem_descriptor: bytes) -> str:
        """Register or re-register the peer in DataTransport. Returns agent_name."""
        if self._nixl_agent_name is not None and self._nixl_metadata_bytes == metadata:
            return self._nixl_agent_name
        if self._nixl_agent_name is not None:
            logger.info(
                "EC Connector: producer %s:%d restarted; re-registering",
                self._addr[0],
                self._addr[1],
            )
            self._data.remove_remote_peer(self._nixl_agent_name)
        agent_name = self._data.add_remote_peer(metadata, mem_descriptor)
        self._nixl_agent_name = agent_name
        self._nixl_metadata_bytes = metadata
        logger.debug(
            "EC Connector: registered peer %s:%d agent=%s",
            self._addr[0],
            self._addr[1],
            agent_name,
        )
        return agent_name

    def on_peer_down(self) -> None:
        """Reissue unanswered grants on reconnect. In-flight reads stay pinned."""
        for mm_hash, xfer in list(self._xfers.items()):
            if xfer.transfer_handle is None:
                self._retryable.add(mm_hash)
                del self._xfers[mm_hash]

    def take_results(self) -> ConsumerSessionResults:
        """Return and clear all accumulated results since the last call."""
        results = ConsumerSessionResults(
            completed=self._completed,
            tombstoned=self._tombstoned,
            retryable=self._retryable,
        )
        self._completed = set()
        self._tombstoned = set()
        self._retryable = set()
        return results

    def close(self) -> None:
        """Release all transfer handles, deregister NIXL peer, close connection.

        Connection teardown is routed through the transport so the pooled
        connection is dropped in lock-step with the session — a session and its
        DEALER connection have a 1:1 lifecycle, so a later connect() to the same
        peer builds a fresh socket instead of handing back this dead one.
        """
        for xfer in self._xfers.values():
            xfer.release()
        self._xfers.clear()
        if self._nixl_agent_name is not None:
            self._data.remove_remote_peer(self._nixl_agent_name)
        self._transport.remove(self._addr)
