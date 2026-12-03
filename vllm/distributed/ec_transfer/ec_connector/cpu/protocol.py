# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-side wire types for the ECCPUConnector.

Two peer-to-peer message types exchanged between consumer and producer over
ZMQ (XferReq, XferAck) plus a peer-compatibility fingerprint
(compute_ec_compatibility_hash) sent on every XferReq so a producer refuses
to serve a mismatched peer.
"""

import enum
import hashlib
import json

import msgspec

# EC handoff protocol version. It is the version factor of
# compute_ec_compatibility_hash for both ECExampleConnector and ECCPUConnector,
# so an encoder and a decoder interoperate exactly when it matches, whatever
# their vLLM versions. Bump it with any change to how the two sides understand
# a published embedding or its handoff: the wire format; the rows' content
# (e.g. how DeepStack levels are concatenated, dtype conversion such as a CPU
# encoder computing in F32 before casting to the declared dtype); the row
# count; the row width or block layout; or the meaning of the placeholder
# metadata and cache keys the encoder reports. Peers reject mismatches.
# 4: encoders report placeholder metadata, and the decoder takes the reported
# mm_hash of a metadata-only item as its cache key.
EC_CONNECTOR_VERSION: int = 4


class XferStatus(enum.IntEnum):
    """Outcome the producer reports for an XferReq."""

    OK = 0
    NACK_MISSING = 1  # producer no longer holds the encoding
    NACK_INCOMPAT = 2  # peer-compatibility hash mismatch
    NACK_VERSION = 3  # connector wire-version mismatch
    NACK_INTERNAL = 4  # producer hit an unexpected error
    NACK_NOT_READY = 5  # announced, but its GPU->mmap save has not landed yet


# The producer expects a retryable condition to clear on its own, so the
# consumer re-requests the read rather than giving up on the encoding.
RETRYABLE_NACKS = frozenset((XferStatus.NACK_NOT_READY,))
# Ordinary outcomes rather than signs of a broken peer.
EXPECTED_NACKS = RETRYABLE_NACKS | {XferStatus.NACK_MISSING}


class XferReq(  # type: ignore[call-arg]
    msgspec.Struct,
    tag="req",
    omit_defaults=True,
):
    """Consumer → Producer: I want to READ mm_hash; pin it and tell me where."""

    mm_hash: str
    compatibility_hash: str
    # Together with mm_hash, this is the key for the producer's grant queue
    # and for the NIXL completion notifications.
    session_id: str = ""
    # Protocol 1 omitted its default version on the wire.
    connector_version: int = 1


class XferAck(  # type: ignore[call-arg]
    msgspec.Struct,
    tag="ack",
    omit_defaults=True,
):
    """Producer → Consumer: response to an XferReq.

    On status == OK: producer has pinned source blocks and returns their
    indices plus fresh NIXL metadata for the consumer to register and READ.
    On any NACK_* the optional fields are empty. NACK_NOT_READY permits another
    attempt. Other NACKs mark the remote encoding unavailable.
    """

    mm_hash: str
    status: XferStatus
    # Consumer's session_id echoed back from XferReq on success.
    session_id: str = ""
    src_block_indices: list[int] = []
    agent_metadata: bytes = b""
    mem_descriptor: bytes = b""


def compute_ec_compatibility_hash(
    connector_version: int,
    model: str,
    dtype: str,
    block_size_bytes: int,
) -> str:
    """Peer-compatibility fingerprint over the four factors that determine
    byte-layout compatibility. Producer NACKs any XferReq whose hash differs;
    ECExampleConnector keeps its files under it.

    The vLLM version is deliberately not a factor (unlike upstream's CPU
    connector), so a decoder can be upgraded alone; EC_CONNECTOR_VERSION
    carries every change the two sides must agree on (see its bump rule).
    """
    factors = json.dumps(
        [connector_version, model, dtype, block_size_bytes],
        separators=(",", ":"),
    )
    return hashlib.sha256(factors.encode("utf-8")).hexdigest()
