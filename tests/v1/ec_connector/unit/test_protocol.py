# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import hashlib

import msgspec

from vllm.distributed.ec_transfer.ec_connector.cpu.protocol import (
    EC_CONNECTOR_VERSION,
    XferAck,
    XferReq,
    XferStatus,
    compute_ec_compatibility_hash,
)


def test_xferreq_roundtrip():
    req = XferReq(
        mm_hash="h1",
        compatibility_hash="c1",
        session_id="s1",
        connector_version=EC_CONNECTOR_VERSION,
    )
    data = msgspec.msgpack.encode(req)
    assert msgspec.msgpack.decode(data)["connector_version"] == 4
    out = msgspec.msgpack.decode(data, type=XferReq)
    assert out.mm_hash == "h1"
    assert out.compatibility_hash == "c1"
    assert out.connector_version == EC_CONNECTOR_VERSION


def test_xferack_roundtrip_ok():
    ack = XferAck(
        mm_hash="h1",
        status=XferStatus.OK,
        src_block_indices=[1, 2],
        agent_metadata=b"meta",
        mem_descriptor=b"desc",
    )
    out = msgspec.msgpack.decode(msgspec.msgpack.encode(ack), type=XferAck)
    assert out.status == XferStatus.OK
    assert out.src_block_indices == [1, 2]


def test_compat_hash_deterministic_and_sensitive():
    a = compute_ec_compatibility_hash(4, "m", "float16", 64)
    b = compute_ec_compatibility_hash(4, "m", "float16", 64)
    assert a == b
    for other in (
        compute_ec_compatibility_hash(5, "m", "float16", 64),
        compute_ec_compatibility_hash(4, "n", "float16", 64),
        compute_ec_compatibility_hash(4, "m", "bfloat16", 64),
        compute_ec_compatibility_hash(4, "m", "float16", 128),
    ):
        assert a != other


def test_compat_hash_anchor():
    """Anchor: a change to the handoff protocol or to the fingerprint's
    factors must update this test, and bump EC_CONNECTOR_VERSION per the rule
    on the constant."""
    assert EC_CONNECTOR_VERSION == 4
    assert compute_ec_compatibility_hash(4, "m", "float16", 64) == (
        hashlib.sha256(b'[4,"m","float16",64]').hexdigest()
    )
