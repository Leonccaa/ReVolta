# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import hashlib
import hmac
import struct
from multiprocessing.shared_memory import SharedMemory

import pytest
import torch

from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.multimodal.rust_shm import RustShmReceiver
from vllm.v1.serial_utils import MsgpackEncoder


def _item(**kwargs):
    return MultiModalKwargsItem(
        {
            k: MultiModalFieldElem(data=v, field=MultiModalBatchedField())
            for k, v in kwargs.items()
        }
    )


def test_supervised_shm_round_trip(monkeypatch):
    # Simulate a writer that has already wrapped once. The LoRA identifier
    # differs from the processor key used to sign this handout.
    key = "content:image"
    secret = bytes(range(32))
    address, item_id = 4112, 42
    signature = hmac.digest(
        secret,
        hashlib.sha256(key.encode()).digest() + struct.pack("<QI", address, item_id),
        "sha256",
    )
    handle = _item(address=address, monotonic_id=item_id, signature=list(signature))
    original = torch.arange(64)
    inline = _item(pixel_values=original)
    (payload,) = MsgpackEncoder(size_threshold=4096).encode(inline)
    segment = SharedMemory(create=True, size=32 + 4096)
    receiver = RustShmReceiver(segment.name)
    try:
        offset = 32 + 16
        assert segment.buf is not None
        segment.buf[:32] = secret
        struct.pack_into("<IIIB", segment.buf, offset, item_id, 13 + len(payload), 0, 1)
        segment.buf[offset + 13 : offset + 13 + len(payload)] = payload
        features = [
            MultiModalFeatureSpec(
                data, "image", "adapter:image", PlaceholderRange(i, 1), mm_hash=key
            )
            for i, data in enumerate([handle, inline, handle])
        ]
        receiver.get_and_update_features(features)
        assert struct.unpack_from("<I", segment.buf, offset + 8) == (2,)
        # A failed first copy still releases both handles, without trying to
        # allocate the second tensor or modifying the intervening inline item.
        from unittest.mock import Mock

        fail = Mock(side_effect=MemoryError("copy failed"))
        monkeypatch.setattr(receiver.decoder, "decode", fail)
        copies = [f.data for f in features]
        features[0].data = features[2].data = handle
        with pytest.raises(MemoryError, match="copy failed"):
            receiver.get_and_update_features(features)
        fail.assert_called_once()
        assert struct.unpack_from("<I", segment.buf, offset + 8) == (4,)
        segment.buf[offset:] = bytes(segment.size - offset)
        assert features[1].data is inline
        for data in copies:
            assert data is not None
            assert torch.equal(data["pixel_values"].data, original)

        features[0].data = handle
        with pytest.raises(ValueError, match="Stale"):
            receiver.get_and_update_features(features)
        features[0].mm_hash = "different"
        with pytest.raises(ValueError, match="signature"):
            receiver.get_and_update_features(features)
        assert struct.unpack_from("<I", segment.buf, offset + 8) == (0,)
    finally:
        if receiver.segment is not None:
            receiver.segment.close()
        else:
            segment.unlink()
        segment.close()
