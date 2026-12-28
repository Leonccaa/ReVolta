# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EngineCore reader for the upstream Rust multimodal processor cache."""

import hashlib
import hmac
import struct
from multiprocessing.shared_memory import SharedMemory
from typing import cast

from vllm.multimodal.inputs import MultiModalFeatureSpec, MultiModalKwargsItem

# vllm-shm-object-storage: a signing key followed by a ring of
# [monotonic id, chunk size, reader count, format marker, msgpack body].
_SECRET_SIZE = 32
_HEADER = struct.Struct("<II")
_READS = struct.Struct("<I")


class RustShmReceiver:
    """The input thread consumes every handout, even for skipped encoder work."""

    def __init__(self, name: str):
        from vllm.v1.serial_utils import MsgpackDecoder

        self.name = name
        self.segment: SharedMemory | None = None
        self.decoder = MsgpackDecoder(MultiModalKwargsItem, share_mem=False)

    def clear_cache(self) -> None:
        """The Rust writer owns eviction and reset. The mapping stays valid."""

    def get_and_update_features(
        self, features: list[MultiModalFeatureSpec]
    ) -> list[MultiModalFeatureSpec]:
        for feature in features:
            item = feature.data
            if item is not None and "address" in item:
                feature.data = self._read(item, feature.mm_hash or feature.identifier)
        return features

    def _read(self, item: MultiModalKwargsItem, key: str) -> MultiModalKwargsItem:
        # The supervisor starts the two processes concurrently. A handout
        # guarantees that the writer has created and initialized the segment.
        if self.segment is None:
            self.segment = SharedMemory(name=self.name)
            self.segment.unlink()

        buf = self.segment.buf
        assert buf is not None
        address = cast(int, item["address"].data)
        item_id = cast(int, item["monotonic_id"].data)
        signature = cast(list[int], item["signature"].data)
        payload = hashlib.sha256(key.encode()).digest() + struct.pack(
            "<QI", address, item_id
        )
        expected = hmac.digest(bytes(buf[:_SECRET_SIZE]), payload, "sha256")
        if not hmac.compare_digest(expected, bytes(signature)):
            raise ValueError("Invalid SHM handle signature for cache key.")

        start = _SECRET_SIZE + address % (len(buf) - _SECRET_SIZE)
        current_id, size = _HEADER.unpack_from(buf, start)
        if current_id != item_id:
            raise ValueError("Stale multimodal SHM handle")
        flag = start + _HEADER.size
        marker = flag + _READS.size
        if buf[marker] != 1:
            raise ValueError("Unknown multimodal SHM object format")
        # The decoder copies inline tensors before the writer can reuse the slot.
        result = self.decoder.decode([buf[marker + 1 : start + size]])
        (reads,) = _READS.unpack_from(buf, flag)
        _READS.pack_into(buf, flag, reads + 1)
        return result
