# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EngineCore reader for the upstream Rust multimodal processor cache."""

import hashlib
import hmac
import struct
from contextlib import suppress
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
        # Every valid handout needs an acknowledgement. On copy failure
        # release the rest of the batch without allocating more tensors.
        pending = (
            (f, f.data, f.mm_hash or f.identifier)
            for f in features
            if f.data is not None and "address" in f.data
        )
        try:
            for feature, item, key in pending:
                feature.data = self._read(item, key)
        except Exception:
            for _, item, key in pending:
                with suppress(ValueError):
                    self._read(item, key, discard=True)
            raise
        return features

    def _read(
        self, item: MultiModalKwargsItem, key: str, *, discard: bool = False
    ) -> MultiModalKwargsItem | None:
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
        try:
            if discard:
                return None
            if buf[marker] != 1:
                raise ValueError("Unknown multimodal SHM object format")
            # The decoder copies inline tensors before the writer can reuse the slot.
            with buf[marker + 1 : start + size] as payload:
                return self.decoder.decode([payload])
        finally:
            (reads,) = _READS.unpack_from(buf, flag)
            _READS.pack_into(buf, flag, reads + 1)
