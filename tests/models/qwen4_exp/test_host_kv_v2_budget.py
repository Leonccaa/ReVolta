# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Storage accounting for aliased device tensors."""

import pytest
import torch

from vllm.v1.kv_offload.host.device.history import (
    HostHistoryStore,
    tensor_storage_bytes,
)

pytestmark = pytest.mark.cpu_test


def test_storage_bill_walks_layer_lists_and_counts_backing_once():
    raw = torch.empty(128, dtype=torch.uint8)
    other = torch.empty(33, dtype=torch.int32)
    bill = tensor_storage_bytes(
        {
            "hot": [raw[16:32], raw[64:80], other[:2]],
            "views": {"same": other[4:]},
            "scalar": 42,
        }
    )
    assert bill == {"hot": 128 + 33 * 4, "views": 0}
    store = object.__new__(HostHistoryStore)
    store.hot = [raw[16:32], other[:2]]
    store.alias = {"again": raw[32:]}
    store.host = raw
    store.host_device = raw
    store.ready = raw
    assert store.fixed_device_memory_bytes() == {"hot": 260, "alias": 0}
