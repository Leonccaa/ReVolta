# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.models.hy_v4_flash.sm70.capture import SelectionCapture

pytestmark = pytest.mark.skip_global_cleanup


def _rows(n, width=4):
    return torch.arange(n * width, dtype=torch.int32).view(n, width)


def test_keeps_last_rows_of_each_request_for_paired_layers():
    cap = SelectionCapture((33, 41), max_reqs=3, rows_per_req=3, width=4, device="cpu")
    indices = _rows(8)
    counts = torch.arange(1, 9, dtype=torch.int32)
    # Request 0 verifies rows 0..3, request 1 is a one-token prefill tail (row 4),
    # request 2 has rows 5..7.
    qsl = torch.tensor([0, 4, 5, 8])
    cap.record(41, indices, counts, qsl)
    assert torch.equal(cap.slots[1, 0], indices[1:4])
    assert cap.counts[1, 0].tolist() == [2, 3, 4]
    # Only the last row exists for request 1.
    assert cap.counts[1, 1].tolist() == [0, 0, 5]
    assert torch.equal(cap.slots[1, 1, 2], indices[4])
    assert cap.counts[1, 2].tolist() == [6, 7, 8]
    assert cap.counts[0].sum() == 0


def test_padded_requests_record_nothing():
    cap = SelectionCapture((33,), max_reqs=2, rows_per_req=2, width=4, device="cpu")
    cap.record(
        33, _rows(3), torch.full((3,), 4, dtype=torch.int32), torch.tensor([0, 3, 3])
    )
    assert cap.counts[0, 0].tolist() == [4, 4] and cap.counts[0, 1].tolist() == [0, 0]
