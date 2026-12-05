# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lane copies of NVFP4 StridedPtr scale tables (CPU only)."""

import pytest
import torch

from vllm.model_executor.layers.quantization.nvfp4_sm70_moe import _shift_strided_ptrs


@pytest.fixture
def should_do_global_cleanup_after_test() -> bool:
    return False


def test_shift_moves_only_the_pointer_word():
    base, tag, stride = 0x7F00_0000_1000, 1, 320
    entries = torch.tensor(
        [[(base + 4096 * e) | tag, stride] for e in range(4)], dtype=torch.int64
    )
    table = entries.view(torch.uint8).view(-1)
    shifted = _shift_strided_ptrs(table, 0x2000_0000).view(torch.int64).view(-1, 2)
    assert torch.equal(shifted[:, 1], entries[:, 1])
    assert torch.equal(shifted[:, 0] - entries[:, 0], torch.full((4,), 0x2000_0000))
    assert torch.equal(shifted[:, 0] & 0xF, entries[:, 0] & 0xF)
    assert torch.equal(table.view(torch.int64).view(-1, 2), entries)  # source untouched


def test_shift_rejects_misaligned_delta():
    table = torch.zeros(32, dtype=torch.uint8)
    with pytest.raises(AssertionError):
        _shift_strided_ptrs(table, 8)
