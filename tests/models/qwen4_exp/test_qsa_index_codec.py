# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.models.qwen4_exp.common.qsa_index_codec import (
    QSA_INDEX_INT8_ROW_BYTES,
    QSA_INDEX_KEY_DIM,
    decode_qsa_index_int8,
    encode_qsa_index_int8,
)


def test_qsa_index_int8_row_layout_and_rounding():
    keys = torch.zeros((2, QSA_INDEX_KEY_DIM), dtype=torch.float16)
    keys[0, :7] = torch.tensor([127, -127, 0.5, -0.5, 1.5, -1.5, 2.5])
    keys[1, 0] = -0.0

    rows = encode_qsa_index_int8(keys)
    assert rows.dtype == torch.int8
    assert rows.shape == (2, QSA_INDEX_INT8_ROW_BYTES)
    assert rows.stride() == (132, 1)
    expected = torch.zeros_like(keys, dtype=torch.int8)
    expected[0, :7] = torch.tensor([127, -127, 0, 0, 2, -2, 2])
    assert torch.equal(rows[:, :128], expected)
    assert rows[0, 128:].view(torch.float32).item() == 1.0
    decoded = decode_qsa_index_int8(rows)
    assert decoded.dtype == keys.dtype
    assert torch.equal(decoded, expected.to(keys.dtype))


def test_qsa_index_int8_rounds_back_to_fp16():
    keys = torch.zeros((2, QSA_INDEX_KEY_DIM), dtype=torch.float16)
    keys[0, :3] = torch.tensor([1.0, -0.125, 0.75])
    keys[1, :3] = torch.tensor([-2.5, -0.375, 0.625])
    scales = torch.tensor([[1.0], [2.5]], dtype=torch.float32) / 127
    expected = ((keys.float() / scales).round() * scales).to(keys.dtype)

    rows = encode_qsa_index_int8(keys)
    assert torch.equal(rows[:, 128:].view(torch.float32), scales)
    torch.testing.assert_close(decode_qsa_index_int8(rows), expected, rtol=0, atol=0)
    rows[1, 1] += 1
    assert not torch.equal(decode_qsa_index_int8(rows), expected)
