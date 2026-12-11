# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reference codec for a compressed QSA index row, not for the raw key ring."""

import torch

QSA_INDEX_KEY_DIM = 128
QSA_INDEX_INT8_ROW_BYTES = QSA_INDEX_KEY_DIM + 4


def encode_qsa_index_int8(keys: torch.Tensor) -> torch.Tensor:
    """Pack each 128-wide key as signed codes followed by one FP32 scale.

    The scale starts at byte 128. A row is 132 bytes and is 4-byte aligned.
    """
    values = keys.float()
    scale = values.abs().amax(dim=-1, keepdim=True) / 127
    scale = torch.where(scale == 0, 1.0, scale)
    codes = (values / scale).round().clamp(-127, 127).to(torch.int8)
    # The size-1 scale dim can carry stride 0, which a dtype view rejects and
    # .contiguous() keeps; copy the scales to a dense 1-D buffer first.
    flat = scale.reshape(-1).clone(memory_format=torch.contiguous_format)
    scale_bytes = flat.view(torch.int8).view(*scale.shape[:-1], 4)
    return torch.cat((codes, scale_bytes), dim=-1)


def dequantize_qsa_index_int8(rows: torch.Tensor) -> torch.Tensor:
    """Restore the scaled keys in FP32."""
    codes = rows[..., :QSA_INDEX_KEY_DIM]
    scale = rows[..., QSA_INDEX_KEY_DIM:].view(torch.float32)
    return codes.float() * scale


def decode_qsa_index_int8(rows: torch.Tensor) -> torch.Tensor:
    """Restore FP16 keys before scoring, with the scale applied in FP32."""
    return dequantize_qsa_index_int8(rows).to(torch.float16)
