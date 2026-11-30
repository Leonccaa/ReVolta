# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm import _sm70_ops
from vllm.model_executor.layers.quantization import sm70_mtp_draft_qpn8 as draft
from vllm.model_executor.layers.quantization.sm70_mtp_draft_qpn8 import (
    quantize_channel_int8,
)


@pytest.mark.parametrize(
    ("suffix", "expected_dtype"),
    [("fc_hidden", torch.float8_e4m3fn)]
    + [
        (name, torch.int8)
        for name in (
            "fc",
            "fc_embedding",
            "qkv_proj",
            "o_proj",
            "gate_up_proj",
            "down_proj",
        )
    ],
)
def test_fixed_projection_encoding(monkeypatch, suffix, expected_dtype):
    layer = nn.Module()
    layer.prefix = f"mtp.layers.0.{suffix}"
    layer.weight = nn.Parameter(torch.randn(64, 128).half(), requires_grad=False)
    layer._sm70_mtp_draft_qpn8 = 128
    calls = []

    def prepare(codes, scales):
        calls.append(codes.dtype)
        return codes, scales

    monkeypatch.setattr(_sm70_ops, "fp8_qpn8_prepare_sm70", prepare)
    monkeypatch.setattr(
        draft,
        "current_platform",
        SimpleNamespace(is_device_capability=lambda cap: True),
    )
    assert draft.prepare_mtp_draft_qpn8(layer)
    assert calls == [expected_dtype]
    assert layer.weight.dtype == expected_dtype


def test_channel_int8_reconstruction():
    # Flash-Next TP4 fc shard, including a zero row.
    rng = torch.Generator().manual_seed(17)
    weight = (torch.randn((640, 2560), generator=rng) * 0.02).half()
    weight[0].zero_()

    codes, scales = quantize_channel_int8(weight)
    assert codes.dtype == torch.int8
    assert codes[0].count_nonzero() == 0
    assert codes[1:].abs().amax(dim=1).eq(127).all()
    assert scales[0].item() == 1


def test_int8_weight_larger_than_startup_chunk():
    rng = torch.Generator().manual_seed(18)
    weight = (torch.randn((4096 + 32, 128), generator=rng) * 0.02).half()
    codes, scales = quantize_channel_int8(weight)
    values = weight.float()
    expected_scale = values.abs().amax(dim=1, keepdim=True) / 127
    assert torch.equal(scales, expected_scale)
    assert torch.equal(codes, (values / expected_scale).round().to(torch.int8))
