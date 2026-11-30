# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm import _sm70_ops
from vllm.model_executor.layers.quantization.sm70_mtp_draft_qpn8 import (
    prepare_mtp_draft_qpn8_weight,
    quantize_channel_int8,
)


@pytest.mark.parametrize(
    ("outliers", "expected_dtype"),
    [(True, torch.float8_e4m3fn), (False, torch.int8)],
    ids=["outlier", "normal"],
)
def test_prepare_uses_smaller_reconstruction_error(
    monkeypatch, outliers, expected_dtype
):
    rng = torch.Generator().manual_seed(17)
    weight = (torch.randn((64, 2560), generator=rng) * 0.02).half()
    if outliers:
        weight[:, 0] = 10

    calls = []

    def prepare(codes, scales):
        assert codes.is_contiguous() and scales.is_contiguous()
        assert scales.shape == (len(weight), 1) and scales.dtype == torch.float32
        calls.append(codes.dtype)
        return codes, scales

    monkeypatch.setattr(_sm70_ops, "fp8_qpn8_prepare_sm70", prepare)
    prepare_mtp_draft_qpn8_weight(weight)
    assert calls == [expected_dtype]


def test_channel_int8_reconstruction():
    # Flash-Next TP4 fc shard; compare with the FP8 kernel's 256x stored scale.
    rng = torch.Generator().manual_seed(17)
    weight = (torch.randn((640, 2560), generator=rng) * 0.02).half()
    weight[0].zero_()

    codes, scales = quantize_channel_int8(weight)
    assert codes.dtype == torch.int8
    assert codes[0].count_nonzero() == 0
    assert codes[1:].abs().amax(dim=1).eq(127).all()
    rebuilt = codes.half() * scales.half()
    torch.testing.assert_close(rebuilt[0], weight[0], rtol=0, atol=0)
    values = weight.float()
    fp8_scale = values.abs().amax(dim=1, keepdim=True) / 448
    fp8_scale[0] = 1
    fp8 = (values / fp8_scale).to(torch.float8_e4m3fn)
    fp8_rebuilt = (fp8.float() / 256).half() * (fp8_scale * 256).half()
    assert (rebuilt.float() - values).norm() < (fp8_rebuilt.float() - values).norm()

    # One changed byte must be detected by the exact dequant comparison.
    changed = codes.clone()
    changed[1, 0] ^= 1
    with pytest.raises(AssertionError):
        torch.testing.assert_close(
            changed.half() * scales.half(), rebuilt, rtol=0, atol=0
        )


def test_int8_weight_larger_than_startup_chunk():
    rng = torch.Generator().manual_seed(18)
    weight = (torch.randn((4096 + 32, 128), generator=rng) * 0.02).half()
    codes, scales = quantize_channel_int8(weight)
    values = weight.float()
    expected_scale = values.abs().amax(dim=1, keepdim=True) / 127
    assert torch.equal(scales, expected_scale)
    assert torch.equal(codes, (values / expected_scale).round().to(torch.int8))


@pytest.mark.parametrize(
    ("dtype", "block", "packed_dtype"),
    [
        (torch.int8, False, torch.int8),
        (torch.float8_e4m3fn, False, torch.uint8),
        (torch.float8_e4m3fn, True, torch.uint8),
    ],
)
def test_qpn8_prepare_fake_metadata(dtype, block, packed_dtype):
    with FakeTensorMode():
        weight = torch.empty((128, 256), dtype=dtype)
        scales = torch.empty((1, 2) if block else (128, 1))
        codes, packed_scales = _sm70_ops._fp8_qpn8_prepare_sm70_fake(weight, scales)
    assert codes.shape == (256, 128) and codes.dtype == packed_dtype
    assert packed_scales.shape == ((2, 4) if block else (1, 128))
    assert packed_scales.dtype == torch.float16
