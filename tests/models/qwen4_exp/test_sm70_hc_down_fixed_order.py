# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routing and math of the fixed-order SM70 prefill HC down projection.

The CUDA kernel itself needs an SM70 GPU; here a torch reference stands in for
it. GPU checks: bitwise row stability across M, agreement with the cuBLAS path
(see the single-GPU script that accompanies this change).
"""

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.models.qwen4_exp.nvidia import sm70_fp16_hc as hc
from vllm.models.qwen4_exp.nvidia.ops import hc as _hc_ops  # noqa: F401  registers ops

ROWS = 336


def _reference(x, w):
    """FP32 sum in two K segments, round to FP16, then 0.25 * SiLU."""
    half = x.shape[1] // 2
    part = [
        x[:, s].float() @ w[:324, s].float().T
        for s in (slice(0, half), slice(half, None))
    ]
    proj = (part[0] + part[1]).half()
    scaled = proj[:, :320].float() * 0.25
    lora = (scaled / (1 + torch.exp(-scaled))).half()
    return lora, proj[:, 320:324]


def _fake_op(lora, inj, x, w, partials):
    assert partials.shape == (2, x.shape[0], 324) and partials.dtype == torch.float32
    lo, ij = _reference(x, w)
    lora.copy_(lo)
    inj.copy_(ij)


@pytest.fixture
def routed(monkeypatch):
    calls: list[int] = []

    def op(lora, inj, x, w, partials):
        calls.append(x.shape[0])
        _fake_op(lora, inj, x, w, partials)

    monkeypatch.setattr(hc, "_fixed_order_down_ok", lambda x, w: True)
    monkeypatch.setattr(ops, "sm70_hc_down_sk2_silu_out", op, raising=False)
    return calls


def _inputs(m, rows=ROWS):
    torch.manual_seed(0)
    return (
        (torch.randn(m, 10240) * 0.5).half(),
        (torch.randn(rows, 10240) * 0.02).half(),
        (torch.randn(10240, 320) * 0.02).half(),
    )


@pytest.mark.parametrize("flag", [False, True])
def test_prefill_route_selection(routed, flag):
    x, down, up = _inputs(7)
    block, injection = hc._qwen38_sm70_fp16_fused_hc(x, down, up, fixed_order_down=flag)
    assert routed == ([7] if flag else [])
    assert block.shape == (7, 2560) and injection.shape == (7, 4)
    ref_lora, ref_inj = _reference(x, down)
    if flag:
        torch.testing.assert_close(injection, ref_inj, rtol=0, atol=0)
    else:
        torch.testing.assert_close(
            injection.float(),
            torch.nn.functional.linear(x, down)[:, 320:324].float(),
            rtol=1e-2,
            atol=1e-2,
        )


def test_matches_existing_math(routed):
    x, down, up = _inputs(5)
    block_new, inj_new = hc._qwen38_sm70_fp16_fused_hc(
        x, down, up, fixed_order_down=True
    )
    block_old, inj_old = hc._qwen38_sm70_fp16_fused_hc(x, down, up)
    torch.testing.assert_close(
        block_new.float(), block_old.float(), rtol=2e-2, atol=2e-2
    )
    torch.testing.assert_close(inj_new.float(), inj_old.float(), rtol=2e-2, atol=2e-2)


def test_unsupported_runtime_falls_back():
    x, down, up = _inputs(3)
    assert not hc._fixed_order_down_ok(x, down)  # CPU tensors
    x, bad_down, up = _inputs(3, rows=320)
    assert not hc._fixed_order_down_ok(x, bad_down)
    block, injection = hc._qwen38_sm70_fp16_fused_hc(x, down, up, fixed_order_down=True)
    assert block.shape == (3, 2560) and injection.shape == (3, 4)
