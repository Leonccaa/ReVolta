# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routing and math of the fixed-order SM70 prefill HC down projection.

The CUDA kernel needs an SM70 GPU, so a torch reference stands in for it, as
do the Triton SiLU / gate-mix ops that follow. Real admission and phase logic
run. GPU checks: bitwise row stability across M and agreement with the cuBLAS
path (see the single-GPU script that accompanies this change).
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm import _custom_ops as ops
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.models.qwen4_exp.nvidia import sm70_fp16_hc as hc
from vllm.models.qwen4_exp.nvidia.ops import hc as _hc_ops  # noqa: F401  registers ops

pytestmark = pytest.mark.skip_global_cleanup

ROWS = 336


def _silu(p):
    s = p.float() * 0.25
    return (s / (1 + torch.exp(-s))).half()


def _reference(x, w):
    """FP32 sum in two K segments, round to FP16, then 0.25 * SiLU."""
    half = x.shape[1] // 2
    part = [
        x[:, s].float() @ w[:324, s].float().T
        for s in (slice(0, half), slice(half, None))
    ]
    proj = (part[0] + part[1]).half()
    return _silu(proj[:, :320]), proj[:, 320:324]


@pytest.fixture
def env(monkeypatch):
    calls: list[int] = []
    ctx = {"qsa_has_prefill": True}

    def op(lora, inj, x, w, partials):
        assert partials.shape == (2, x.shape[0], 324)
        assert partials.dtype == torch.float32
        calls.append(x.shape[0])
        lo, ij = _reference(x, w)
        lora.copy_(lo)
        inj.copy_(ij)

    monkeypatch.setattr(ops, "supports_sm70_hc_down_sk2", lambda: True)
    monkeypatch.setattr(ops, "sm70_hc_down_sk2_silu_out", op, raising=False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(hc, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        hc, "get_forward_context", lambda: SimpleNamespace(additional_kwargs=ctx)
    )
    # Triton ops after the projection: torch stand-ins.
    monkeypatch.setattr(
        torch.ops.vllm, "qwen4_exp_hc_silu", lambda p, n: _silu(p), raising=False
    )
    monkeypatch.setattr(
        torch.ops.vllm,
        "qwen4_exp_hc_gate_mix",
        lambda x, g, n: x.new_zeros(x.shape[0], x.shape[1] // n),
        raising=False,
    )
    return SimpleNamespace(calls=calls, ctx=ctx)


def _layers(rows=ROWS, flag=True):
    torch.manual_seed(0)
    down = nn.Module()
    down.weight = (torch.randn(rows, 10240) * 0.02).half()
    down.quant_method = UnquantizedLinearMethod()
    down._sm70_hc_down_fixed_order = flag
    up = nn.Module()
    up.weight = (torch.randn(10240, 320) * 0.02).half()
    up.quant_method = UnquantizedLinearMethod()
    return down, up


def _x(m):
    return (torch.randn(m, 10240) * 0.5).half()


def _fused(down, up, x):
    """The fused-HC entry as the model calls it."""
    return hc.maybe_apply_qwen38_sm70_fp16_fused_hc(down, up, x, True)


def test_dual_compile_prefill_reaches_kernel(env, monkeypatch):
    """Dual compile: the fused entry is None at prefill; the prefill route runs."""
    monkeypatch.setenv("VLLM_SM70_QWEN38_DUAL_COMPILE", "1")
    down, up = _layers()
    x = _x(7)
    assert _fused(down, up, x) is None
    lora, inj = hc.maybe_apply_sm70_hc_prefill_down(down, x)
    assert env.calls == [7]
    ref_lora, ref_inj = _reference(x, down.weight)
    torch.testing.assert_close(lora, ref_lora, rtol=0, atol=0)
    torch.testing.assert_close(inj, ref_inj, rtol=0, atol=0)


def test_decode_batch_keeps_cublas(env, monkeypatch):
    """No prefill rows in the batch, or flag off: no fixed-order kernel."""
    monkeypatch.setenv("VLLM_SM70_QWEN38_DUAL_COMPILE", "1")
    down, up = _layers()
    x = _x(6)
    env.ctx["qsa_has_prefill"] = False
    lora, inj = hc.maybe_apply_sm70_hc_prefill_down(down, x)
    assert env.calls == []
    proj = torch.nn.functional.linear(x, down.weight)
    torch.testing.assert_close(inj, proj[:, 320:324], rtol=0, atol=0)
    assert hc.maybe_apply_sm70_hc_prefill_down(_layers(flag=False)[0], x) is None


def test_single_compile_fallback_phase(env):
    """Without dual compile the fused op's M>1 fallback follows the batch phase."""
    down, up = _layers()
    x = _x(5)
    hc._qwen38_sm70_fp16_fused_hc(x, down.weight, up.weight, fixed_order_down=True)
    assert env.calls == [5]
    env.ctx["qsa_has_prefill"] = False
    hc._qwen38_sm70_fp16_fused_hc(x, down.weight, up.weight, fixed_order_down=True)
    assert env.calls == [5]


def test_unsupported_shape_falls_back(env):
    down, _ = _layers(rows=320)
    x = _x(3)
    assert hc.maybe_apply_sm70_hc_prefill_down(down, x) is None
    hc._hc_down_silu_inject(x, down.weight, True)
    assert env.calls == []
