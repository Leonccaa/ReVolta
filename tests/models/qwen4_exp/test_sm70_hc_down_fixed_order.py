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
from torch._inductor import config as inductor_config
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm import _custom_ops as ops
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.models.qwen4_exp.nvidia import sm70_fp16_hc as hc
from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual
from vllm.models.qwen4_exp.nvidia.ops import hc as _hc_ops  # noqa: F401  registers ops

pytestmark = pytest.mark.skip_global_cleanup

ROWS = 336


def _silu(p):
    s = p.float() * 0.25
    return (s / (1 + torch.exp(-s))).half()


def _reference(x, w, rank=320):
    """FP32 sum in two K segments, round to FP16, then 0.25 * SiLU."""
    half = x.shape[1] // 2
    part = [
        x[:, s].float() @ w[: rank + 4, s].float().T
        for s in (slice(0, half), slice(half, None))
    ]
    proj = (part[0] + part[1]).half()
    return _silu(proj[:, :rank]), proj[:, rank : rank + 4]


@pytest.fixture
def env(monkeypatch):
    calls: list[int] = []
    ctx = {"qsa_has_prefill": True}

    def op(lora, inj, x, w, partials):
        rank = lora.shape[1]
        assert partials.shape == (2, x.shape[0], rank + 4)
        assert partials.dtype == torch.float32
        calls.append(x.shape[0])
        lo, ij = _reference(x, w, rank)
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


def _project(down, up, x):
    """GatedResidual._project with its real wiring, on a minimal self."""
    me = GatedResidual.__new__(GatedResidual)
    torch.nn.Module.__init__(me)
    me.use_combine = True
    me.input_mix_weight_down_block_inject = down
    me.input_mix_weight_up = lambda lora: up.weight.new_zeros(lora.shape[0], 10240)
    me.hc_count = 4
    me.lora_rank = 320
    me.pad_size = 12
    return GatedResidual._project(me, x)


@pytest.mark.skipif(
    torch.cuda.is_available(),
    reason="drives the dispatch with CPU tensors; on a CUDA host the custom "
    "operators register for CUDA only",
)
def test_dual_compile_prefill_reaches_kernel(env, monkeypatch):
    """Dual compile: the fused entry is None; _project reaches the kernel."""
    monkeypatch.setenv("VLLM_SM70_QWEN38_DUAL_COMPILE", "1")
    down, up = _layers()
    x = _x(7)
    assert _fused(down, up, x) is None
    _, inj = _project(down, up, x)
    assert env.calls == [7]
    torch.testing.assert_close(inj, _reference(x, down.weight)[1], rtol=0, atol=0)


@pytest.mark.skipif(
    torch.cuda.is_available(),
    reason="drives the dispatch with CPU tensors; on a CUDA host the custom "
    "operators register for CUDA only",
)
def test_decode_batch_keeps_cublas(env, monkeypatch):
    """No prefill rows in the batch, or flag off: no fixed-order kernel."""
    monkeypatch.setenv("VLLM_SM70_QWEN38_DUAL_COMPILE", "1")
    down, up = _layers()
    x = _x(6)
    env.ctx["qsa_has_prefill"] = False
    lora, inj = hc.maybe_apply_sm70_hc_prefill_down(down, x)
    assert env.calls == []
    # Real output layout matches the fake op declaration.
    assert inj.is_contiguous() and inj.stride() == (4, 1)
    proj = torch.nn.functional.linear(x, down.weight)
    torch.testing.assert_close(inj, proj[:, 320:324], rtol=0, atol=0)
    assert hc.maybe_apply_sm70_hc_prefill_down(_layers(flag=False)[0], x) is None


@pytest.mark.skipif(
    torch.cuda.is_available(),
    reason="drives the dispatch with CPU tensors; on a CUDA host the custom "
    "operators register for CUDA only",
)
def test_qwen4_prefill_down_keeps_rank_and_injection_layout(env):
    down = nn.Module()
    down.weight = (torch.randn(272, 8192) * 0.02).half()
    down.quant_method = UnquantizedLinearMethod()
    down._sm70_hc_down_fixed_order = True
    x = (torch.randn(9, 8192) * 0.5).half()

    lora, injection = hc.maybe_apply_sm70_hc_prefill_down(down, x)
    assert env.calls == [9]
    expected_lora, expected_injection = _reference(x, down.weight, rank=256)
    torch.testing.assert_close(lora, expected_lora, rtol=0, atol=0)
    torch.testing.assert_close(injection, expected_injection, rtol=0, atol=0)
    with FakeTensorMode(allow_non_fake_inputs=True):
        fake_lora, fake_injection = hc.maybe_apply_sm70_hc_prefill_down(down, x)
    assert fake_lora.shape == lora.shape
    assert fake_injection.stride() == injection.stride()


@pytest.mark.parametrize(
    ("rows", "has_prefill", "enabled"),
    [
        (64, True, True),
        (64, False, True),
        (1536, True, True),
        (1535, True, True),
        (1536, False, True),
        (1536, True, False),
    ],
)
def test_qwen4_prefill_project_selects_large_batch_up_gate(
    env, monkeypatch, rows, has_prefill, enabled
):
    monkeypatch.setenv("VLLM_SM70_QWEN38_DUAL_COMPILE", "1")
    monkeypatch.setattr(hc, "LinearBase", nn.Module)
    env.ctx["qsa_has_prefill"] = has_prefill
    down, up = nn.Module(), nn.Module()
    down.quant_method = up.quant_method = UnquantizedLinearMethod()
    down.weight = torch.empty(272, 8192, dtype=torch.float16)
    up.weight = torch.empty(8192, 256, dtype=torch.float16)
    down._sm70_hc_down_fixed_order = enabled
    x = torch.empty(rows, 8192, dtype=torch.float16)
    lora = x.new_empty((rows, 256))
    injection = x.new_empty((rows, 4))
    calls = []

    monkeypatch.setattr(hc, "_sm70_hc_prefill_down", lambda *_: (lora, injection))
    monkeypatch.setattr(
        torch.ops.vllm, "sm70_hc_prefill_project", hc._sm70_hc_prefill_project
    )

    def up_gate(block, actual_x, actual_lora, weight):
        assert actual_x is x and actual_lora is lora and weight is up.weight
        calls.append(block)

    monkeypatch.setattr(
        torch.ops._C, "sm70_hc_prefill_up_gate_mix_out", up_gate, raising=False
    )
    result = _fused(down, up, x)
    if enabled:
        assert result is not None and result[1] is injection
        assert result[0].shape == (rows, 2048)
    else:
        assert result is None
    assert len(calls) == int(rows >= 1536 and has_prefill and enabled)


@pytest.mark.skipif(
    torch.cuda.is_available(),
    reason="drives the dispatch with CPU tensors; on a CUDA host the custom "
    "operators register for CUDA only",
)
@inductor_config.patch(size_asserts=True, alignment_asserts=True)
def test_fallback_under_inductor_size_asserts(env):
    """The fallback output must satisfy Inductor's stride asserts."""
    env.ctx["qsa_has_prefill"] = False
    down, _ = _layers()
    x = _x(6)

    def fn(x):
        lora, inj = hc.maybe_apply_sm70_hc_prefill_down(down, x)
        return lora + 1, inj + 1

    torch._dynamo.reset()
    out = torch.compile(fn, backend="inductor")(x)
    assert out[1].shape == (6, 4)

    down, up = _layers(flag=False)
    x = _x(96)

    def fused(x, down, up):
        block, injection = torch.ops.vllm.qwen38_sm70_fp16_fused_hc(x, down, up)
        return block + 1, injection + 1

    block, injection = torch.compile(fused, backend="inductor", fullgraph=True)(
        x, down.weight, up.weight
    )
    assert block.shape == (96, 2560)
    proj = torch.nn.functional.linear(x, down.weight)
    torch.testing.assert_close(injection, proj[:, 320:324] + 1, rtol=0, atol=0)


@pytest.mark.skipif(
    torch.cuda.is_available(),
    reason="drives the dispatch with CPU tensors; on a CUDA host the custom "
    "operators register for CUDA only",
)
def test_fused_dense_fallback_matches_registered_fake(env):
    down, up = _layers(flag=False)
    x = _x(96)
    op = torch.ops.vllm.qwen38_sm70_fp16_fused_hc

    real = op(x, down.weight, up.weight)
    with FakeTensorMode(allow_non_fake_inputs=True):
        fake = op(x, down.weight, up.weight)
    for actual, declared in zip(real, fake):
        assert actual.shape == declared.shape
        assert actual.dtype == declared.dtype
        assert actual.stride() == declared.stride()
    proj = torch.nn.functional.linear(x, down.weight)
    torch.testing.assert_close(real[1], proj[:, 320:324], rtol=0, atol=0)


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


def test_qwen4_hc4_local_up_gate_cuda():
    from vllm.platforms import current_platform

    if not (
        current_platform.is_cuda()
        and current_platform.is_device_capability(70)
        and hasattr(torch.ops._C, "sm70_hc_prefill_up_gate_mix_out")
    ):
        pytest.skip("Requires the SM70 HC up and gate mix operator")
    # The call site takes this kernel from 1536 rows; every width runs the
    # same path, and this one also checks graph replay.
    rows = 1536
    x = torch.randn(rows, 8192, device="cuda", dtype=torch.float16) * 0.5
    lora = torch.randn(rows, 256, device="cuda", dtype=torch.float16) * 0.1
    up = torch.randn(8192, 256, device="cuda", dtype=torch.float16) * 0.1
    out = x.new_empty((rows, 2048))
    op = torch.ops._C.sm70_hc_prefill_up_gate_mix_out
    op(out, x, lora, up)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op(out, x, lora, up)
    lora.mul_(2)
    graph.replay()

    gate = torch.nn.functional.linear(lora.float(), up.float()).half().float()
    expected = (gate.sigmoid() * x.float()).view(rows, 4, 2048).mean(dim=1)
    torch.testing.assert_close(out.float(), expected, atol=3e-3, rtol=3e-3)
