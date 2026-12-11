# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDN batch input: same half boundaries and unchanged M1/prefill fallback."""

import pytest
import torch

import vllm.envs as envs
from vllm.models.qwen4_exp.nvidia.sm70_fp16_gemv import (
    Qwen38SM70FP16LinearMethod,
    _can_use_packed_gdn_input,
    _pack_gdn_input_weight,
    _qwen38_sm70_fp16_gdn_input,
    _qwen38_sm70_fp16_gdn_input_fake,
)


@pytest.fixture(autouse=True)
def full_precision_reductions():
    backend = torch.backends.cuda.matmul
    names = (
        "allow_fp16_reduced_precision_reduction",
        "allow_bf16_reduced_precision_reduction",
        "allow_fp16_accumulation",
    )
    previous = [getattr(backend, name) for name in names]
    for name in names:
        setattr(backend, name, False)
    envs.disable_envs_cache()
    yield
    for name, value in zip(names, previous):
        setattr(backend, name, value)
    envs.disable_envs_cache()


@pytest.mark.parametrize(
    "name", ("VLLM_SM70_QWEN38_BATCH_FASTPATH", "VLLM_SM70_QWEN38_GDN_INPUT_BATCH")
)
def test_default_on_and_explicit_disable(monkeypatch, name):
    monkeypatch.delenv(name, raising=False)
    assert getattr(envs, name)
    monkeypatch.setenv(name, "0")
    assert not getattr(envs, name)


@pytest.mark.parametrize("n", (24, 4096))
def test_packing_preserves_half_bits(n):
    raw = torch.randint(-(2**15), 2**15, (n, 2560), dtype=torch.int16)
    packed = _pack_gdn_input_weight(raw.view(torch.float16))
    restored = packed.permute(0, 3, 1, 2, 4).contiguous().view(-1, 2560)
    assert torch.equal(restored[:n].view(torch.int16), raw)
    if n == 24:
        assert not torch.count_nonzero(restored[n:].view(torch.int16))


def test_bad_pack_shape_rejected():
    with pytest.raises(ValueError):
        _pack_gdn_input_weight(torch.empty(25, 2560, dtype=torch.float16))
    with pytest.raises(ValueError):
        _pack_gdn_input_weight(torch.empty(24, 2560))


def test_cpu_and_missing_pack_rejected(monkeypatch):
    monkeypatch.setenv("VLLM_SM70_QWEN38_BATCH_FASTPATH", "1")
    assert not _can_use_packed_gdn_input(torch.empty(8, 2560), None, None)


@pytest.mark.parametrize("m", (1, 2, 5, 10, 16, 17, 8192))
def test_fake_shapes(m):
    x = torch.empty(m, 2560, device="meta", dtype=torch.float16)
    outputs = _qwen38_sm70_fp16_gdn_input_fake(x, x, x, x, x)
    assert [tuple(o.shape) for o in outputs] == [(m, n) for n in (2560, 1536, 12, 12)]


@pytest.mark.parametrize("enabled", (False, True))
def test_skinny_k4_reaches_row_major(monkeypatch, enabled):
    from vllm.models.qwen4_exp.nvidia import sm70_fp16_gemv as gemv

    x = torch.empty(4, 2560)
    outputs = tuple(x.new_empty((4, n)) for n in (2560, 1536, 12, 12))

    def rowmajor(_, _qkvz, _ba, *, use_k4):
        assert use_k4 is enabled
        return outputs

    monkeypatch.setenv("VLLM_SM70_QWEN38_GDN_NO_PACK", "1")
    monkeypatch.setattr(gemv, "gdn_input_rowmajor", rowmajor)
    assert gemv._qwen38_sm70_fp16_gdn_input(x, x, x, use_skinny_k4=enabled) is outputs


@pytest.fixture(scope="module")
def cuda_weights():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("SM70 required")
    if not hasattr(torch.ops._C, "qwen38_gdn_input_batch_sm70_out"):
        pytest.fail("Rebuild native SM70 op before running GPU tests")
    torch.manual_seed(20926)
    q = torch.randn(4096, 2560, device="cuda", dtype=torch.float16) * 0.02
    b = torch.randn(24, 2560, device="cuda", dtype=torch.float16) * 0.02
    return q, b, _pack_gdn_input_weight(q), _pack_gdn_input_weight(b)


@pytest.mark.parametrize(
    "rows,tp", [(m, 4) for m in (17, 24, 32, 48, 64)] + [(5, 2), (48, 2)]
)
def test_qwen4_wide_gdn_input_matches_linear(rows, tp):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("SM70 required")
    from vllm import _custom_ops

    x = torch.randn(rows, 2048, device="cuda", dtype=torch.float16)
    qkv_cols, z_cols, heads = 8192 // tp, 4096 // tp, 32 // tp
    q = torch.randn(qkv_cols + z_cols, 2048, device="cuda", dtype=torch.float16) * 0.02
    ba = torch.randn(2 * heads, 2048, device="cuda", dtype=torch.float16) * 0.02
    packed_q, packed_ba = _pack_gdn_input_weight(q), _pack_gdn_input_weight(ba)
    # The forward pass reaches this kernel only through the admission check.
    assert _can_use_packed_gdn_input(x, packed_q, packed_ba, 64)
    outputs = tuple(
        torch.empty(rows, width, device="cuda", dtype=torch.float16)
        for width in (qkv_cols, z_cols, heads, heads)
    )
    _custom_ops.qwen4_gdn_input_splitk4_sm70_out(*outputs, x, packed_q, packed_ba)
    qz = torch.nn.functional.linear(x, q)
    ba_out = torch.nn.functional.linear(x, ba)
    for actual, expected in zip(
        outputs, (*qz.split((qkv_cols, z_cols), -1), *ba_out.chunk(2, -1))
    ):
        torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("m", range(2, 17))
@pytest.mark.parametrize("row_major", (False, True))
def test_dynamic_graph_bitwise(cuda_weights, monkeypatch, m, row_major):
    monkeypatch.setenv("VLLM_SM70_QWEN38_BATCH_FASTPATH", "1")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    q, b, pq, pb = cuda_weights
    x = torch.randn(m, 2560, device="cuda", dtype=torch.float16)
    expected = _qwen38_sm70_fp16_gdn_input(x, q, b)
    _qwen38_sm70_fp16_gdn_input(x, q, b, pq, pb)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        if row_major:
            actual = tuple(x.new_empty((m, n)) for n in (2560, 1536, 12, 12))
            torch.ops._C.qwen38_gdn_input_batch_sm70_out(*actual, x, q, b)
        else:
            actual = torch.ops.vllm.qwen38_sm70_fp16_gdn_input(x, q, b, pq, pb)
    for scale in (0.0, 0.001, 0.1, 1.0, 3.0):
        x.normal_(0, scale)
        for output in actual:
            output.fill_(float("nan"))
        graph.replay()
        expected = _qwen38_sm70_fp16_gdn_input(x, q, b)
        for a, e in zip(actual, expected):
            assert torch.equal(a.view(torch.int16), e.view(torch.int16))


@pytest.mark.parametrize("m", (1, 17))
def test_unsupported_batch_falls_back(cuda_weights, monkeypatch, m):
    monkeypatch.setenv("VLLM_SM70_QWEN38_BATCH_FASTPATH", "1")
    q, b, pq, pb = cuda_weights
    x = torch.randn(m, 2560, device="cuda", dtype=torch.float16)
    assert not _can_use_packed_gdn_input(x, pq, pb)
    for actual, expected in zip(
        _qwen38_sm70_fp16_gdn_input(x, q, b, pq, pb),
        _qwen38_sm70_fp16_gdn_input(x, q, b),
    ):
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("m", (5, 10))
def test_fp16_accumulation_falls_back(cuda_weights, monkeypatch, m):
    monkeypatch.setenv("VLLM_SM70_QWEN38_GDN_INPUT_BATCH", "1")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    # Assigned directly; the autouse fixture restores it.
    torch.backends.cuda.matmul.allow_fp16_accumulation = True
    envs.disable_envs_cache()
    q, b, pq, pb = cuda_weights
    x = torch.randn(m, 2560, device="cuda", dtype=torch.float16)
    assert not _can_use_packed_gdn_input(x, pq, pb)
    for actual, expected in zip(
        _qwen38_sm70_fp16_gdn_input(x, q, b, pq, pb),
        _qwen38_sm70_fp16_gdn_input(x, q, b),
    ):
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("which", ("x", "q", "b"))
def test_unaligned_storage_falls_back(cuda_weights, monkeypatch, which):
    monkeypatch.setenv("VLLM_SM70_QWEN38_BATCH_FASTPATH", "1")
    q, b, pq, pb = cuda_weights
    x = torch.randn(2, 2560, device="cuda", dtype=torch.float16)
    tensors = dict(x=x, q=pq, b=pb)
    original = tensors[which]
    storage = original.new_empty(original.numel() + 1)
    tensors[which] = storage[1:].view_as(original).copy_(original)
    x, pq, pb = (tensors[k] for k in ("x", "q", "b"))
    assert not _can_use_packed_gdn_input(x, pq, pb)
    for actual, expected in zip(
        _qwen38_sm70_fp16_gdn_input(x, q, b, pq, pb),
        _qwen38_sm70_fp16_gdn_input(x, q, b),
    ):
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("m", (2, 5, 7, 9, 10, 16))
@pytest.mark.parametrize("row_major", (False, True))
def test_native_output_canaries(cuda_weights, m, row_major):
    q, b, pq, pb = cuda_weights
    x = torch.randn(m, 2560, device="cuda", dtype=torch.float16)
    storage = [x.new_full((m * n + 16,), 17) for n in (2560, 1536, 12, 12)]
    outputs = [s[8:-8].view(m, n) for s, n in zip(storage, (2560, 1536, 12, 12))]
    qw, bw = (q, b) if row_major else (pq, pb)
    torch.ops._C.qwen38_gdn_input_batch_sm70_out(*outputs, x, qw, bw)
    for s in storage:
        assert torch.all(s[:8] == 17) and torch.all(s[-8:] == 17)
    for actual, expected in zip(outputs, _qwen38_sm70_fp16_gdn_input(x, q, b)):
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_native_rejects_wrong_output_geometry(cuda_weights):
    _, _, pq, pb = cuda_weights
    x = torch.zeros(2, 2560, device="cuda", dtype=torch.float16)
    outputs = [x.new_empty((2, n)) for n in (2560, 1536, 12, 13)]
    with pytest.raises(RuntimeError, match="output geometry"):
        torch.ops._C.qwen38_gdn_input_batch_sm70_out(*outputs, x, pq, pb)


def test_native_rejects_mixed_weight_layouts(cuda_weights):
    q, _, _, pb = cuda_weights
    x = torch.zeros(2, 2560, device="cuda", dtype=torch.float16)
    outputs = [x.new_empty((2, n)) for n in (2560, 1536, 12, 12)]
    with pytest.raises(RuntimeError, match="weight geometry"):
        torch.ops._C.qwen38_gdn_input_batch_sm70_out(*outputs, x, q, pb)


def test_loader_prepares_nonpersistent_and_reloadable_bits(cuda_weights):
    _, b, _, _ = cuda_weights
    layer = torch.nn.Module()
    layer.register_parameter(
        "weight", torch.nn.Parameter(b.clone(), requires_grad=False)
    )
    method = Qwen38SM70FP16LinearMethod()
    method.process_weights_after_loading(layer)
    assert not hasattr(layer, "_sm70_qwen38_gdn_packed")
    layer._sm70_qwen38_prepare_gdn_batch = True
    for scale in (1.0, 0.5):
        layer.weight.data.copy_(b * scale)
        method.process_weights_after_loading(layer)
        expected = _pack_gdn_input_weight(layer.weight)
        actual = layer._sm70_qwen38_gdn_packed
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        assert "_sm70_qwen38_gdn_packed" not in layer.state_dict()


def test_disabled_and_batch_invariant_fall_back(cuda_weights, monkeypatch):
    q, b, pq, pb = cuda_weights
    x = torch.randn(2, 2560, device="cuda", dtype=torch.float16)
    for enabled, invariant in (("0", "0"), ("1", "1")):
        monkeypatch.setenv("VLLM_SM70_QWEN38_BATCH_FASTPATH", enabled)
        monkeypatch.setenv("VLLM_SM70_QWEN38_GDN_INPUT_BATCH", enabled)
        monkeypatch.setenv("VLLM_BATCH_INVARIANT", invariant)
        assert not _can_use_packed_gdn_input(x, pq, pb)
        for actual, expected in zip(
            _qwen38_sm70_fp16_gdn_input(x, q, b, pq, pb),
            _qwen38_sm70_fp16_gdn_input(x, q, b),
        ):
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize(
    "m,enabled,compiling,verify",
    [
        (1, True, True, True),
        (2, True, True, True),
        (16, True, True, True),
        (17, True, True, True),
        (64, True, True, True),
        (65, True, True, True),
        (17, False, True, True),
        (17, True, False, True),
        (2, True, True, False),
        (3, True, True, False),
        (4, True, True, False),
        (5, True, True, False),
        (17, True, True, False),
    ],
)
def test_wide_target_gdn_dispatch(monkeypatch, m, enabled, compiling, verify):
    from unittest.mock import Mock

    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.models.qwen4_exp.nvidia import sm70_fp16_gemv as gemv

    no_pack = m == 3 and enabled and compiling and not verify
    monkeypatch.setenv("VLLM_SM70_QWEN38_GDN_NO_PACK", "1" if no_pack else "0")
    monkeypatch.setenv("VLLM_SM70_QWEN38_GDN_INPUT_BATCH", "1")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setattr(gemv.current_platform, "is_device_capability", lambda *_: True)
    monkeypatch.setattr(gemv, "is_sm70_decode_graph_compiling", lambda: compiling)
    monkeypatch.setattr(gemv, "_runtime_ok", lambda *_: False)
    monkeypatch.setattr(
        gemv,
        "_split_gdn_projection_outputs",
        lambda qkvz, ba: tuple(
            part.contiguous()
            for part in (*qkvz.split((2560, 1536), dim=-1), *ba.split(12, dim=-1))
        ),
    )
    native, batch = Mock(), Mock()
    monkeypatch.setattr(
        torch.ops._C, "qwen38_gdn_input_mtp_batch_sm70_out", native, raising=False
    )
    monkeypatch.setattr(
        torch.ops._C, "qwen38_gdn_input_batch_sm70_out", batch, raising=False
    )
    monkeypatch.setattr(
        torch.nn.functional, "linear", lambda x, w: x.new_zeros((m, w.shape[0]))
    )
    x = torch.zeros(m, 2560, dtype=torch.float16)
    q = torch.empty(4096, 2560, dtype=torch.float16)
    b = torch.empty(24, 2560, dtype=torch.float16)
    pq = torch.empty(128, 160, 2, 32, 8, dtype=torch.float16)
    pb = torch.empty(1, 160, 2, 32, 8, dtype=torch.float16)
    context = ForwardContext(
        no_compile_layers={},
        attn_metadata=None,
        slot_mapping={},
        additional_kwargs={"sm70_gdn_verify": verify},
    )
    with override_forward_context(context):
        result = _qwen38_sm70_fp16_gdn_input(x, q, b, pq, pb, enabled)
    assert [out.shape for out in result] == [(m, n) for n in (2560, 1536, 12, 12)]
    selected = enabled and compiling and (verify or m in (3, 4))
    assert native.call_count == int(selected and 2 <= m <= 64)
    assert batch.call_count == int(not selected and 2 <= m <= 16)


@pytest.mark.parametrize("enabled", [False, True])
def test_wide_keeps_pack_when_no_pack_is_set(monkeypatch, enabled):
    from types import SimpleNamespace as NS

    from vllm.models.qwen4_exp.nvidia import sm70_fp16_gemv as gemv

    monkeypatch.setenv("VLLM_SM70_QWEN38_GDN_NO_PACK", "1")
    monkeypatch.setattr(
        gemv.UnquantizedLinearMethod, "process_weights_after_loading", lambda *_: None
    )
    monkeypatch.setattr(gemv, "_pack_gdn_input_weight", lambda _: torch.ones(1))
    monkeypatch.setattr(
        torch.ops._C, "qwen38_gdn_input_batch_sm70_out", object(), raising=False
    )
    layer = torch.nn.Module()
    layer.weight = NS(is_cuda=True, dtype=torch.float16)
    layer._sm70_qwen38_prepare_gdn_batch = True
    layer._sm70_qwen38_gdn_input_v154 = enabled
    gemv.Qwen38SM70FP16LinearMethod().process_weights_after_loading(layer)
    assert hasattr(layer, "_sm70_qwen38_gdn_packed") is enabled


@pytest.mark.parametrize(
    "enabled,full,speculative",
    [(False, True, True), (True, True, True), (True, False, True), (True, True, False)],
)
def test_wide_gdn_loader_scope(monkeypatch, enabled, full, speculative):
    from types import SimpleNamespace as NS

    from vllm.config import CUDAGraphMode, KernelConfig
    from vllm.models.qwen4_exp.nvidia import sm70_fp16_gemv as gemv

    class Linear(torch.nn.Module):
        def __init__(self, rows):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.empty(rows, 2560, device="meta"))
            self.quant_method = gemv.UnquantizedLinearMethod()
            self.prefix = gemv._GDN_QKVZ_SUFFIX if rows == 4096 else gemv._GDN_BA_SUFFIX

    owner = torch.nn.Module()
    owner.in_proj_qkvz = Linear(4096)
    owner.in_proj_ba = Linear(24)
    owner.gqa_interleaved_layout = False
    owner.disable_tp_for_ba_proj = False
    config = NS(
        kernel_config=KernelConfig(sm70_gdn_input_v154=enabled),
        compilation_config=NS(
            cudagraph_mode=CUDAGraphMode.FULL if full else CUDAGraphMode.PIECEWISE
        ),
        parallel_config=NS(tensor_parallel_size=4),
        model_config=NS(quantization="awq"),
        speculative_config=NS(use_qwen4_exp_mtp=lambda: True) if speculative else None,
        is_speculative_draft=False,
    )
    monkeypatch.setattr(gemv, "LinearBase", Linear)
    monkeypatch.setattr(gemv, "_exact_runtime_contract", lambda _: True)
    monkeypatch.setattr(gemv, "_batch_runtime_contract", lambda _: True)
    monkeypatch.setattr(gemv.current_platform, "is_device_capability", lambda *_: True)
    monkeypatch.setenv("VLLM_SM70_QWEN38_FP16_GEMV", "1")
    monkeypatch.setenv("VLLM_SM70_QWEN38_FUSED_GDN_INPUT_FP16", "1")
    gemv.enable_qwen38_sm70_fp16_gemv(owner, torch.float16, config)
    monkeypatch.setenv("VLLM_SM70_QWEN38_GDN_NO_PACK", "1")
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setattr(
        gemv.UnquantizedLinearMethod, "process_weights_after_loading", lambda *_: None
    )
    monkeypatch.setattr(gemv, "_pack_gdn_input_weight", lambda _: torch.ones(1))
    monkeypatch.setattr(
        torch.ops._C, "qwen38_gdn_input_batch_sm70_out", object(), raising=False
    )
    for layer in (owner.in_proj_qkvz, owner.in_proj_ba):
        assert getattr(layer, "_sm70_qwen38_gdn_input_v154", False) == (
            enabled and full and speculative
        )
        layer.weight = torch.nn.Parameter(layer.weight.to(dtype=torch.float16))
        layer.quant_method.process_weights_after_loading(layer)
        assert hasattr(layer, "_sm70_qwen38_gdn_packed") == (
            enabled and full and speculative
        )
