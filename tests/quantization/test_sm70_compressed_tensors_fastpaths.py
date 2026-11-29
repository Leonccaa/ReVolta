# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from compressed_tensors import CompressionFormat
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationStrategy,
    QuantizationType,
)

import vllm.envs as envs
from vllm.model_executor.layers.fused_moe import MoEActivation
from vllm.model_executor.layers.fused_moe import config as moe_config
from vllm.model_executor.layers.fused_moe.experts import skinny_sm70_moe
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsConfig,
    CompressedTensorsLinearMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
    CompressedTensorsMoEMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
    compressed_tensors_moe_nvfp4_turbomind as ct_turbomind,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
    compressed_tensors_moe_w4a4_nvfp4 as ct_nvfp4,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a16_fp8 import (  # noqa: E501
    CompressedTensorsW8A16Fp8,
    _sm70_channel_fp8_qpn8_config,
)


@pytest.mark.parametrize(
    ("override", "a16", "native_enabled", "skinny", "use_turbomind"),
    [
        ({}, True, True, False, True),
        ({"moe_backend": "marlin"}, True, True, False, False),
        ({"intermediate_size_per_partition": 320}, True, True, False, False),
        (
            {
                "use_ep": True,
                "tp_size": 1,
                "num_local_experts": 128,
                "intermediate_size_per_partition": 640,
            },
            True,
            True,
            False,
            False,
        ),
        ({"is_lora_enabled": True}, True, True, False, False),
        ({}, True, False, False, False),
        ({}, True, True, True, False),
        (
            {
                "hidden_dim": 2048,
                "intermediate_size_per_partition": 128,
                "num_experts": 256,
                "num_local_experts": 256,
                "experts_per_token": 8,
            },
            True,
            True,
            False,
            True,
        ),
    ],
)
def test_ct_nvfp4_sm70_backend_selection(
    monkeypatch, override, a16, native_enabled, skinny, use_turbomind
):
    monkeypatch.setattr(
        ct_turbomind, "should_use_nvfp4_moe_turbomind", lambda: native_enabled
    )
    monkeypatch.setattr(skinny_sm70_moe, "skinny_backend_admitted", lambda _: skinny)
    monkeypatch.setattr(
        ct_nvfp4,
        "select_nvfp4_moe_backend",
        lambda **_: (ct_nvfp4.NvFp4MoeBackend.MARLIN, None),
    )
    weight = QuantizationArgs(
        num_bits=4,
        type=QuantizationType.FLOAT,
        symmetric=True,
        strategy=QuantizationStrategy.TENSOR_GROUP,
        group_size=16,
        dynamic=False,
    )
    fmt = CompressionFormat.nvfp4_pack_quantized.value
    scheme = {"weights": weight, "input_activations": None if a16 else weight}
    config = CompressedTensorsConfig(
        {f"experts.0.{proj}_proj": scheme for proj in ("gate", "up", "down")},
        [],
        fmt,
    )
    layer = torch.nn.Module()
    layer.moe_config = SimpleNamespace(
        **(
            dict(
                tp_size=4,
                dp_size=1,
                pcp_size=1,
                use_ep=False,
                is_sequence_parallel=False,
                moe_parallel_config=SimpleNamespace(
                    enable_eplb=False, use_all2all_kernels=False
                ),
                device=torch.device("cuda"),
                in_dtype=torch.float16,
                moe_backend="auto",
                num_experts=512,
                num_local_experts=512,
                experts_per_token=10,
                hidden_dim=2560,
                intermediate_size_per_partition=160,
                activation=MoEActivation.SILU,
                is_act_and_mul=True,
                swiglu_limit=None,
                has_bias=False,
                is_lora_enabled=False,
                apply_router_weight_on_input=False,
            )
            | override
        )
    )
    if layer.moe_config.use_ep:
        monkeypatch.setattr(moe_config, "get_tensor_model_parallel_rank", lambda: 0)
        parallel = moe_config.FusedMoEParallelConfig.make(
            4,
            1,
            1,
            1,
            SimpleNamespace(
                enable_expert_parallel=True,
                enable_eplb=False,
                all2all_backend="allgather_reducescatter",
            ),
        )
        assert (parallel.tp_size, parallel.ep_size, parallel.dp_size) == (1, 4, 1)
        assert not parallel.use_all2all_kernels
        layer.moe_config.moe_parallel_config = parallel
    method = CompressedTensorsMoEMethod.get_moe_method(config, layer, "experts")
    cls = (
        ct_turbomind.CompressedTensorsNvfp4SM70MoEMethod
        if use_turbomind
        else ct_nvfp4.CompressedTensorsW4A4Nvfp4MoEMethod
    )
    assert type(method) is cls


def _make_channel_fp8_scheme(monkeypatch, *, static_input: bool = False):
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.compressed_tensors.schemes."
        "compressed_tensors_w8a16_fp8.get_current_vllm_config",
        lambda: SimpleNamespace(model_config=SimpleNamespace(dtype=torch.float16)),
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.compressed_tensors.schemes."
        "compressed_tensors_w8a16_fp8.sm70_tm.is_exact_sm70_cuda_platform",
        lambda: True,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.compressed_tensors.schemes."
        "compressed_tensors_w8a16_fp8.sm70_tm.use_turbomind",
        lambda enabled: enabled,
    )
    weight_quant = QuantizationArgs(
        num_bits=8,
        type=QuantizationType.FLOAT,
        symmetric=True,
        strategy=QuantizationStrategy.CHANNEL,
        dynamic=False,
    )
    return CompressedTensorsW8A16Fp8(weight_quant, static_input)


def test_compressed_tensors_channel_fp8_selects_turbomind_on_sm70(monkeypatch):
    monkeypatch.setenv("VLLM_SM70_FP8_TURBOMIND", "1")
    envs.disable_envs_cache()
    try:
        assert _make_channel_fp8_scheme(monkeypatch).use_sm70_fp8_turbomind
        assert not _make_channel_fp8_scheme(
            monkeypatch, static_input=True
        ).use_sm70_fp8_turbomind
    finally:
        envs.disable_envs_cache()


def test_compressed_tensors_channel_fp8_prepares_and_dispatches_turbomind(
    monkeypatch,
):
    scheme = object.__new__(CompressedTensorsW8A16Fp8)
    scheme.use_sm70_fp8_turbomind = True
    layer = torch.nn.Module()
    layer.register_parameter(
        "weight",
        torch.nn.Parameter(
            torch.empty((6, 4), dtype=torch.float8_e4m3fn), requires_grad=False
        ),
    )
    layer.register_parameter(
        "weight_scale",
        torch.nn.Parameter(torch.ones((6, 1)), requires_grad=False),
    )
    layer.orig_dtype = torch.float16
    layer.output_size_per_partition = 6
    prepare_calls = []

    monkeypatch.setattr(torch.ops._C, "fp8_sm70_prepare", object(), raising=False)

    def fake_prepare(weight, scales, group_size, gated_silu):
        prepare_calls.append(
            (tuple(weight.shape), tuple(scales.shape), group_size, gated_silu)
        )
        return (
            torch.empty((4, 6), dtype=torch.uint8),
            torch.ones((1, 6), dtype=torch.float16),
            torch.tensor([4, 6]),
        )

    module = (
        "vllm.model_executor.layers.quantization.compressed_tensors.schemes."
        "compressed_tensors_w8a16_fp8"
    )
    monkeypatch.setattr(f"{module}.sm70_ops.fp8_sm70_prepare", fake_prepare)
    # Isolate dispatch from the real packing geometry in this tiny mocked case.
    monkeypatch.setattr(
        f"{module}._sm70_channel_fp8_shape_is_validated", lambda _: True
    )
    scheme.process_weights_after_loading(layer)

    assert prepare_calls == [((6, 4), (6, 1), 128, False)]
    assert layer.sm70_fp8_turbomind
    assert layer.sm70_fp8_channel_scale
    assert tuple(layer.weight.shape) == (4, 6)
    assert tuple(layer.weight_scale_inv.shape) == (1, 6)
    assert not hasattr(layer, "weight_scale")

    gemm_calls = []

    def fake_gemm(out, x, weight, scales, group_size, k_ld, q_ld, gated_silu):
        gemm_calls.append(
            (
                tuple(out.shape),
                tuple(x.shape),
                tuple(weight.shape),
                tuple(scales.shape),
                group_size,
                k_ld,
                q_ld,
                gated_silu,
            )
        )
        out.fill_(2)

    monkeypatch.setattr(f"{module}.sm70_ops.fp8_gemm_sm70_out", fake_gemm)
    output = scheme.apply_weights(
        layer,
        torch.ones((2, 4), dtype=torch.float16),
        torch.ones(6, dtype=torch.float16),
    )

    assert torch.equal(output, torch.full((2, 6), 3, dtype=torch.float16))
    assert gemm_calls == [((2, 6), (2, 4), (4, 6), (1, 6), 128, 4, 6, False)]


def test_compressed_tensors_channel_fp8_qpn8_shape_gate_requires_alignment():
    layer = SimpleNamespace(
        tp_size=4,
        prefix="model.language_model.layers.0.linear_attn.in_proj_qkvz",
        weight=SimpleNamespace(shape=(4096, 5120)),
    )
    assert _sm70_channel_fp8_qpn8_config(layer) == (16, 2, False)

    layer.prefix = "model.language_model.layers.3.self_attn.qkv_proj"
    layer.weight = SimpleNamespace(shape=(3584, 5120))
    assert _sm70_channel_fp8_qpn8_config(layer) == (16, 2, False)

    layer.prefix = "model.language_model.layers.3.self_attn.o_proj"
    layer.weight = SimpleNamespace(shape=(5120, 1536))
    assert _sm70_channel_fp8_qpn8_config(layer) == (12, 2, False)

    layer.prefix = "model.language_model.lm_head"
    layer.weight = SimpleNamespace(shape=(62080, 5120))
    assert _sm70_channel_fp8_qpn8_config(layer) is None

    layer.tp_size = 2
    layer.prefix = "model.language_model.layers.3.self_attn.o_proj"
    layer.weight = SimpleNamespace(shape=(5120, 1536))
    # QPN8 now supports aligned local projections independently of TP size.
    assert _sm70_channel_fp8_qpn8_config(layer) == (12, 2, False)

    layer.weight = SimpleNamespace(shape=(5121, 1536))
    assert _sm70_channel_fp8_qpn8_config(layer) is None
    layer.weight = SimpleNamespace(shape=(5120, 1537))
    assert _sm70_channel_fp8_qpn8_config(layer) is None


def test_compressed_tensors_channel_fp8_qpn8_prepares_and_dispatches(monkeypatch):
    scheme = object.__new__(CompressedTensorsW8A16Fp8)
    scheme.use_sm70_fp8_turbomind = True
    scheme.use_sm70_fp8_qpn8 = True
    layer = torch.nn.Module()
    layer.register_parameter(
        "weight",
        torch.nn.Parameter(
            torch.empty((6, 4), dtype=torch.float8_e4m3fn), requires_grad=False
        ),
    )
    layer.register_parameter(
        "weight_scale",
        torch.nn.Parameter(torch.ones((6, 1)), requires_grad=False),
    )
    layer.orig_dtype = torch.float16
    layer.output_size_per_partition = 6
    layer.prefix = "model.language_model.layers.63.mlp.gate_up_proj"
    workspace = torch.empty(1, dtype=torch.float16)
    prepare_calls = []

    module = (
        "vllm.model_executor.layers.quantization.compressed_tensors.schemes."
        "compressed_tensors_w8a16_fp8"
    )
    monkeypatch.setattr(torch.ops._C, "fp8_sm70_prepare", object(), raising=False)
    monkeypatch.setattr(
        f"{module}._sm70_channel_fp8_qpn8_config", lambda layer: (16, 2, False)
    )
    monkeypatch.setattr(f"{module}._is_sm70_fp8_qpn8_runtime_contract", lambda: True)
    monkeypatch.setattr(f"{module}._missing_sm70_fp8_qpn8_ops", lambda: [])
    monkeypatch.setattr(
        f"{module}._get_sm70_fp8_prefill_exact_dense_workspace",
        lambda weight: workspace,
    )
    # An SM70 VllmConfig built earlier in the process exports
    # VLLM_SM70_BATCH_GEMM_LAYOUTS=1; this test covers the QPN8 prepare only.
    monkeypatch.setattr(f"{module}.sm70_tm.use_batched_gemm_layouts", lambda: False)

    def fake_prepare(weight, scales):
        prepare_calls.append((tuple(weight.shape), tuple(scales.shape)))
        return (
            torch.empty((4, 6), dtype=torch.uint8),
            torch.ones((1, 6), dtype=torch.float16),
        )

    monkeypatch.setattr(f"{module}.sm70_ops.fp8_qpn8_prepare_sm70", fake_prepare)
    scheme.process_weights_after_loading(layer)

    assert prepare_calls == [((6, 4), (6, 1))]
    assert layer.sm70_fp8_turbomind
    assert layer.sm70_fp8_qpn8
    assert layer.sm70_fp8_channel_scale
    assert layer.sm70_fp8_qpn8_split_k == 16
    assert layer.sm70_fp8_qpn8_nacc == 2
    assert not layer.sm70_fp8_qpn8_prefetch
    assert layer.sm70_fp8_gated_silu
    assert layer.sm70_fp8_qpn8_gated_split_k == 8
    assert layer.sm70_fp8_qpn8_gated_nacc == 2
    assert not layer.sm70_fp8_qpn8_gated_prefetch
    assert tuple(layer.weight.shape) == (4, 6)
    assert tuple(layer.weight_scale_inv.shape) == (1, 6)
    assert not hasattr(layer, "weight_scale")

    dispatch_calls = []

    def fake_dispatch(
        out, workspace_ptr, x, weight, scales, split_k, nacc, prefetch, gated_silu
    ):
        dispatch_calls.append(
            (
                tuple(out.shape),
                tuple(x.shape),
                workspace_ptr,
                tuple(weight.shape),
                tuple(scales.shape),
                split_k,
                nacc,
                prefetch,
                gated_silu,
            )
        )
        out.fill_(2)

    monkeypatch.setattr(f"{module}.sm70_ops.fp8_qpn8_dispatch_sm70_out", fake_dispatch)
    # Exercise the runtime workspace resolver with the CPU native-op stand-in.
    import importlib

    monkeypatch.setattr(
        torch.ops.vllm,
        "sm70_ct_fp8_qpn8_dispatch",
        importlib.import_module(module)._sm70_ct_fp8_qpn8_dispatch,
    )
    output = scheme.apply_weights(
        layer,
        torch.ones((2, 4), dtype=torch.float16),
        torch.ones(6, dtype=torch.float16),
    )

    assert torch.equal(output, torch.full((2, 6), 3, dtype=torch.float16))
    fused_output = scheme.apply_fused_silu_and_mul(
        layer, torch.ones((2, 4), dtype=torch.float16)
    )
    assert fused_output is not None
    assert torch.equal(fused_output, torch.full((2, 3), 2, dtype=torch.float16))
    assert dispatch_calls == [
        (
            (2, 6),
            (2, 4),
            workspace.data_ptr(),
            (4, 6),
            (1, 6),
            16,
            2,
            False,
            False,
        ),
        (
            (2, 3),
            (2, 4),
            workspace.data_ptr(),
            (4, 6),
            (1, 6),
            8,
            2,
            False,
            True,
        ),
    ]


def test_compressed_tensors_linear_method_delegates_fused_apply():
    expected = torch.ones((1, 3), dtype=torch.float16)
    layer = SimpleNamespace(
        scheme=SimpleNamespace(
            apply_fused_silu_and_mul=lambda layer, x: expected,
        )
    )
    method = object.__new__(CompressedTensorsLinearMethod)

    assert (
        method.apply_fused_silu_and_mul(layer, torch.ones((1, 4), dtype=torch.float16))
        is expected
    )
