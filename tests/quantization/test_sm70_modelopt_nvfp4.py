# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact-SM70 ModelOpt NVFP4 admission: capability, provenance, routing.

These tests exist so PR 114/166 cannot recur:
- the class-wide gate is not blindly lowered to 70
- scale convention is ModelOpt provenance (amax/2688), never max(|scale|) < 1
- TurboMind prepare is exact SM70 only
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch.nn.parameter import Parameter

from vllm.config import KernelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor import parameter
from vllm.model_executor.layers.quantization import modelopt
from vllm.model_executor.layers.quantization import sm70_turbomind as sm70_tm
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptNvFp4Config,
    ModelOptNvFp4LinearMethod,
    ModelOptNvFp4W4A16LinearMethod,
)


def _modelopt_dequant_oracle(
    packed_nibble: float, block_scale: float, weight_global_scale: float
) -> float:
    """Independent ModelOpt NVFP4 dequant: nibble * block * (amax/2688)."""
    return packed_nibble * block_scale * weight_global_scale


def _ct_dequant_oracle(
    packed_nibble: float, block_scale: float, disk_global: float
) -> float:
    """Independent CT NVFP4 dequant: nibble * block / disk_global."""
    return packed_nibble * block_scale / disk_global


def _rejected_magnitude_heuristic_dequant(
    packed_nibble: float, block_scale: float, disk_global: float
) -> float:
    """PR 166 heuristic: max(|block|) < 1 => drop the global factor."""
    global_scale = 1.0 if abs(block_scale) < 1 else 1.0 / disk_global
    return packed_nibble * block_scale * global_scale


def test_modelopt_nvfp4_min_capability_requires_proven_backend(monkeypatch):
    monkeypatch.delenv("VLLM_USE_NVFP4_CT_EMULATIONS", raising=False)
    monkeypatch.delenv("VLLM_NVFP4_GEMM_BACKEND", raising=False)
    monkeypatch.delenv("VLLM_SM70_QUANT_BACKEND", raising=False)

    with set_current_vllm_config(
        VllmConfig(kernel_config=KernelConfig(linear_backend="auto"))
    ):
        assert ModelOptNvFp4Config.get_min_capability() == 70

    monkeypatch.setenv("VLLM_SM70_NVFP4_TURBOMIND", "0")
    with set_current_vllm_config(
        VllmConfig(kernel_config=KernelConfig(linear_backend="auto"))
    ):
        assert ModelOptNvFp4Config.get_min_capability() == 75

    monkeypatch.delenv("VLLM_SM70_NVFP4_TURBOMIND", raising=False)
    monkeypatch.setenv("VLLM_SM70_QUANT_BACKEND", "marlin")
    with set_current_vllm_config(
        VllmConfig(kernel_config=KernelConfig(linear_backend="auto"))
    ):
        assert ModelOptNvFp4Config.get_min_capability() == 70

    monkeypatch.setenv("VLLM_SM70_QUANT_BACKEND", "turbomind")
    with set_current_vllm_config(
        VllmConfig(kernel_config=KernelConfig(linear_backend="auto"))
    ):
        assert ModelOptNvFp4Config.get_min_capability() == 70

    monkeypatch.setenv("VLLM_SM70_NVFP4_TURBOMIND", "0")
    monkeypatch.setenv("VLLM_SM70_QUANT_BACKEND", "auto")
    with set_current_vllm_config(
        VllmConfig(kernel_config=KernelConfig(linear_backend="emulation"))
    ):
        assert ModelOptNvFp4Config.get_min_capability() == 70


def test_modelopt_scale_provenance_is_not_the_pr166_heuristic():
    # yangzhuxinyzx 100x counterexample: valid CT encoding, FP8 block 0.5,
    # disk global 100, nibble 2. Correct CT dequant is 0.01. The rejected
    # magnitude rule rewrites it to 1.0.
    nibble, block, disk_global = 2.0, 0.5, 100.0
    assert _ct_dequant_oracle(nibble, block, disk_global) == 0.01
    assert _rejected_magnitude_heuristic_dequant(nibble, block, disk_global) == 1.0

    # ModelOpt provenance is explicit: global is already amax/2688.
    # Same numeric tensors must keep the on-disk global (no rewrite).
    modelopt_global = 100.0
    assert _modelopt_dequant_oracle(nibble, block, modelopt_global) == 100.0
    assert abs(block) < 1
    assert _modelopt_dequant_oracle(nibble, block, modelopt_global) != 1.0


def _w4a16_layer(global_scale: float, block_scale: float) -> torch.nn.Module:
    layer = torch.nn.Module()
    layer.weight = Parameter(
        torch.zeros((16, 8), dtype=torch.uint8),
        requires_grad=False,
    )
    layer.weight_scale = Parameter(
        torch.full((16, 1), block_scale, dtype=torch.float8_e4m3fn),
        requires_grad=False,
    )
    layer.weight_scale_2 = Parameter(
        torch.tensor([global_scale], dtype=torch.float32),
        requires_grad=False,
    )
    layer.input_scale = Parameter(
        torch.tensor([1.0], dtype=torch.float32),
        requires_grad=False,
    )
    return layer


def test_w4a16_keeps_modelopt_global_scale_without_reciprocation_or_heuristic():
    layer = _w4a16_layer(global_scale=100.0, block_scale=0.5)
    fake_kernel = MagicMock()

    with patch(
        "vllm.model_executor.layers.quantization.modelopt.MarlinNvFp4LinearKernel",
        return_value=fake_kernel,
    ):
        method = ModelOptNvFp4W4A16LinearMethod(
            ModelOptNvFp4Config(
                quant_method="W4A16_NVFP4",
                is_checkpoint_nvfp4_serialized=True,
            )
        )

    with patch.object(sm70_tm, "should_prepare_turbomind", return_value=False):
        method.process_weights_after_loading(layer)

    # Provenance: keep on-disk ModelOpt global. Do not invert. Do not
    # force 1.0 because max(|weight_scale|) < 1.
    assert torch.equal(layer.weight_global_scale.cpu(), torch.tensor(100.0))
    assert not hasattr(layer, "weight_scale_2")
    fake_kernel.process_weights_after_loading.assert_called_once_with(layer)


@pytest.mark.parametrize(
    "method_type", [ModelOptNvFp4LinearMethod, ModelOptNvFp4W4A16LinearMethod]
)
@pytest.mark.parametrize(
    "prefix,qualified", [("model.layers.0.mlp.down_proj", True), ("lm_head", False)]
)
def test_native_kernel_owns_the_layer_on_sm70(
    monkeypatch, method_type, prefix, qualified
):
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(sm70_tm, "should_prepare_turbomind", lambda *_: True)
    placeholder, native = MagicMock(), MagicMock()
    monkeypatch.setattr(modelopt, "MarlinNvFp4LinearKernel", lambda *_: placeholder)
    select = MagicMock(side_effect=lambda *config: native if config else placeholder)
    monkeypatch.setattr(modelopt, "init_nvfp4_linear_kernel", select)
    layer = torch.nn.Module()
    layer.prefix = prefix
    kernels = KernelConfig()
    engine = SimpleNamespace(kernel_config=kernels)
    with patch.object(modelopt, "get_current_vllm_config_or_none", return_value=engine):
        method = method_type(
            ModelOptNvFp4Config(
                quant_method="NVFP4", is_checkpoint_nvfp4_serialized=True
            )
        )
        method.create_weights(layer, 128, [40], 128, 40, torch.float16)

    # A weight update processes the layer without a current engine config.
    method.process_weights_after_loading(layer)
    x = torch.ones((1, 128), dtype=torch.float16)
    assert method.apply(layer, x) is native.apply_weights.return_value

    (selected,) = select.call_args.args
    assert (selected.input_size, selected.output_size) == (128, 40)
    assert selected.policy is kernels.sm70_nvfp4
    assert selected.qpn2_qualified is qualified
    native.process_weights_after_loading.assert_called_once_with(layer)
    placeholder.process_weights_after_loading.assert_not_called()


def test_w4a4_turbomind_prepare_skipped_off_sm70():
    layer = torch.nn.Module()
    layer.input_scale = Parameter(
        torch.ones(1, dtype=torch.float32),
        requires_grad=False,
    )
    layer.weight_scale_2 = Parameter(
        torch.tensor([0.25], dtype=torch.float32),
        requires_grad=False,
    )
    layer.weight = Parameter(
        torch.zeros((16, 8), dtype=torch.uint8),
        requires_grad=False,
    )
    layer.weight_scale = Parameter(
        torch.ones((16, 1), dtype=torch.float8_e4m3fn),
        requires_grad=False,
    )
    fake_kernel = MagicMock()

    with patch(
        "vllm.model_executor.layers.quantization.modelopt.init_nvfp4_linear_kernel",
        return_value=fake_kernel,
    ):
        method = ModelOptNvFp4LinearMethod(
            ModelOptNvFp4Config(
                quant_method="NVFP4",
                is_checkpoint_nvfp4_serialized=True,
            )
        )

    with patch.object(sm70_tm, "should_prepare_turbomind", return_value=False):
        method.process_weights_after_loading(layer)

    fake_kernel.process_weights_after_loading.assert_called_once_with(layer)
