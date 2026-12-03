# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from transformers.models.hy_v4_vl.configuration_hy_v4_vl import (
    HYV4VLVisionConfig as HFHYV4VLVisionConfig,
)
from transformers.models.hy_v4_vl.modeling_hy_v4_vl import HYV4VLVisionModel
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLVisionConfig,
    Qwen3VLVisionModel,
)

from vllm.config import (
    DeviceConfig,
    ECTransferConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.model_loader.utils import process_weights_after_loading
from vllm.model_executor.models import qwen3_vl
from vllm.models.hy_v4_flash.configs import HYV4VLVisionConfig
from vllm.models.hy_v4_flash.nvidia.vision import HYV4VisionTransformer
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype

pytestmark = pytest.mark.skipif(
    not current_platform.is_cpu(), reason="requires the CPU dispatch path"
)


@pytest.fixture
def encoder_config(dist_init):
    config = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        ec_transfer_config=ECTransferConfig(
            ec_connector="ECExampleConnector", ec_role="ec_producer"
        ),
    )
    with set_current_vllm_config(config):
        yield


def _load_tower(tower, weights):
    assert tower.load_weights(weights.items()) == set(dict(tower.named_parameters()))
    process_weights_after_loading(
        tower, SimpleNamespace(dtype=tower.dtype, quantization=None), tower.device
    )
    for layer in tower.modules():
        if isinstance(getattr(layer, "quant_method", None), UnquantizedLinearMethod):
            assert layer.cpu_linear is F.linear
    return tower.eval()


@torch.inference_mode()
def test_qwen_cpu_image_video_and_dtype_isolation(encoder_config, monkeypatch):
    torch.manual_seed(42)
    config = Qwen3VLVisionConfig(
        depth=1,
        hidden_size=32,
        num_heads=2,
        intermediate_size=64,
        out_hidden_size=24,
        num_position_embeddings=16,
        patch_size=2,
        deepstack_visual_indexes=[0],
    )
    reference = Qwen3VLVisionModel(config).eval()
    weights = reference.state_dict()
    tower = _load_tower(qwen3_vl.Qwen3_VisionTransformer(config), weights)

    # The CPU producer can run from a CUDA build with Triton installed.
    monkeypatch.setattr(qwen3_vl, "HAS_TRITON", True)
    triton_interpolate = Mock(side_effect=AssertionError("CPU selected Triton"))
    monkeypatch.setattr(
        qwen3_vl, "triton_pos_embed_interpolate", triton_interpolate, raising=False
    )
    for frames, height, width in [(1, 4, 6), (2, 4, 4)]:
        grid = torch.tensor([[frames, height, width]])
        pixels = torch.randn(frames * height * width, 24)
        result = tower(pixels, grid)
        hf = reference(pixels, grid_thw=grid)
        expected = torch.cat([hf.pooler_output, *hf.deepstack_features], -1)
        torch.testing.assert_close(result, expected, rtol=2e-5, atol=3e-6)

    with set_default_torch_dtype(torch.bfloat16):
        bfloat16 = _load_tower(qwen3_vl.Qwen3_VisionTransformer(config), weights)
    assert bfloat16(pixels, grid).dtype == torch.bfloat16
    assert tower.rotary_pos_emb.cos_sin_cache.dtype == torch.float32
    torch.testing.assert_close(tower(pixels, grid), result, rtol=0, atol=0)
    triton_interpolate.assert_not_called()


@torch.inference_mode()
def test_hy4_cpu_image_and_video(encoder_config):
    torch.manual_seed(42)
    config = HFHYV4VLVisionConfig(
        num_hidden_layers=1,
        hidden_size=32,
        num_attention_heads=2,
        intermediate_size=64,
        out_hidden_size=24,
        patch_size=2,
        max_image_size=8,
    )
    reference = HYV4VLVisionModel(config).eval()
    reference.patch_merger.image_newline.fill_(0.25)
    mapping = {
        "layer_norm1": "input_layernorm",
        "layer_norm2": "post_attention_layernorm",
        "mlp.fc1": "mlp.dense_h_to_4h",
        "mlp.fc2": "mlp.dense_4h_to_h",
        "patch_merger.before_rms": "perceive.norm",
        "patch_merger.proj_conv": "perceive.proj.0",
        "patch_merger.proj_out": "perceive.proj.2",
        "patch_merger.image_newline": "perceive.image_newline",
    }
    weights = {}
    for name, weight in reference.state_dict().items():
        for source, target in mapping.items():
            name = name.replace(source, target)
        weights[name] = weight

    tower = _load_tower(
        HYV4VisionTransformer(
            HYV4VLVisionConfig(
                **config.to_dict(), spatial_patch_size=2, temporal_patch_size=2
            )
        ),
        weights,
    )

    image_grid = torch.tensor([[1, 4, 6]])
    image = torch.randn(24, 12)
    (encoded_image,) = tower(image, image_grid.tolist())
    expected_image = reference(image, grid_thw=image_grid).pooler_output.squeeze(0)
    torch.testing.assert_close(encoded_image, expected_image, rtol=2e-5, atol=3e-6)

    # Transformers exposes frame outputs. Flash pools the projected features
    # before appending the learned newline.
    video = torch.randn(32, 12)
    (encoded_video,) = tower(video, [[2, 4, 4]])
    frames = reference(video, grid_thw=torch.tensor([[1, 4, 4], [1, 4, 4]]))
    frames = frames.pooler_output.reshape(2, 2, 3, config.out_hidden_size)
    pooled = frames[:, :, :2].mean(dim=(0, 1, 2)).unsqueeze(0)
    expected_video = torch.cat((pooled, frames[0, 0, 2:3]))
    torch.testing.assert_close(encoded_video, expected_video, rtol=2e-5, atol=3e-6)

    # Check BF16 pooling against the original pool's FP32 reduction.
    tower.bfloat16()
    (encoded_bf16,) = tower(video, [[2, 4, 4]])
    merger = tower.perceive
    states = tower._encode(video, [[2, 4, 4]]).reshape(2, 4, 4, -1)
    projected = merger.proj(merger.norm(states).permute(0, 3, 1, 2).contiguous())
    temporal = F.avg_pool3d(projected.transpose(0, 1).float(), (2, 1, 1))
    spatial = F.avg_pool2d(temporal.transpose(0, 1).bfloat16(), 2)
    expected_bf16 = torch.stack((spatial[0, :, 0, 0], merger.image_newline))
    torch.testing.assert_close(encoded_bf16, expected_bf16, rtol=0, atol=0)


def test_qwen_cuda_interpolation_still_selects_triton(monkeypatch):
    triton_interpolate = Mock(return_value=torch.ones(4, 2))
    monkeypatch.setattr(qwen3_vl, "HAS_TRITON", True)
    monkeypatch.setattr(
        qwen3_vl, "triton_pos_embed_interpolate", triton_interpolate, raising=False
    )
    tower = SimpleNamespace(
        device=torch.device("cuda"),
        pos_embed=SimpleNamespace(weight=torch.empty(4, 2)),
        num_grid_per_side=2,
        spatial_merge_size=2,
        dtype=torch.float32,
    )
    qwen3_vl.Qwen3_VisionTransformer.fast_pos_embed_interpolate(tower, [[1, 2, 2]])
    triton_interpolate.assert_called_once_with(
        tower.pos_embed.weight, 1, 2, 2, 2, 2, torch.float32
    )
