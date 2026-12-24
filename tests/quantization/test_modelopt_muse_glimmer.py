# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVFP4 embeddings, FP32 expansion and layer names of the Muse Glimmer format.

The Triton gather runs on CPU with TRITON_INTERPRET=1.
"""

import os

import pytest
import torch

from vllm.model_executor.layers.quantization import modelopt
from vllm.model_executor.layers.quantization.utils.fp4_local import (
    dequantize_nvfp4_cpu,
)

ROWS, HIDDEN = 40, 64


def packed_weight():
    generator = torch.Generator().manual_seed(7)
    weight = torch.randint(
        0, 256, (ROWS, HIDDEN // 2), dtype=torch.uint8, generator=generator
    )
    # Every finite E4M3 code, subnormals and both signs included.
    codes = [c for c in range(256) if c & 0x7F != 0x7F]
    scale = torch.tensor(codes, dtype=torch.uint8)[
        torch.randint(0, len(codes), (ROWS, HIDDEN // 16), generator=generator)
    ]
    return weight, scale.view(torch.float8_e4m3fn), torch.tensor([0.0123])


def embedding_layer(dtype):
    method = modelopt.ModelOptNvFp4EmbeddingMethod()
    layer = torch.nn.Module()
    method.create_weights(layer, HIDDEN, [ROWS], HIDDEN, ROWS, dtype)
    for name, value in zip(
        ("weight", "weight_scale", "weight_scale_2"), packed_weight()
    ):
        param = getattr(layer, name)
        assert param.shape == value.shape and param.dtype == value.dtype
        param.data.copy_(value)
    method.process_weights_after_loading(layer)
    return method, layer


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_nvfp4_embedding_matches_dense_lookup(dtype):
    method, layer = embedding_layer(dtype)
    dense = dequantize_nvfp4_cpu(*packed_weight(), dtype=dtype)
    ids = torch.tensor([[0, ROWS - 1, 3], [3, 17, 0]])
    actual = method.embedding(layer, ids)
    assert actual.dtype == dtype
    assert torch.equal(actual, dense[ids])


@pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1", reason="requires the Triton interpreter"
)
def test_nvfp4_embedding_kernel_matches_dense_lookup():
    _, layer = embedding_layer(torch.float16)
    dense = dequantize_nvfp4_cpu(*packed_weight())
    ids = torch.tensor([0, ROWS - 1, 3, 3, 17])
    actual = modelopt._nvfp4_embedding_triton(layer, ids, HIDDEN)
    torch.testing.assert_close(actual, dense[ids], rtol=1e-3, atol=0)


@pytest.mark.parametrize("scales", [[1.0], [1.0, 2.0]])
def test_fp32_layer_expands_w4a16_weights(monkeypatch, scales):
    from vllm.model_executor import parameter

    monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_world_size", lambda: 1)
    config = modelopt.ModelOptNvFp4Config(
        is_checkpoint_nvfp4_serialized=True,
        kv_cache_quant_algo=None,
        exclude_modules=[],
        quant_method="W4A16_NVFP4",
    )
    method = modelopt.ModelOptNvFp4SM70DenseLinearMethod(config)
    layer = torch.nn.Module()
    method.create_weights(
        layer,
        HIDDEN,
        [ROWS // len(scales)] * len(scales),
        HIDDEN,
        ROWS,
        torch.float32,
        weight_loader=lambda *args: None,
    )
    layer.params_dtype = torch.float32
    weight, scale, global_scale = packed_weight()
    layer.weight.data.copy_(weight)
    layer.weight_scale.data.copy_(scale)
    layer.weight_scale_2.data.copy_(global_scale * torch.tensor(scales))
    method.process_weights_after_loading(layer)

    dense = dequantize_nvfp4_cpu(weight, scale, global_scale, dtype=torch.float32)
    # Fused projections can have different global scales.
    dense *= torch.tensor(scales).repeat_interleave(ROWS // len(scales))[:, None]
    x = torch.randn(3, HIDDEN)
    assert set(dict(layer.named_parameters())) == {"weight"}
    assert torch.equal(
        layer.quant_method.apply(layer, x), torch.nn.functional.linear(x, dense)
    )


def test_checkpoint_layer_names_reach_the_fused_modules():
    from vllm.model_executor.models.muse_glimmer import MuseGlimmerForCausalLM

    text = "model.language_model.layers.3."
    vision = "model.vision_tower.layers.5."
    w4a16 = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
    nvfp4 = {"quant_algo": "NVFP4", "group_size": 16}
    mxfp8 = {"quant_algo": "MXFP8"}
    layers = {
        "lm_head": w4a16,
        "model.language_model.embed_tokens": w4a16,
        text + "self_attn.gate_proj": w4a16,
        vision + "attn.proj": mxfp8,
        vision + "mlp.fc1": w4a16,
        vision + "mlp.fc2": mxfp8,
    }
    layers |= {f"{text}self_attn.{p}_proj": w4a16 for p in "qkv"}
    layers |= {f"{text}mlp.{p}_proj": nvfp4 for p in ("gate", "up", "down")}
    layers |= {f"{vision}attn.{p}_proj": mxfp8 for p in "qkv"}
    config = modelopt.ModelOptMixedPrecisionConfig.from_config(
        {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": None,
            "exclude_modules": ["model.vision_adapter.fc1"],
            "quantized_layers": layers,
        }
    )
    config.packed_modules_mapping = dict(MuseGlimmerForCausalLM.packed_modules_mapping)
    config.apply_vllm_mapper(MuseGlimmerForCausalLM.hf_to_vllm_mapper)

    expected = {
        "lm_head": "W4A16_NVFP4",
        "model.embed_tokens": "W4A16_NVFP4",
        "model.layers.3.self_attn.qkv_proj": "W4A16_NVFP4",
        # The attention output gate, not the fused MLP gate/up projection.
        "model.layers.3.self_attn.output_gate_proj": "W4A16_NVFP4",
        "model.layers.3.mlp.gate_up_proj": "NVFP4",
        "model.layers.3.mlp.down_proj": "NVFP4",
        "vision_encoder.transformer.5.attn.qkv_proj": "MXFP8",
        "vision_encoder.transformer.5.attn.o_proj": "MXFP8",
        "vision_encoder.transformer.5.mlp.c_fc": "W4A16_NVFP4",
        "vision_encoder.transformer.5.mlp.c_proj": "MXFP8",
        "vision_adapter.c_fc": None,
    }
    assert {name: config._resolve_quant_algo(name) for name in expected} == expected
