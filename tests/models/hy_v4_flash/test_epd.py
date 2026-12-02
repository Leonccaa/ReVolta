# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hy4 VL encoder disaggregation through the example EC connector."""

import json
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from vllm.config import (
    DeviceConfig,
    ECTransferConfig,
    LoadConfig,
    MultiModalConfig,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
from vllm.distributed.ec_transfer.ec_connector.example_connector import (
    ECExampleConnector,
    ECExampleConnectorMetadata,
    MMMeta,
)
from vllm.model_executor.model_loader import default_loader
from vllm.models.hy_v4_flash.configs import HYV4FlashVLConfig
from vllm.models.hy_v4_flash.nvidia import vl_model
from vllm.models.hy_v4_flash.nvidia.engram import FlashNgramHashState
from vllm.models.hy_v4_flash.nvidia.model import HYV4FlashForCausalLM
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldConfig,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.worker.gpu import ec_connector

pytestmark = pytest.mark.skip_global_cleanup

HIDDEN = 8
IMAGE_START, IMAGE_END, IMAGE, NEWLINE = 40, 41, 42, 43
VIDEO_START, VIDEO_END, VIDEO = 44, 45, 46
HF_CONFIG = HYV4FlashVLConfig(
    text_config=dict(
        vocab_size=64,
        hidden_size=HIDDEN,
        num_hidden_layers=2,
        engram_layer_ids=[1],
        engram_pad_id=0,
        engram_n_head_per_ngram=1,
        engram_n_embed_per_ngram=8,
        engram_layer_head_vocab_sizes={"1": [[17], [19]]},
    ),
    vision_config=dict(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        patch_size=2,
        max_image_size=8,
    ),
    image_start_token_id=IMAGE_START,
    image_end_token_id=IMAGE_END,
    image_token_id=IMAGE,
    image_newline_token_id=NEWLINE,
    video_start_token_id=VIDEO_START,
    video_end_token_id=VIDEO_END,
    video_token_id=VIDEO,
)


class _TextModel(nn.Module):
    """Text embedding and Engram hash state standing in for the MoE model."""

    skip_checkpoint_weight = staticmethod(HYV4FlashForCausalLM.skip_checkpoint_weight)

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        text_config = vllm_config.model_config.hf_config.text_config
        self.embed_tokens = nn.Embedding(text_config.vocab_size, HIDDEN)
        self.embed_tokens.weight.data.copy_(
            torch.randn(text_config.vocab_size, HIDDEN, generator=_gen(3))
        )
        self.model = NS(engram_hash=FlashNgramHashState(text_config, dummy=True))
        self.token_lookback_depth = 2

    def embed_input_ids(self, input_ids):
        return self.embed_tokens(input_ids)

    def load_weights(self, weights):
        return {name for name, _ in weights}


def _gen(seed):
    return torch.Generator().manual_seed(seed)


def _config(tmp_path, role=None, *, encoder_only=False):
    config = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        scheduler_config=SchedulerConfig(
            max_num_seqs=1,
            max_num_batched_tokens=64,
            max_model_len=64,
            is_encoder_decoder=False,
        ),
        ec_transfer_config=None
        if role is None
        else ECTransferConfig(
            ec_connector="ECExampleConnector",
            ec_role=role,
            ec_connector_extra_config={"shared_storage_path": str(tmp_path / "ec")},
        ),
    )
    mm_config = MultiModalConfig(mm_encoder_only=encoder_only)
    config.model_config = NS(
        hf_config=HF_CONFIG,
        multimodal_config=mm_config,
        get_multimodal_config=lambda: mm_config,
        model=str(tmp_path),
        revision=None,
        quantization=None,
        is_moe=True,
    )
    config.kernel_config.ir_op_priority.rms_norm = ["native"]
    return config


def _build(config, monkeypatch):
    monkeypatch.setattr(vl_model, "HYV4FlashForCausalLM", _TextModel)
    with set_current_vllm_config(config):
        return vl_model.HYV4FlashVLForConditionalGeneration(vllm_config=config)


def _random_vision(model):
    generator = _gen(11)
    for parameter in model.visual.parameters():
        parameter.data.uniform_(-0.2, 0.2, generator=generator)


def _feature(modality, grid, identifier):
    key = f"{modality}_grid_thw"
    field = MultiModalFieldConfig.batched(modality, keep_on_cpu=True)
    return MultiModalFeatureSpec(
        data=MultiModalKwargsItem(
            {key: field.build_elems(key, torch.tensor([grid]))[0]}
        ),
        modality=modality,
        identifier=identifier,
        mm_position=PlaceholderRange(offset=0, length=0),
    )


def _request(items):
    """Prompt tokens, MRoPE features and encoder kwargs for (modality, grid)."""
    tokens = [1, 2]
    features = []
    kwargs = []
    for index, (modality, grid) in enumerate(items):
        t, h, w = grid
        count = (h // 2) * (w // 2 + 1)
        if modality == "image":
            tokens += [IMAGE_START, *[IMAGE] * count, IMAGE_END, 3]
        else:
            tokens.append(VIDEO_START)
            for frame in range(t):
                tokens += [4 + frame, IMAGE_START, *[VIDEO] * count, IMAGE_END]
            tokens += [VIDEO_END, 3]
        features.append(_feature(modality, grid, f"{modality}-{index}"))
        pixels = torch.randn(t * h * w, 12, generator=_gen(20 + index))
        if modality == "image":
            kwargs.append(
                {"pixel_values": pixels, "image_grid_thw": torch.tensor([grid])}
            )
        else:
            kwargs.append(
                {"pixel_values_videos": pixels, "video_grid_thw": torch.tensor([grid])}
            )
    return tokens, features, kwargs


def _run_ec(connector, cache, monkeypatch, metadata):
    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.ec_connector_metadata = metadata
    monkeypatch.setattr(ec_connector, "get_ec_transfer", lambda: connector)
    return ec_connector.ActiveECConnector(cache).maybe_get_output(scheduler_output)


@pytest.mark.parametrize(
    "items",
    [
        [("image", (1, 4, 6))],
        [("image", (1, 4, 6)), ("image", (1, 2, 4))],
        [("video", (2, 4, 4))],
    ],
    ids=["image", "multi-image", "video"],
)
@torch.inference_mode()
def test_external_embeddings_match_monolithic(cpu_vllm, monkeypatch, tmp_path, items):
    monolithic = _build(_config(tmp_path), monkeypatch)
    _random_vision(monolithic)
    producer = _build(_config(tmp_path, "ec_producer", encoder_only=True), monkeypatch)
    producer.visual.load_state_dict(monolithic.visual.state_dict())
    consumer_config = _config(tmp_path, "ec_consumer")
    consumer = _build(consumer_config, monkeypatch)
    consumer.language_model.load_state_dict(monolithic.language_model.state_dict())

    tokens, features, kwargs = _request(items)
    expected = [monolithic.embed_multimodal(**item)[0] for item in kwargs]

    # The producer publishes each item's encoder output under its identifier.
    producer_cache: dict[str, torch.Tensor] = {}
    producer_connector = ECExampleConnector(
        _config(tmp_path, "ec_producer", encoder_only=True), ECConnectorRole.WORKER
    )
    with _run_ec(
        producer_connector, producer_cache, monkeypatch, ECExampleConnectorMetadata()
    ):
        for feature, item in zip(features, kwargs):
            (producer_cache[feature.identifier],) = producer.embed_multimodal(**item)

    metadata = ECExampleConnectorMetadata()
    for feature, embedding in zip(features, expected):
        metadata.add_mm_data(MMMeta.make_meta(feature.identifier, len(embedding)))
    cache: dict[str, torch.Tensor] = {}
    connector = ECExampleConnector(consumer_config, ECConnectorRole.WORKER)
    with _run_ec(connector, cache, monkeypatch, metadata):
        received = [cache[feature.identifier] for feature in features]

    input_ids = torch.tensor(tokens)
    is_mm = (input_ids == IMAGE) | (input_ids == VIDEO)
    merged = consumer.embed_input_ids(input_ids, received, is_multimodal=is_mm)
    reference = monolithic.embed_input_ids(input_ids, expected, is_multimodal=is_mm)
    torch.testing.assert_close(merged, reference, rtol=0, atol=0)
    assert not torch.equal(merged[is_mm], consumer.embed_input_ids(input_ids)[is_mm])

    positions, delta = consumer.get_mrope_input_positions(tokens, features)
    ref_positions, ref_delta = monolithic.get_mrope_input_positions(tokens, features)
    assert torch.equal(positions, ref_positions) and delta == ref_delta
    assert delta < 0


def test_consumer_has_no_tower_and_masks_engram(cpu_vllm, monkeypatch, tmp_path):
    tower = Mock(side_effect=AssertionError("consumer constructed the vision tower"))
    monkeypatch.setattr(vl_model, "HYV4VisionTransformer", tower)
    consumer = _build(_config(tmp_path, "ec_consumer"), monkeypatch)
    tower.assert_not_called()
    assert not any(
        name.startswith("visual.") for name, _ in consumer.named_parameters()
    )
    assert consumer.skip_checkpoint_weight("vit.embeddings.patch_embedding.weight")
    assert not consumer.skip_checkpoint_weight("model.embed_tokens.weight")

    hashes = consumer.language_model.model.engram_hash
    ids = torch.tensor([1, IMAGE_START, IMAGE, IMAGE, IMAGE_END, VIDEO, 2])
    metadata = NS(num_actual_tokens=len(ids), query_start_loc=torch.tensor([0, 7]))
    lookback = torch.zeros((1, 2), dtype=torch.int32)
    result = hashes.prepare_hashes(ids.int(), lookback, metadata)
    visual = (ids == IMAGE) | (ids == VIDEO)
    assert (result[:, visual] == -1).all()
    assert (result[:, ~visual] != -1).all()


def test_producer_loads_only_vision_shards(cpu_vllm, monkeypatch, tmp_path):
    text = Mock(side_effect=AssertionError("producer constructed the text model"))
    monkeypatch.setattr(vl_model, "HYV4FlashForCausalLM", text)
    config = _config(tmp_path, "ec_producer", encoder_only=True)
    with set_current_vllm_config(config):
        producer = vl_model.HYV4FlashVLForConditionalGeneration(vllm_config=config)
    text.assert_not_called()
    names = [name for name, _ in producer.named_parameters()]
    assert names and all(name.startswith("visual.") for name in names)

    weights = {
        f"vit.{name}": torch.randn(param.shape, generator=_gen(31))
        for name, param in producer.visual.named_parameters()
    }
    vision = sorted(weights)
    shards = {
        "model-1.safetensors": {
            "model.embed_tokens.weight": torch.zeros(64, HIDDEN),
            "lm_head.weight": torch.zeros(64, HIDDEN),
        },
        "model-2.safetensors": {
            "model.layers.0.mlp.weight": torch.zeros(2),
            **{name: weights[name] for name in vision[:2]},
        },
        "model-3.safetensors": {name: weights[name] for name in vision[2:]},
    }
    for name, shard in shards.items():
        save_file(shard, tmp_path / name)
    index = {
        "weight_map": {
            weight: name for name, shard in shards.items() for weight in shard
        }
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    iterator = Mock(wraps=default_loader.safetensors_weights_iterator)
    monkeypatch.setattr(default_loader, "safetensors_weights_iterator", iterator)
    loader = default_loader.DefaultModelLoader(
        LoadConfig(safetensors_load_strategy="lazy", use_tqdm_on_load=False)
    )
    with set_current_vllm_config(config):
        loader.load_weights(producer, config.model_config)
    assert set(iterator.call_args.args[0]) == {
        str(tmp_path / "model-2.safetensors"),
        str(tmp_path / "model-3.safetensors"),
    }
    for name, param in producer.visual.named_parameters():
        torch.testing.assert_close(param, weights[f"vit.{name}"], rtol=0, atol=0)


def test_monolithic_parameters_unchanged(cpu_vllm, monkeypatch, tmp_path):
    model = _build(_config(tmp_path), monkeypatch)
    names = {name for name, _ in model.named_parameters()}
    vision = {f"visual.{name}" for name, _ in model.visual.named_parameters()}
    assert vision and names == vision | {"language_model.embed_tokens.weight"}
    assert model.language_model.model.engram_hash.visual_token_ids == (IMAGE, VIDEO)
