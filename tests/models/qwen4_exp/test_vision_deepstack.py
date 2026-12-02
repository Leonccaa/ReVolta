# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp vision exports omit deepstack unless explicitly configured."""

import json
from contextlib import nullcontext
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
from vllm.distributed import parallel_state
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
from vllm.distributed.ec_transfer.ec_connector.example_connector import (
    ECExampleConnector,
    ECExampleConnectorMetadata,
    MMMeta,
)
from vllm.model_executor.model_loader import default_loader
from vllm.model_executor.models import qwen3_vl as vision
from vllm.models.qwen4_exp.config import Qwen4ExpConfig, Qwen4ExpVisionConfig
from vllm.models.qwen4_exp.nvidia import model
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldConfig,
    MultiModalKwargsItems,
    PlaceholderRange,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.worker.gpu import ec_connector


@pytest.mark.parametrize("indexes", [None, [], [0, 1]])
def test_vision_merger_weights_follow_explicit_indexes(monkeypatch, indexes):
    kwargs = {} if indexes is None else {"deepstack_visual_indexes": indexes}
    config = Qwen4ExpConfig(
        vision_config=dict(
            depth=0,
            hidden_size=16,
            intermediate_size=32,
            num_heads=2,
            out_hidden_size=16,
            patch_size=2,
            temporal_patch_size=1,
            num_position_embeddings=16,
            **kwargs,
        )
    )
    expected = [] if indexes is None else indexes
    assert config.vision_config.deepstack_visual_indexes == expected
    restored = Qwen4ExpConfig.from_dict(config.to_dict())
    assert restored.vision_config.deepstack_visual_indexes == expected

    monkeypatch.setattr(
        vision.parallel_state, "get_tp_group", lambda: NS(world_size=1, rank_in_group=0)
    )
    monkeypatch.setattr(vision, "get_vit_attn_backend", lambda **_: None)
    vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    with set_current_vllm_config(vllm_config):
        tower = vision.Qwen3_VisionTransformer(config.vision_config)
    assert len(tower.deepstack_merger_list) == len(expected)
    keys = tower.state_dict().keys()
    assert any(key.startswith("merger.") for key in keys)
    assert any(key.startswith("deepstack_merger_list.") for key in keys) == bool(
        expected
    )
    assert tower.out_hidden_size == 16 * (1 + len(expected))


def test_qwen4_vision_default_does_not_inherit_qwen3_deepstack():
    assert Qwen4ExpVisionConfig().deepstack_visual_indexes == []


def test_multimodal_wrapper_accepts_vision_config_without_deepstack(monkeypatch):
    hf_config = pytest.importorskip(
        "transformers.models.qwen4_exp.configuration_qwen4_exp"
    )
    config = Qwen4ExpConfig(vision_config=hf_config.Qwen4ExpVisionConfig())
    assert not hasattr(config.vision_config, "deepstack_visual_indexes")
    cls = model.Qwen4ExpForConditionalGeneration
    monkeypatch.setattr(cls, "_mark_tower_model", lambda *a: nullcontext())
    monkeypatch.setattr(cls, "_mark_language_model", lambda *a: nullcontext())
    monkeypatch.setattr(cls, "set_moe_parameters", lambda *a: None)
    monkeypatch.setattr(model, "cached_tokenizer_from_config", lambda _: None)
    monkeypatch.setattr(model, "get_pp_group", lambda: NS(is_first_rank=True))
    monkeypatch.setattr(model, "Qwen3_VisionTransformer", lambda *a, **kw: nn.Module())
    monkeypatch.setattr(
        model,
        "Qwen4ExpForCausalLM",
        lambda **kw: NS(model=NS(layers=[]), make_empty_intermediate_tensors=None),
    )
    vllm_config = NS(
        quant_config=None,
        is_encoder_only=False,
        is_ec_consumer_only=False,
        model_config=NS(
            hf_config=config,
            multimodal_config=NS(
                language_model_only=False,
                mm_encoder_tp_mode="data",
                video_pruning_rate=0.0,
                is_multimodal_pruning_enabled=lambda: False,
            ),
        ),
    )
    wrapper = cls(vllm_config=vllm_config)
    assert not wrapper.use_deepstack
    assert wrapper.deepstack_num_level == 0
    assert wrapper.multiscale_dim == 0


def _epd_config(tmp_path, role, *, encoder_only=False, deepstack_indexes=()):
    config = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        scheduler_config=SchedulerConfig(
            max_num_seqs=1,
            max_num_batched_tokens=8,
            max_model_len=8,
            is_encoder_decoder=False,
        ),
        ec_transfer_config=ECTransferConfig(
            ec_connector="ECExampleConnector",
            ec_role=role,
            ec_connector_extra_config={"shared_storage_path": str(tmp_path)},
        ),
    )
    config.model_config = NS(
        hf_config=Qwen4ExpConfig(
            text_config={"hidden_size": 4, "ple_embed_dim": 16},
            vision_config={
                "out_hidden_size": 4,
                "spatial_merge_size": 2,
                "deepstack_visual_indexes": list(deepstack_indexes),
            },
        ),
        multimodal_config=MultiModalConfig(mm_encoder_only=encoder_only),
        model=str(tmp_path),
        dtype=torch.float32,
        architecture="Qwen4ExpForConditionalGeneration",
        revision=None,
        quantization=None,
        is_moe=True,
    )
    return config


def test_epd_consumer_merges_external_embedding_without_vision_tower(
    monkeypatch, tmp_path
):
    config = _epd_config(tmp_path, "ec_consumer", deepstack_indexes=(0,))
    monkeypatch.setattr(model, "cached_tokenizer_from_config", lambda _: None)
    monkeypatch.setattr(model, "get_pp_group", lambda: NS(is_first_rank=True))
    vision_constructor = Mock(side_effect=AssertionError("consumer constructed ViT"))
    monkeypatch.setattr(model, "Qwen3_VisionTransformer", vision_constructor)
    lm = nn.Embedding(8, 4)
    lm.embed_input_ids = lm.forward
    lm.make_empty_intermediate_tensors = None
    lm.model = NS(layers=[], _kv_cache_dtype="auto")
    lm.vllm_config = config
    monkeypatch.setattr(model, "Qwen4ExpForCausalLM", lambda **_: lm)
    consumer = model.Qwen4ExpForConditionalGeneration(vllm_config=config)
    vision_constructor.assert_not_called()
    assert (
        consumer.load_weights(
            [
                ("model.visual.weight", torch.ones(4)),
                ("model.language_model.unused.mtp.weight", torch.ones(4)),
            ]
        )
        == set()
    )

    producer_connector = ECExampleConnector(
        _epd_config(tmp_path, "ec_producer"), ECConnectorRole.WORKER
    )
    image_embedding = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    producer_connector.save_caches({"image": image_embedding}, "image")
    connector = ECExampleConnector(config, ECConnectorRole.WORKER)
    metadata = ECExampleConnectorMetadata()
    metadata.add_mm_data(MMMeta.make_meta("image", 4))
    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.ec_connector_metadata = metadata
    monkeypatch.setattr(ec_connector, "get_ec_transfer", lambda: connector)
    cache: dict[str, torch.Tensor] = {}
    transfer = ec_connector.ActiveECConnector(cache)

    input_ids = torch.tensor([1, 0, 0, 0, 0, 2])
    is_mm = torch.tensor([False, True, True, True, True, False])
    with transfer.maybe_get_output(scheduler_output):
        merged = consumer.embed_input_ids(
            input_ids, [cache["image"]], is_multimodal=is_mm
        )
    torch.testing.assert_close(merged[is_mm], image_embedding[:, :4])
    torch.testing.assert_close(merged[~is_mm], lm(input_ids[~is_mm]))
    torch.testing.assert_close(
        consumer.deepstack_input_embeds[0][:6][is_mm], image_embedding[:, 4:]
    )

    fields = MultiModalKwargsItems.from_hf_inputs(
        {"image_grid_thw": torch.tensor([[1, 4, 4]])},
        {"image_grid_thw": MultiModalFieldConfig.batched("image")},
    )
    feature = MultiModalFeatureSpec(
        data=fields["image"][0],
        modality="image",
        identifier="image",
        mm_position=PlaceholderRange(offset=1, length=4),
    )
    positions, delta = consumer.get_mrope_input_positions(input_ids.tolist(), [feature])
    assert positions.tolist() == [
        [0, 1, 1, 1, 1, 3],
        [0, 1, 1, 2, 2, 3],
        [0, 1, 2, 1, 2, 3],
    ]
    assert delta == -2


def test_epd_producer_skips_decoder_and_language_only_shards(monkeypatch, tmp_path):
    config = _epd_config(tmp_path, "ec_producer", encoder_only=True)
    monkeypatch.setattr(model, "cached_tokenizer_from_config", lambda _: None)
    monkeypatch.setattr(
        model, "Qwen3_VisionTransformer", lambda *_, **kw: nn.Linear(2, 2)
    )
    lm_constructor = Mock(side_effect=AssertionError("producer constructed LM"))
    monkeypatch.setattr(model, "Qwen4ExpForCausalLM", lm_constructor)
    producer = model.Qwen4ExpForConditionalGeneration(vllm_config=config)
    lm_constructor.assert_not_called()
    assert list(dict(producer.named_parameters())) == ["visual.weight", "visual.bias"]

    shards = {
        "model-1.safetensors": {
            "model.language_model.embed_tokens.weight": torch.zeros(2, 2)
        },
        "model-2.safetensors": {
            "model.visual.weight": torch.ones(2, 2),
            "lm_head.weight": torch.zeros(2, 2),
        },
        "model-3.safetensors": {"model.visual.bias": torch.ones(2)},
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
    torch.testing.assert_close(producer.visual.weight, torch.ones(2, 2))
    torch.testing.assert_close(producer.visual.bias, torch.ones(2))


def test_epd_producer_embeds_markers_in_pruned_video(monkeypatch, tmp_path):
    config = _epd_config(tmp_path, "ec_producer", deepstack_indexes=(0,))
    config.model_config.multimodal_config = MultiModalConfig(
        limit_per_prompt={"image": 0, "video": 1}, video_pruning_rate=0.5
    )
    hf_config = config.model_config.hf_config
    hf_config.text_config.vocab_size = 8
    hf_config.vision_start_token_id = 1
    hf_config.vision_end_token_id = 2
    hf_config.video_token_id = 3
    monkeypatch.setattr(
        parallel_state,
        "_TP",
        NS(world_size=1, rank_in_group=0, all_reduce=lambda x: x),
    )
    tokenizer = NS(encode=lambda text, **_: [4 if text == "<0.0 seconds>" else 5])
    monkeypatch.setattr(model, "cached_tokenizer_from_config", lambda _: tokenizer)
    video_features = torch.arange(16, dtype=torch.float32).reshape(2, 8)
    monkeypatch.setattr(
        model,
        "Qwen3_VisionTransformer",
        lambda *_, **__: Mock(
            return_value=video_features, dtype=torch.float32, spatial_merge_size=2
        ),
    )

    with set_current_vllm_config(config), torch.inference_mode():
        producer = model.Qwen4ExpForConditionalGeneration(vllm_config=config)
        weight_name = "model.language_model.embed_tokens.weight"
        weight = torch.arange(32, dtype=torch.float32).reshape(8, 4)
        assert not producer.skip_checkpoint_weight(weight_name)
        assert producer.load_weights([(weight_name, weight)]) == {
            "marker_embed_tokens.weight"
        }
        (encoded,) = producer.embed_multimodal(
            pixel_values_videos=torch.zeros(8, 4),
            video_grid_thw=torch.tensor([[2, 2, 2]]),
            timestamps=[[0.0, 1.0]],
        )

    assert encoded.shape == (7, 13)
    is_video = encoded[:, -1].bool()
    torch.testing.assert_close(encoded[~is_video, :4], weight[[4, 1, 2, 5, 1, 2]])
    torch.testing.assert_close(encoded[is_video, :8], video_features[:1])
