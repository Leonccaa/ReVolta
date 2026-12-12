# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from vllm.config import LoadConfig
from vllm.entrypoints.cli import extract_encoder
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader


@pytest.mark.parametrize(
    "architecture",
    ["Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration"],
)
def test_qwen4_filter_keeps_marker_table_only_for_video_pruning(architecture):
    names = [
        "model.visual.blocks.0.attn.qkv.weight",
        "model.language_model.embed_tokens.weight",
        "model.language_model.layers.0.mlp.gate.weight",
        "lm_head.weight",
    ]
    plain = extract_encoder.encoder_weight_filter(architecture, video_pruning=False)
    pruning = extract_encoder.encoder_weight_filter(architecture, video_pruning=True)
    assert [plain(n) for n in names] == [True, False, False, False]
    assert [pruning(n) for n in names] == [True, True, False, False]


def test_extracted_hy4_checkpoint_is_loaded_from_its_own_index(monkeypatch, tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text("{}")
    (source / "tokenizer.json").write_text("{}")
    mixed = {
        "vit.layers.0.weight": torch.arange(6, dtype=torch.bfloat16).reshape(2, 3),
        "model.layers.0.weight": torch.ones(2),
    }
    text = {"model.embed_tokens.weight": torch.ones(4, 2)}
    tower = {"vit.perceive.proj.weight": torch.arange(4, dtype=torch.int32)}
    shards = {"a.safetensors": mixed, "b.safetensors": text, "c.safetensors": tower}
    weight_map = {}
    for filename, tensors in shards.items():
        save_file(tensors, source / filename)
        weight_map.update(dict.fromkeys(tensors, filename))
    (source / extract_encoder.INDEX_FILE).write_text(
        json.dumps({"weight_map": weight_map})
    )
    monkeypatch.setattr(
        "vllm.transformers_utils.config.get_config",
        lambda *_, **__: SimpleNamespace(
            architectures=["HYV4FlashVLForConditionalGeneration"]
        ),
    )

    destination = tmp_path / "encoder"
    extract_encoder.extract_encoder_checkpoint(source, destination)

    assert sorted(p.name for p in destination.iterdir()) == [
        "config.json",
        extract_encoder.ENCODER_FILE,
        extract_encoder.INDEX_FILE,
        "tokenizer.json",
    ]
    encoder = load_file(destination / extract_encoder.ENCODER_FILE)
    assert encoder.keys() == {"vit.layers.0.weight", "vit.perceive.proj.weight"}
    torch.testing.assert_close(
        encoder["vit.layers.0.weight"], mixed["vit.layers.0.weight"]
    )
    torch.testing.assert_close(
        encoder["vit.perceive.proj.weight"], tower["vit.perceive.proj.weight"]
    )
    _, files, _, _ = DefaultModelLoader(LoadConfig())._prepare_weights(
        str(destination),
        None,
        None,
        True,
        None,
        skip_weight=lambda name: not name.startswith("vit."),
    )
    assert [f.rsplit("/", 1)[1] for f in files] == [extract_encoder.ENCODER_FILE]
