# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
from unittest.mock import MagicMock

import pytest

from vllm.config.ec_transfer import ECTransferConfig
from vllm.config.kv_transfer import KVTransferConfig
from vllm.config.model import ModelConfig
from vllm.config.multimodal import MultiModalConfig
from vllm.config.vllm import VllmConfig
from vllm.v1.attention.backends.registry import AttentionBackendEnum


def test_mm_encoder_attn_backend_str_conversion():
    config = MultiModalConfig(mm_encoder_attn_backend="FLASH_ATTN")
    assert config.mm_encoder_attn_backend == AttentionBackendEnum.FLASH_ATTN


def test_mm_encoder_attn_backend_invalid():
    with pytest.raises(ValueError):
        MultiModalConfig(mm_encoder_attn_backend="not_a_backend")


def test_mm_encoder_attn_backend_hash_updates():
    base_hash = MultiModalConfig().compute_hash()
    overridden_hash = MultiModalConfig(
        mm_encoder_attn_backend=AttentionBackendEnum.FLASH_ATTN
    ).compute_hash()
    assert base_hash != overridden_hash


def test_language_model_only_does_not_affect_mm_hash():
    """language_model_only does not affect the ViT computation graph,
    so it should not change the multimodal config hash."""
    base_hash = MultiModalConfig().compute_hash()
    lm_only_hash = MultiModalConfig(language_model_only=True).compute_hash()
    assert base_hash == lm_only_hash


def test_language_model_only_affects_model_hash():
    """language_model_only affects the LM computation graph,
    so it should change the model config hash."""
    model = "llava-hf/llava-1.5-7b-hf"
    base_hash = ModelConfig(model).compute_hash()
    lm_only_hash = ModelConfig(model, language_model_only=True).compute_hash()
    assert base_hash != lm_only_hash


def test_mm_encoder_fp8_scale_path_requires_fp8():
    with pytest.raises(ValueError, match="mm_encoder_attn_dtype"):
        MultiModalConfig(mm_encoder_fp8_scale_path="/tmp/scales.json")


def test_mm_encoder_attn_dtype_hash_updates(tmp_path):
    scale_file = tmp_path / "scales.json"
    scale_file.write_text("{}")
    base_hash = MultiModalConfig().compute_hash()
    fp8_hash = MultiModalConfig(mm_encoder_attn_dtype="fp8").compute_hash()
    fp8_static_hash = MultiModalConfig(
        mm_encoder_attn_dtype="fp8",
        mm_encoder_fp8_scale_path=str(scale_file),
    ).compute_hash()
    assert base_hash != fp8_hash
    assert fp8_hash != fp8_static_hash


def test_merge_mm_processor_kwargs_scoped_precedence():
    configured = {
        "size": {
            "shortest_edge": 64,
            "longest_edge": 512,
        },
        "do_resize": True,
        "padding": False,
        "images_kwargs": {
            "size": {"longest_edge": 1024},
            "do_resize": False,
        },
        "videos_kwargs": {
            "size": {"longest_edge": 2048},
        },
    }
    inference = {
        "size": {"shortest_edge": 128},
        "do_resize": True,
        "images_kwargs": {
            "size": {"shortest_edge": 256},
        },
    }

    config = MultiModalConfig(
        mm_processor_kwargs=configured,
    )

    assert config.merge_mm_processor_kwargs(inference) == {
        "size": {
            "shortest_edge": 128,
            "longest_edge": 512,
        },
        "do_resize": True,
        "padding": False,
        "images_kwargs": {
            "size": {
                "shortest_edge": 256,
                "longest_edge": 1024,
            },
            "do_resize": True,
        },
        "videos_kwargs": {
            "size": {
                "shortest_edge": 128,
                "longest_edge": 2048,
            },
        },
    }


def test_merge_mm_processor_kwargs_mapping_vs_replacement():
    config = MultiModalConfig(
        mm_processor_kwargs={
            "size": {"shortest_edge": 64},
            "images_kwargs": {"size": {"longest_edge": 1024}},
        },
    )

    assert config.merge_mm_processor_kwargs({"size": 7}) == {
        "size": 7,
        "images_kwargs": {"size": 7},
    }
    assert config.merge_mm_processor_kwargs({"size": {}}) == {
        "size": {"shortest_edge": 64},
        "images_kwargs": {
            "size": {
                "shortest_edge": 64,
                "longest_edge": 1024,
            },
        },
    }


_EMPTY_IMAGE_SCOPE_KWARGS: tuple[dict[str, object], ...] = (
    {},
    {"images_kwargs": None},
    {"images_kwargs": {}},
)


@pytest.mark.parametrize("configured", _EMPTY_IMAGE_SCOPE_KWARGS)
@pytest.mark.parametrize("inference", _EMPTY_IMAGE_SCOPE_KWARGS)
def test_merge_mm_processor_kwargs_empty_scopes_are_absent(
    configured: dict[str, object],
    inference: dict[str, object],
):
    config = MultiModalConfig(
        mm_processor_kwargs=configured,
    )

    assert config.merge_mm_processor_kwargs(inference) == {}


@pytest.mark.parametrize("empty_inference", _EMPTY_IMAGE_SCOPE_KWARGS)
def test_merge_mm_processor_kwargs_empty_inference_scope_preserves_config_merge(
    empty_inference: dict[str, object],
):
    config = MultiModalConfig(
        mm_processor_kwargs={
            "images_kwargs": {
                "size": {
                    "shortest_edge": 64,
                    "longest_edge": 512,
                },
            },
        },
    )
    inference = {
        "size": {"shortest_edge": 128},
        **empty_inference,
    }

    assert config.merge_mm_processor_kwargs(inference) == {
        "size": {"shortest_edge": 128},
        "images_kwargs": {
            "size": {
                "shortest_edge": 128,
                "longest_edge": 512,
            },
        },
    }


@pytest.mark.parametrize("empty_config", _EMPTY_IMAGE_SCOPE_KWARGS)
def test_merge_mm_processor_kwargs_empty_config_scope_allows_inference_merge(
    empty_config: dict[str, object],
):
    config = MultiModalConfig(
        mm_processor_kwargs={
            "size": {"longest_edge": 512},
            **empty_config,
        },
    )

    assert config.merge_mm_processor_kwargs(
        {
            "size": {"shortest_edge": 128},
            "images_kwargs": {"size": {"longest_edge": 1024}},
        }
    ) == {
        "size": {
            "shortest_edge": 128,
            "longest_edge": 512,
        },
        "images_kwargs": {
            "size": {
                "shortest_edge": 128,
                "longest_edge": 1024,
            },
        },
    }


@pytest.mark.parametrize("non_mapping_scope", [False, 0, "", [], 123])
def test_merge_mm_processor_kwargs_falsey_non_mapping_scopes_are_not_empty(
    non_mapping_scope: object,
):
    config = MultiModalConfig(
        mm_processor_kwargs={"images_kwargs": non_mapping_scope},
    )

    for empty_inference in _EMPTY_IMAGE_SCOPE_KWARGS:
        assert config.merge_mm_processor_kwargs(empty_inference) == {
            "images_kwargs": non_mapping_scope
        }


@pytest.mark.parametrize(
    ("configured_scope", "inference_scope", "expected_scope"),
    [
        (123, {"size": {"shortest_edge": 128}}, {"size": {"shortest_edge": 128}}),
        ({"size": {"shortest_edge": 64}}, 123, 123),
        (123, 456, 456),
    ],
)
def test_merge_mm_processor_kwargs_non_mapping_scope_precedence(
    configured_scope: object,
    inference_scope: object,
    expected_scope: object,
):
    config = MultiModalConfig(
        mm_processor_kwargs={"images_kwargs": configured_scope},
    )

    merged = config.merge_mm_processor_kwargs({"images_kwargs": inference_scope})

    assert merged["images_kwargs"] == expected_scope


def test_merge_mm_processor_kwargs_none_leaf_is_explicit():
    config = MultiModalConfig()

    assert config.merge_mm_processor_kwargs({"images_kwargs": {"do_resize": None}}) == {
        "images_kwargs": {"do_resize": None}
    }


def test_merge_mm_processor_kwargs_ownership():
    configured: dict[str, object] = {
        "images_kwargs": {
            "size": {"shortest_edge": 64},
        },
    }
    inference: dict[str, object] = {
        "images_kwargs": {
            "size": {"longest_edge": 1024},
        },
    }
    configured_before = copy.deepcopy(configured)
    inference_before = copy.deepcopy(inference)

    config = MultiModalConfig(mm_processor_kwargs=configured)
    merged = config.merge_mm_processor_kwargs(inference)

    assert configured == configured_before
    assert inference == inference_before
    assert config.mm_processor_kwargs == configured_before

    images_kwargs = merged["images_kwargs"]
    assert isinstance(images_kwargs, dict)
    size = images_kwargs["size"]
    assert isinstance(size, dict)
    size["shortest_edge"] = 999

    assert configured == configured_before
    assert inference == inference_before
    assert config.mm_processor_kwargs == configured_before


@pytest.mark.parametrize(
    ("role", "language_model_only", "enable_mm_embeds", "expected"),
    [
        ("kv_consumer", False, False, True),
        # Text-only P/D decode: no MM infrastructure.
        ("kv_consumer", True, False, False),
        # EPD decode that skips the encoder but still takes embeddings.
        ("kv_consumer", True, True, True),
        ("ec_consumer", True, False, True),
    ],
)
def test_consumer_resolves_mm_embedding_inputs(
    role: str, language_model_only: bool, enable_mm_embeds: bool, expected: bool
):
    mm_config = MultiModalConfig(
        language_model_only=language_model_only, enable_mm_embeds=enable_mm_embeds
    )
    model_config = MagicMock(spec=ModelConfig)
    model_config.multimodal_config = mm_config
    vllm_config = MagicMock(spec=VllmConfig)
    vllm_config.model_config = model_config
    vllm_config.ec_transfer_config = (
        ECTransferConfig(ec_connector="ECExampleConnector", ec_role=role)
        if role == "ec_consumer"
        else None
    )
    vllm_config.kv_transfer_config = (
        KVTransferConfig(kv_connector="ExampleConnector", kv_role=role)
        if role == "kv_consumer"
        else None
    )

    VllmConfig._resolve_mm_embedding_inputs(vllm_config)

    assert mm_config.allow_missing_mm_embeddings is expected
    assert mm_config.enable_mm_embeds is expected
