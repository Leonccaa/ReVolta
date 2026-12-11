# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Startup shape checks of Hy4 Flash (upstream #68296/#69013, trimmed).

`HYV4FlashConfig.check_flash_config` runs from `HYV4FlashForCausalLMConfig`,
after `--hf-overrides` are applied. The rule tests call it directly; the
startup tests build a real `ModelConfig` from the checkpoint metadata.
"""

import os

import pytest

from vllm.models.hy_v4_flash.configs import HYV4FlashConfig

pytestmark = pytest.mark.skip_global_cleanup


@pytest.mark.parametrize(
    "overrides,reason",
    [
        # The shared top-k buffer is narrower than one row of the IndexPool.
        ({"index_topk": 1024}, "cannot hold the IndexPool"),
        ({"compressed_indexer_group_topk": 1024}, "cannot hold the IndexPool"),
        ({"compressed_indexer_compress_ratio": 8}, "cannot hold the IndexPool"),
        # A window layer writes more keys than the buffer holds.
        ({"sliding_window": 4096}, "sliding_window=4096"),
        ({"engram_layer_ids": [2], "enable_ihc": False}, "requires enable_ihc"),
    ],
)
def test_rejects_unsupported_shape(overrides, reason):
    config = HYV4FlashConfig(**overrides)
    with pytest.raises(ValueError, match=reason):
        config.check_flash_config()


def test_construction_alone_does_not_reject():
    """The rules belong to startup, not to loading a config object."""
    HYV4FlashConfig(index_topk=1024, enable_ihc=False, engram_layer_ids=[2])


def test_defaults_and_reduced_test_shape_pass():
    HYV4FlashConfig().check_flash_config()
    HYV4FlashConfig(
        num_hidden_layers=3,
        sliding_window=3,
        compressed_indexer_compress_ratio=2,
        compressed_indexer_group_topk=2,
        engram_layer_ids=[2],
    ).check_flash_config()


def _model_config(**kwargs):
    path = os.environ.get("HYV4_FLASH_CHECKPOINT_METADATA", "")
    if not path:
        pytest.skip(
            "set HYV4_FLASH_CHECKPOINT_METADATA to the checkpoint metadata directory"
        )
    from vllm.config import ModelConfig

    return ModelConfig(
        model=path, tokenizer=path, max_model_len=1024, enforce_eager=True, **kwargs
    )


def test_checkpoint_passes_startup_check():
    text = _model_config().hf_text_config
    assert text.index_topk == 2048 and text.sliding_window == 512
    assert text.engram_layer_ids == [2, 12, 22, 32] and text.enable_ihc


@pytest.mark.parametrize(
    "hf_overrides,reason",
    [
        ({"index_topk": 1024}, "cannot hold the IndexPool"),
        ({"enable_ihc": False}, "requires enable_ihc"),
    ],
)
def test_startup_checks_after_hf_overrides(hf_overrides, reason):
    with pytest.raises(ValueError, match=reason):
        _model_config(hf_overrides=hf_overrides)
