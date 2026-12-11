# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker copy of new multimodal requests on an EC consumer without a ViT.

Such a consumer loads every encoding through the EC connector, so the first
scheduler output of a request must not carry the item pixels to the workers.
The scheduler's own request and every other deployment keep them.
"""

from unittest.mock import patch

import pytest
import torch

from vllm.config import ECTransferConfig
from vllm.model_executor.models.qwen2_vl import _create_qwen2vl_field_factory
from vllm.multimodal.inputs import MultiModalKwargsItems, PlaceholderRange
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager

from .utils import create_requests, create_scheduler

pytestmark = pytest.mark.cpu_test

ROWS = 1900  # LLM rows per image: grid 1 x 76 x 100 with 2 x 2 merge.
NUM_ITEMS = 8


def first_new_request(monkeypatch, tmp_path, no_vit, encoding_lane=None):
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    # The OPT fixture stands in for a consumer model with or without a ViT.
    with patch(
        "vllm.v1.core.sched.scheduler.consumer_cannot_encode_locally",
        return_value=no_vit,
    ):
        scheduler = create_scheduler(
            max_model_len=16384,
            max_num_batched_tokens=1024,
            use_ec_connector=ECTransferConfig(
                ec_connector="ECExampleConnector",
                ec_role="ec_consumer",
                ec_connector_extra_config={"shared_storage_path": str(tmp_path)},
            ),
        )
    scheduler.max_num_encoder_input_tokens = 16384
    scheduler.encoder_cache_manager = EncoderCacheManager(cache_size=16384)
    (request,) = create_requests(
        1,
        num_tokens=12 + NUM_ITEMS * (ROWS + 2) + 8,
        mm_hashes_list=[[f"image-{j}" for j in range(NUM_ITEMS)]],
        mm_positions=[
            [PlaceholderRange(12 + j * (ROWS + 2), ROWS) for j in range(NUM_ITEMS)]
        ],
    )
    for i, feature in enumerate(request.mm_features):
        hf_input = {
            "image_grid_thw": torch.tensor([[1, 76, 100]]),
            "pixel_values": torch.full((7600, 1536), float(i)),
        }
        fields = _create_qwen2vl_field_factory(2)(hf_input)
        feature.data = MultiModalKwargsItems.from_hf_inputs(hf_input, fields)["image"][
            0
        ]
    if encoding_lane is not None:
        _add_encoding_lane(monkeypatch, scheduler, running=encoding_lane)
    scheduler.add_request(request)
    (new_request,) = scheduler.schedule().scheduled_new_reqs
    return request, new_request


def _add_encoding_lane(monkeypatch, scheduler, running):
    """A lane that is the instance's encoder (lane_encodes_for_main) and has
    already written this request's outputs to the host region; ``running``
    False: EngineCore dropped it after start-up."""
    from vllm.config import PrefillLaneConfig
    from vllm.v1.core.sched.lane import PrefillLaneScheduler

    config = PrefillLaneConfig(enabled=True, multimodal=True)
    config.resolve({})
    scheduler.vllm_config.prefill_lane_config = config
    lane = PrefillLaneScheduler(
        scheduler.vllm_config,
        mamba_align=False,
        mamba_state_block_size=16,
        use_eagle=False,
    )
    lane.encodes_to_host = True
    # The prompt is left to the main path; its outputs are in the region.
    monkeypatch.setattr(lane, "admit", lambda *_: None)
    monkeypatch.setattr(lane, "encode_first", lambda *_: False)
    scheduler.lane = lane if running else None
    if running:
        monkeypatch.setattr(scheduler.ec_connector, "has_cache_item", lambda *_: True)


def test_consumer_without_vit_sends_workers_no_pixels(monkeypatch, tmp_path):
    request, new_request = first_new_request(monkeypatch, tmp_path, no_vit=True)
    assert all("pixel_values" not in f.data for f in new_request.mm_features)
    # The scheduler's request keeps the pixels.
    assert all("pixel_values" in f.data for f in request.mm_features)
    for original, slim in zip(request.mm_features, new_request.mm_features):
        assert slim.identifier == original.identifier
        assert slim.mm_hash == original.mm_hash
        assert slim.modality == original.modality
        assert slim.mm_position == original.mm_position
        assert torch.equal(
            slim.data["image_grid_thw"].data, original.data["image_grid_thw"].data
        )


def test_consumer_with_vit_sends_workers_pixels(monkeypatch, tmp_path):
    request, new_request = first_new_request(monkeypatch, tmp_path, no_vit=False)
    assert new_request.mm_features is request.mm_features
    assert all("pixel_values" in f.data for f in new_request.mm_features)


@pytest.mark.parametrize("running", [True, False])
def test_main_path_workers_get_no_pixels_while_the_lane_encodes(
    monkeypatch, tmp_path, running
):
    """While the lane is the instance's encoder only lane jobs, which carry
    their own request data, encode: the main path's workers keep no pixels
    (their encoder cache holds the features until the request ends). Once the
    lane is dropped the main path encodes and gets them again."""
    request, new_request = first_new_request(
        monkeypatch, tmp_path, no_vit=False, encoding_lane=running
    )
    assert all("pixel_values" in f.data for f in request.mm_features)
    if running:
        assert all("pixel_values" not in f.data for f in new_request.mm_features)
        for original, slim in zip(request.mm_features, new_request.mm_features):
            assert slim.mm_position == original.mm_position
            assert "image_grid_thw" in slim.data
    else:
        assert new_request.mm_features is request.mm_features
