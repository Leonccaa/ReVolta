# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker copy of new multimodal requests on an EC consumer without a ViT.

Such a consumer loads every encoding through the EC connector, so the first
scheduler output of a request must not carry the item pixels to the workers.
The scheduler's own request and every other deployment keep them.
"""

import pickle
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import safetensors.torch
import torch

from vllm.config import ECTransferConfig
from vllm.model_executor.models.qwen2_vl import _create_qwen2vl_field_factory
from vllm.model_executor.models.qwen3_vl import Qwen3VLForConditionalGeneration
from vllm.multimodal.inputs import MultiModalKwargsItems, PlaceholderRange
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager

from .utils import create_requests, create_scheduler

pytestmark = pytest.mark.cpu_test

ROWS = 1900  # LLM rows per image: grid 1 x 76 x 100 with 2 x 2 merge.
MROPE_CONFIG = SimpleNamespace(
    video_token_id=2,
    vision_start_token_id=3,
    vision_end_token_id=4,
    vision_config=SimpleNamespace(spatial_merge_size=2),
)


def attach_pixels(request):
    for i, feature in enumerate(request.mm_features):
        hf_input = {
            "image_grid_thw": torch.tensor([[1, 76, 100]]),
            "pixel_values": torch.full((7600, 1536), float(i)),
        }
        fields = _create_qwen2vl_field_factory(2)(hf_input)
        feature.data = MultiModalKwargsItems.from_hf_inputs(hf_input, fields)["image"][
            0
        ]


def first_new_request(monkeypatch, tmp_path, role, num_items):
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    ec_config = (
        ECTransferConfig(
            ec_connector="ECExampleConnector",
            ec_role=role,
            ec_connector_extra_config={"shared_storage_path": str(tmp_path)},
        )
        if role is not None
        else False
    )
    # The OPT fixture stands in for a consumer model that drops its ViT.
    no_vit = role == "ec_consumer"
    with (
        patch(
            "vllm.v1.core.sched.scheduler.consumer_cannot_encode_locally",
            return_value=no_vit,
        ),
        patch(
            "vllm.distributed.ec_transfer.ec_connector.example_connector."
            "consumer_cannot_encode_locally",
            return_value=no_vit,
        ),
    ):
        scheduler = create_scheduler(
            max_model_len=16384,
            max_num_batched_tokens=1024,
            use_ec_connector=ec_config,
        )
    assert scheduler.use_v2_model_runner
    scheduler.max_num_encoder_input_tokens = 16384
    scheduler.encoder_cache_manager = EncoderCacheManager(cache_size=16384)
    if scheduler.ec_connector is not None:
        scheduler.ec_connector.bind_encoder_cache_query(
            scheduler.encoder_cache_manager.get_cached_num_encoder_embeds
        )
    ids = [f"image-{j}" for j in range(num_items)]
    (request,) = create_requests(
        1,
        num_tokens=12 + num_items * (ROWS + 2) + 8,
        mm_hashes_list=[ids],
        mm_positions=[
            [PlaceholderRange(12 + j * (ROWS + 2), ROWS) for j in range(num_items)]
        ],
    )
    attach_pixels(request)
    if role == "ec_consumer":
        for identifier in ids:
            safetensors.torch.save_file(
                {"ec_cache": torch.zeros((ROWS, 1), dtype=torch.float16)},
                scheduler.ec_connector._generate_filename_debug(identifier),
                metadata={"compatibility_hash": scheduler.ec_connector._compat_hash},
            )
    scheduler.add_request(request)
    output = scheduler.schedule()
    (new_request,) = output.scheduled_new_reqs
    return request, new_request, output


@pytest.mark.parametrize("num_items", [8, 1])
def test_consumer_sends_workers_no_pixels(monkeypatch, tmp_path, num_items):
    request, new_request, output = first_new_request(
        monkeypatch, tmp_path, "ec_consumer", num_items
    )
    assert output.scheduled_encoder_inputs == {}
    assert [m.mm_hash for m in output.ec_connector_metadata.mm_datas] == ["image-0"]

    sent = pickle.loads(pickle.dumps(output, protocol=pickle.HIGHEST_PROTOCOL))
    received = sent.scheduled_new_reqs[0].mm_features
    assert len(pickle.dumps(output, protocol=pickle.HIGHEST_PROTOCOL)) < 256 * 1024
    assert all("pixel_values" not in f.data for f in received)
    # The scheduler's request keeps the pixels.
    assert all("pixel_values" in f.data for f in request.mm_features)
    assert all("pixel_values" not in f.data for f in new_request.mm_features)

    for original, slim in zip(request.mm_features, received):
        assert slim.identifier == original.identifier
        assert slim.mm_hash == original.mm_hash
        assert slim.modality == original.modality
        assert slim.mm_position == original.mm_position
        assert torch.equal(
            slim.data["image_grid_thw"].data, original.data["image_grid_thw"].data
        )

    tokens = sent.scheduled_new_reqs[0].prefill_token_ids
    expected = Qwen3VLForConditionalGeneration._get_mrope_input_positions(
        tokens, request.mm_features, MROPE_CONFIG
    )
    positions = Qwen3VLForConditionalGeneration._get_mrope_input_positions(
        tokens, received, MROPE_CONFIG
    )
    assert torch.equal(positions[0], expected[0])
    assert positions[1] == expected[1]


@pytest.mark.parametrize("role", [None, "ec_producer", "ec_consumer_with_vit"])
def test_other_deployments_send_workers_pixels(monkeypatch, tmp_path, role):
    # The OPT fixture has a ViT-less consumer check of False on every role.
    ec_role = "ec_consumer" if role == "ec_consumer_with_vit" else role
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    scheduler = create_scheduler(
        max_model_len=16384,
        max_num_batched_tokens=1024,
        use_ec_connector=(
            ECTransferConfig(
                ec_connector="ECExampleConnector",
                ec_role=ec_role,
                ec_connector_extra_config={"shared_storage_path": str(tmp_path)},
            )
            if ec_role is not None
            else False
        ),
    )
    scheduler.max_num_encoder_input_tokens = 16384
    scheduler.encoder_cache_manager = EncoderCacheManager(cache_size=16384)
    (request,) = create_requests(
        1,
        num_tokens=12 + ROWS + 8,
        mm_hashes_list=[["image-0"]],
        mm_positions=[[PlaceholderRange(12, ROWS)]],
    )
    attach_pixels(request)
    scheduler.add_request(request)
    output = scheduler.schedule()
    (new_request,) = output.scheduled_new_reqs
    assert new_request.mm_features is request.mm_features
    assert "pixel_values" in new_request.mm_features[0].data
