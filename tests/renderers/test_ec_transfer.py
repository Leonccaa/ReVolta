# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path
from types import MethodType, SimpleNamespace

from PIL import Image

from vllm.config import CacheConfig, ECTransferConfig, MultiModalConfig, VllmConfig
from vllm.multimodal.parse import MultiModalDataParser
from vllm.multimodal.processing.inputs import ProcessorInputs
from vllm.renderers.base import BaseRenderer


def test_ec_transfer_preserves_image_hash_when_producer_caches_are_disabled():
    image_path = Path(__file__).parents[1] / "v1/ec_connector/integration/hato.jpg"
    with Image.open(image_path) as image:
        mm_data = {"image": [image.copy()]}
    mm_data_items = MultiModalDataParser().parse_mm_data(mm_data)

    def image_hash(role, request_id, mm_cache_gb, prefix_caching):
        renderer = SimpleNamespace(
            model_config=SimpleNamespace(
                multimodal_config=MultiModalConfig(mm_processor_cache_gb=mm_cache_gb)
            ),
            config=VllmConfig(
                cache_config=CacheConfig(enable_prefix_caching=prefix_caching),
                ec_transfer_config=ECTransferConfig(
                    ec_connector="ECExampleConnector", ec_role=role
                ),
            ),
        )
        renderer._validate_mm_uuids = MethodType(
            BaseRenderer._validate_mm_uuids, renderer
        )
        uuids = BaseRenderer._process_mm_uuids(
            renderer, mm_data, mm_data_items, {}, request_id
        )
        inputs = ProcessorInputs("", mm_data_items, uuids)
        return inputs.get_mm_hashes("flash-next")["image"]

    assert image_hash("ec_producer", "renderer0-mm-1", 0, False) == image_hash(
        "ec_consumer", "renderer0-mm-2", 4, True
    )
