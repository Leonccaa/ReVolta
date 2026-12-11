# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from argparse import Namespace

import httpx
import pytest
import pytest_asyncio
from PIL import Image

from vllm import envs
from vllm.config import ModelConfig, VllmConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.entrypoints.openai.api_server import build_app
from vllm.entrypoints.openai.models.serving import BaseModelPath, OpenAIModelRegistry
from vllm.entrypoints.serve.render.serving import OpenAIServingRender
from vllm.multimodal.media import ImageMediaIO
from vllm.multimodal.utils import encode_image_url
from vllm.renderers import renderer_from_config
from vllm.utils.argparse_utils import FlexibleArgumentParser

pytestmark = pytest.mark.cpu_test

MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"


@pytest_asyncio.fixture
async def frontend():
    config = ModelConfig(
        model=MODEL,
        dtype="float16",
        max_model_len=2048,
        limit_mm_per_prompt={"image": 16},
        mm_processor_cache_gb=0.00035,
    )
    renderer = renderer_from_config(VllmConfig(model_config=config))
    app = build_app(
        Namespace(
            disable_fastapi_docs=True,
            enable_offline_docs=False,
            root_path="",
            allowed_origins=[],
            allow_credentials=False,
            allowed_methods=[],
            allowed_headers=[],
            api_key=None,
            enable_request_id_headers=False,
            middleware=[],
            log_error_stack=False,
        ),
        supported_tasks=("render",),
    )
    app.state.openai_serving_render = OpenAIServingRender(
        config,
        renderer,
        OpenAIModelRegistry(config, [BaseModelPath(name=MODEL, model_path=MODEL)]),
        request_logger=None,
        chat_template=None,
        chat_template_content_format="auto",
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            yield client, renderer
    finally:
        renderer.shutdown()


async def _post_images(client, colors):
    content = [
        {
            "type": "image_url",
            "image_url": {
                "url": encode_image_url(Image.new("RGB", (56, 56), (0, color, 0)))
            },
        }
        for color in colors
    ]
    return await client.post(
        "/v1/chat/completions/render",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": content}],
        },
    )


@pytest.mark.asyncio
async def test_new_image_limit_and_history_survive_eviction(frontend, monkeypatch):
    client, renderer = frontend
    decodes = []
    decode = ImageMediaIO._decode

    def counted(self, image):
        decodes.append(1)
        return decode(self, image)

    monkeypatch.setattr(ImageMediaIO, "_decode", counted)

    response = await _post_images(client, range(9))
    assert response.status_code == 400
    message = response.json()["error"]["message"]
    assert "At most 8 new images" in message
    assert "several turns" in message
    assert not decodes

    old = list(range(8))
    response = await _post_images(client, old)
    assert response.status_code == 200
    old_hashes = response.json()["features"]["mm_hashes"]["image"]
    assert len(decodes) == 8
    assert (await _post_images(client, old)).status_code == 200
    assert len(decodes) == 8

    assert (await _post_images(client, old + list(range(8, 16)))).status_code == 200
    assert len(decodes) == 16
    assert (await _post_images(client, range(16, 24))).status_code == 200
    cache = renderer._readonly_mm_processor.cache
    assert not any(cache.is_cached(old_hashes))

    assert (await _post_images(client, old + list(range(24, 32)))).status_code == 200
    assert len(decodes) == 40


@pytest.mark.asyncio
async def test_existing_image_limits_still_apply(frontend, monkeypatch):
    client, _ = frontend
    response = await _post_images(client, [1] * 17)
    assert response.status_code == 400
    assert "At most 16 image(s)" in response.json()["error"]["message"]

    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", 56 * 56 * 4)
    response = await _post_images(client, [1, 2])
    assert response.status_code == 400
    assert "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES" in response.json()["error"]["message"]


def test_new_image_limit_is_operator_configurable():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(["--model", MODEL, "--mm-max-new-images", "16"])
    model_config = EngineArgs.from_cli_args(args).create_model_config()
    assert model_config.get_multimodal_config().mm_max_new_images == 16
