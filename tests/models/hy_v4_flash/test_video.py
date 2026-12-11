# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pybase64
import pytest
import torch
from PIL import Image
from transformers.video_utils import VideoMetadata

from vllm.assets.video import VideoAsset
from vllm.config import ModelConfig, SchedulerConfig
from vllm.models.hy_v4_flash.nvidia.vl_model import HYV4FlashVLForConditionalGeneration
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.multimodal.media.connector import MediaConnector
from vllm.multimodal.processing import ProcessorInputs, TimingContext
from vllm.transformers_utils.processors.hy_v4 import adaptive_resize
from vllm.v1.core.encoder_cache_manager import compute_mm_encoder_budget

CAPPED_INDICES = (
    7,
    22,
    37,
    52,
    68,
    83,
    98,
    113,
    128,
    143,
    158,
    174,
    189,
    204,
    219,
    234,
)


@pytest.fixture
def video_processor(checkpoint_assets):
    config = ModelConfig(
        model=str(checkpoint_assets),
        dtype="half",
        max_model_len=4096,
        limit_mm_per_prompt={"image": 1, "video": 1},
        mm_processor_kwargs={"videos_kwargs": {"max_frames": 16, "max_pixels": 2**23}},
    )
    return MULTIMODAL_REGISTRY.create_processor(config)


def test_video_sampling_and_encoder_budget(video_processor):
    info = video_processor.info
    video = info.get_hf_processor().video_processor
    # Public baby_reading MP4: 243 frames at 25 fps, 640x360. Check the
    # processor-side sampler separately from the OpenCV loader's sampler.
    metadata = VideoMetadata(total_num_frames=243, fps=25)
    indices = video.sample_frames(metadata)
    assert len(indices) == 19  # floor(9.72 seconds * 2 fps)
    indices = video.sample_frames(metadata, max_frames=16)
    np.testing.assert_array_equal(indices, CAPPED_INDICES)
    h, w = adaptive_resize(
        360,
        640,
        len(indices),
        max_pixels=2**21,
        timestamp_token_per_frame=6,
        timestamp_token_reserve=1000,
    )
    assert (h, w) == (160, 288)
    assert len(indices) * h * w <= 2**21 < len(indices) * 360 * 640

    limits = info.get_mm_max_tokens_per_item(524288, {"video": 1, "image": 1})
    assert limits["video"] == 16416
    assert limits["image"] == 1500  # longest grid under the 1024x1024 budget
    scheduler = SchedulerConfig(
        max_num_batched_tokens=8192,
        max_num_seqs=8,
        max_model_len=524288,
        is_encoder_decoder=False,
    )
    assert compute_mm_encoder_budget(scheduler, limits) == (16416, 16416)


def test_video_text_image_positions_and_hash(video_processor):
    # Real pixel samples via the existing JPEG frame-sequence input format.
    assets = Path(__file__).parents[2] / "multimodal" / "assets"
    parts = []
    for name in ("image1.png", "image2.png"):
        with Image.open(assets / name) as source, io.BytesIO() as buf:
            x, y = source.width // 2, source.height // 2
            source.convert("RGB").crop((x, y, x + 64, y + 64)).save(buf, "JPEG")
            parts.append(pybase64.b64encode(buf.getvalue()).decode())
    connector = MediaConnector(media_io_kwargs={"video": {"fps": 2}})
    frames, metadata = connector.fetch_video(
        "data:video/jpeg;base64," + ",".join(parts)
    )
    hf = video_processor.info.get_hf_processor()
    config = hf.config
    video_marker, image_marker = (hf.get_placeholder(m) for m in ("video", "image"))
    prompt = f"Watch {video_marker} then compare {image_marker}."

    def apply(frames):
        return video_processor.apply(
            ProcessorInputs(
                prompt=prompt,
                mm_data_items=video_processor.info.parse_mm_data(
                    {
                        "video": [(frames, metadata)],
                        "image": [Image.fromarray(frames[1])],
                    }
                ),
                # Test decoding, placeholder and position logic without torchvision.
                hf_processor_mm_kwargs={
                    "do_convert_rgb": False,
                    "do_resize": False,
                    "do_normalize": False,
                },
            ),
            TimingContext(enabled=False),
        )

    result = apply(frames)
    assert result["mm_hashes"] == apply(frames.copy())["mm_hashes"]
    changed = frames.copy()
    changed[0, 0, 0, 0] ^= 1
    changed_result = apply(changed)
    assert result["mm_hashes"]["video"] != changed_result["mm_hashes"]["video"]
    assert result["mm_hashes"]["image"] == changed_result["mm_hashes"]["image"]
    assert not torch.equal(
        result["mm_kwargs"]["video"][0]["pixel_values_videos"].data,
        changed_result["mm_kwargs"]["video"][0]["pixel_values_videos"].data,
    )

    tokens = result["prompt_token_ids"]
    features = [
        MultiModalFeatureSpec(
            data=result["mm_kwargs"][modality][0],
            modality=modality,
            identifier=result["mm_hashes"][modality][0],
            mm_position=result["mm_placeholders"][modality][0],
        )
        for modality in ("video", "image")
    ]
    video_pos, image_pos = [f.mm_position for f in features]
    assert video_pos.offset + video_pos.length < image_pos.offset
    assert video_pos.get_num_embeds() == 12
    assert image_pos.get_num_embeds() == 6
    encode = hf.tokenizer.encode
    expected_video = [config.video_start_token_id]
    for timestamp in ("<0.0 seconds>", "<0.5 seconds>"):
        expected_video.extend(encode(timestamp, add_special_tokens=False))
        expected_video.extend(
            [
                config.image_start_token_id,
                *([config.video_token_id] * 6),
                config.image_end_token_id,
            ]
        )
    expected_video.append(config.video_end_token_id)
    assert (
        tokens[video_pos.offset : video_pos.offset + video_pos.length] == expected_video
    )
    assert tokens[image_pos.offset : image_pos.offset + image_pos.length] == [
        config.image_start_token_id,
        *([config.image_token_id] * 6),
        config.image_end_token_id,
    ]

    positions, delta = HYV4FlashVLForConditionalGeneration.get_mrope_input_positions(
        SimpleNamespace(config=config), tokens, features
    )
    expected: list[tuple[int, int, int]] = []
    index = position = 0
    while index < len(tokens):
        if tokens[index] in (config.video_token_id, config.image_token_id):
            expected.extend(
                (position, position + h, position + w)
                for h in range(2)
                for w in range(3)
            )
            index += 6
            position += 3
        else:
            expected.append((position,) * 3)
            index += 1
            position += 1
    assert torch.equal(positions, torch.tensor(expected).T)
    assert delta == position - len(tokens) == -9


def test_mp4_default_transforms(video_processor):
    pytest.importorskip("cv2")
    pytest.importorskip("torchvision")
    payload = Path(VideoAsset("baby_reading").video_path).read_bytes()
    url = "data:video/mp4;base64," + pybase64.b64encode(payload).decode()
    # The serving loader takes min(floor(9.72 * 2), 16) frames across the clip.
    frames, metadata = MediaConnector(
        media_io_kwargs={"video": {"num_frames": 16, "fps": 2}}
    ).fetch_video(url)
    hf = video_processor.info.get_hf_processor()
    result = video_processor.apply(
        ProcessorInputs(
            prompt=hf.get_placeholder("video"),
            mm_data_items=video_processor.info.parse_mm_data(
                {"video": [(frames, metadata)]}
            ),
            hf_processor_mm_kwargs={
                "videos_kwargs": {"max_frames": 16, "max_pixels": 2**21}
            },
        ),
        TimingContext(enabled=False),
    )
    video = result["mm_kwargs"]["video"][0]
    assert video["video_grid_thw"].data.tolist() == [16, 10, 18]
    assert video["video_timestamps"].data.tolist() == [
        (i * 242 // 15) / 25 for i in range(16)
    ]
    pixels = video["pixel_values_videos"].data
    assert pixels.dtype == torch.float16
    assert pixels.shape == (16 * 10 * 18, 3 * 16**2)
    assert -1 <= pixels.min() < 0 < pixels.max() <= 1
