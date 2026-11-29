# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for Qwen3-VL processor.

Covers the fix for num_frames-based timestamp calculation
(issue vllm-project/vllm#35909).
"""

from typing import Any

import numpy as np
import pytest
from PIL import Image

from vllm.multimodal import MULTIMODAL_REGISTRY

from ...utils import build_model_context

MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"


def _build_video_mm_data(
    num_frames: int,
    width: int = 128,
    height: int = 128,
    original_fps: float = 30.0,
) -> dict[str, Any]:
    """Create synthetic video data with metadata indicating that
    HF processor should re-sample frames (do_sample_frames=True).

    ``total_num_frames`` is set equal to the ndarray frame count so
    that HF's ``sample_frames`` indices stay within bounds of the
    actual tensor that is passed."""
    video = np.zeros((num_frames, height, width, 3), dtype=np.uint8)
    metadata = {
        "fps": original_fps,
        "duration": num_frames / original_fps,
        "total_num_frames": num_frames,
        "frames_indices": list(range(num_frames)),
        "video_backend": "opencv",
        "do_sample_frames": True,
    }
    return {"video": [(video, metadata)]}


@pytest.mark.parametrize("model_id", [MODEL_ID])
@pytest.mark.parametrize(
    "num_frames",
    [8, 16],
)
def test_processor_num_frames_timestamp(
    model_id: str,
    num_frames: int,
) -> None:
    """Regression test: using ``num_frames`` (without ``fps``) must not
    cause a timestamp / token-count mismatch.

    Before the fix, ``_get_video_second_idx`` ignored the explicit
    ``num_frames`` and fell back to an fps-based calculation, which
    produced a different number of timestamp entries and ultimately led
    to shape mismatches in downstream token construction.

    We deliberately choose ``num_frames`` values (8, 16) that differ
    from what the default fps-based path would compute (which clamps
    to ``min_frames=4`` for a short video at 30 fps), so this test
    would fail without the fix.
    """
    ctx = build_model_context(
        model_id,
        limit_mm_per_prompt={"image": 0, "video": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)

    prompt = "<|vision_start|><|video_pad|><|vision_end|>"
    mm_data = _build_video_mm_data(num_frames=num_frames)

    # Process with explicit num_frames (no fps) -- this is the path
    # that was broken before the fix.
    hf_mm_kwargs: dict[str, Any] = {"num_frames": num_frames}
    processed = processor(
        prompt,
        mm_items=processor.info.parse_mm_data(mm_data),
        hf_processor_mm_kwargs=hf_mm_kwargs,
    )

    # Basic sanity: the processor must produce video tokens.
    token_ids = processed["prompt_token_ids"]
    assert len(token_ids) > 0, "Processor produced empty token list"

    # Verify that video placeholders were actually inserted.
    assert "mm_placeholders" in processed
    video_phs = processed["mm_placeholders"].get("video", [])
    assert len(video_phs) == 1, (
        f"Expected exactly 1 video placeholder, got {len(video_phs)}"
    )


@pytest.mark.parametrize(
    "modalities", [(), ("image",), ("video",), ("video", "image", "video")]
)
def test_processor_prompt_placeholders(modalities: tuple[str, ...]) -> None:
    ctx = build_model_context(
        MODEL_ID,
        limit_mm_per_prompt={"image": 1, "video": 2},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    hf_processor = processor.info.get_hf_processor()
    tokenizer = processor.info.get_tokenizer()
    merge_area = hf_processor.image_processor.merge_size**2
    placeholders = {
        modality: f"{hf_processor.vision_start_token}{token}"
        f"{hf_processor.vision_end_token}"
        for modality, token in (
            ("image", hf_processor.image_token),
            ("video", hf_processor.video_token),
        )
    }
    mm_data: dict[str, list[Any]] = {}
    prompt = "Describe:"
    for modality in modalities:
        items = mm_data.setdefault(modality, [])
        if modality == "image":
            items.append(Image.new("RGB", (126, 98), "green"))
        else:
            ((video, metadata),) = _build_video_mm_data(
                num_frames=4 + 2 * len(items), original_fps=4.0
            )["video"]
            metadata["do_sample_frames"] = False
            items.append((video, metadata))
        prompt += f"\n{placeholders[modality]}"
    prompt += "\nWhat do you see?"

    result = processor(prompt, mm_items=processor.info.parse_mm_data(mm_data))
    token_ids = result["prompt_token_ids"]
    expected_prompt = prompt
    for modality in mm_data:
        ranges = result["mm_placeholders"][modality]
        assert len(ranges) == len(mm_data[modality])
        mm_token = getattr(hf_processor, f"{modality}_token")
        mm_token_id = getattr(hf_processor, f"{modality}_token_id")
        offsets: list[int] = []
        replacements: list[str] = []
        for mm_item, span in zip(result["mm_kwargs"][modality], ranges):
            grid = mm_item[f"{modality}_grid_thw"].data
            assert int(grid.prod()) // merge_area == span.get_num_embeds()
            embed_indices = (
                range(span.length)
                if span.is_embed is None
                else span.is_embed.nonzero().flatten().tolist()
            )
            offsets.extend(span.offset + i for i in embed_indices)
            if modality == "image":
                replacements.append(
                    placeholders[modality].replace(
                        mm_token, mm_token * int(grid.prod() // merge_area)
                    )
                )
            else:
                timestamps = [(2 * i + 0.5) / 4 for i in range(int(grid[0]))]
                assert mm_item["timestamps"].data == timestamps
                frame = placeholders[modality].replace(
                    mm_token, mm_token * int(grid[1:].prod() // merge_area)
                )
                replacements.append(
                    "".join(f"<{t:.1f} seconds>{frame}" for t in timestamps)
                )
        assert offsets == [
            i for i, token_id in enumerate(token_ids) if token_id == mm_token_id
        ]
        parts = expected_prompt.split(placeholders[modality])
        expected_prompt = parts[0] + "".join(
            replacement + suffix for replacement, suffix in zip(replacements, parts[1:])
        )
    assert token_ids == tokenizer.encode(expected_prompt, add_special_tokens=False)
