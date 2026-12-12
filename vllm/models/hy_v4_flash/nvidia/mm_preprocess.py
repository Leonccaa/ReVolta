# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2025 The HunYuan team.
# Adapted from vLLM #68296 to this branch's processor API.

import math
from collections.abc import Mapping
from dataclasses import replace
from functools import cached_property, partial
from typing import Any

import torch
from transformers.feature_extraction_utils import BatchFeature

from vllm.logger import init_logger
from vllm.models.hy_v4_flash.configs import HYV4FlashVLConfig
from vllm.multimodal.inputs import MultiModalFieldConfig
from vllm.multimodal.parse import (
    DictEmbeddingItems,
    ImageSize,
    MultiModalDataItems,
    MultiModalDataParser,
    VideoProcessorItems,
)
from vllm.multimodal.pixel_limits import apply_default_max_pixels, resolve_default
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdateDetails,
)
from vllm.multimodal.processing.processor import _cached_encode, replace_token_matches
from vllm.transformers_utils.processors.hy_v4 import (
    HYV4VLProcessor,
    adaptive_resize,
    smart_resize,
    vision_token_count,
)

logger = init_logger(__name__)

# Out-of-the-box limits matching Qwen3.8 Flash-Next: a 1024 x 1024 image budget,
# and the 16 frames the video loader samples by default. The checkpoint limits
# (4 MP images, 2048 frames and 61.44 MP per video) would size the startup
# profile for about 124k tokens per video.
DEFAULT_IMAGE_MAX_PIXELS = 1024 * 1024
DEFAULT_VIDEO_MAX_FRAMES = 16
DEFAULT_VIDEO_MAX_PIXELS = 12_582_912


def _get_vision_fields(inputs, temporal_patch_size):
    result = {}
    for modality, pixel_key in (
        ("image", "pixel_values"),
        ("video", "pixel_values_videos"),
    ):
        grid_key = f"{modality}_grid_thw"
        grid = inputs.get(grid_key, torch.empty((0, 3), dtype=torch.long))
        result[pixel_key] = MultiModalFieldConfig.flat_from_sizes(
            modality, grid.prod(-1)
        )
        result[grid_key] = MultiModalFieldConfig.batched(modality, keep_on_cpu=True)
        if modality == "video":
            tau = temporal_patch_size
            result["video_timestamps"] = MultiModalFieldConfig.flat_from_sizes(
                "video", (grid[:, 0] + tau - 1) // tau, keep_on_cpu=True
            )
    return result


class HYV4VLDataParser(MultiModalDataParser):
    embedding_fields = {
        "image": {"image_grid_thw": "metadata"},
        "video": {"video_grid_thw": "metadata", "video_timestamps": "metadata"},
    }

    def __init__(self, vision_config, max_model_len: int, **kwargs):
        super().__init__(video_needs_metadata=True, **kwargs)
        self.vision_config = vision_config
        self.max_model_len = max_model_len

    def _parse_metadata(self, data, modality: str) -> DictEmbeddingItems:
        fields = self.placeholder_metadata_fields(modality)
        if not self.allow_missing_mm_embeddings or data.keys() != fields:
            raise ValueError(f"HYV4 VL expects only {sorted(fields)} on the consumer")
        grid = data[f"{modality}_grid_thw"]
        if (
            not isinstance(grid, torch.Tensor)
            or grid.dtype not in (torch.int32, torch.int64)
            or grid.ndim != 2
            or grid.shape[1] != 3
            or not len(grid)
        ):
            raise ValueError(f"Invalid HYV4 {modality} grid")
        tau = self.vision_config.temporal_patch_size
        total_tokens = total_frames = 0
        for item in grid.tolist():
            total_tokens += vision_token_count(item, self.vision_config, modality)
            total_frames += (item[0] + tau - 1) // tau
            if total_tokens > self.max_model_len:
                raise ValueError(f"HYV4 {modality} metadata exceeds the model context")
        if modality == "video":
            timestamps = data["video_timestamps"]
            if (
                not isinstance(timestamps, torch.Tensor)
                or timestamps.shape != (total_frames,)
                or not torch.isfinite(timestamps).all()
            ):
                raise ValueError("HYV4 video timestamps must match the merged frames")
        return DictEmbeddingItems(
            data,
            modality=modality,
            required_fields=fields,
            fields_factory=partial(_get_vision_fields, temporal_patch_size=tau),
        )

    def _parse_image_data(self, data):
        if isinstance(data, dict):
            return self._parse_metadata(data, "image")
        if self.is_embeddings(data):
            raise ValueError("HYV4 VL does not support precomputed image embeddings")
        return super()._parse_image_data(data)

    def _parse_video_data(self, data):
        if isinstance(data, dict):
            return self._parse_metadata(data, "video")
        if self.is_embeddings(data):
            raise ValueError("HYV4 VL does not support precomputed video embeddings")
        return super()._parse_video_data(data)


class HYV4VLProcessingInfo(BaseProcessingInfo):
    def get_hf_config(self) -> HYV4FlashVLConfig:
        return self.ctx.get_hf_config(HYV4FlashVLConfig)

    @cached_property
    def _processor(self) -> HYV4VLProcessor:
        return HYV4VLProcessor.from_pretrained(
            self.ctx.model_config.model,
            revision=self.ctx.model_config.revision,
            config=self.get_hf_config(),
            tokenizer=self.ctx.tokenizer,
        )

    def get_hf_processor(self, **kwargs) -> HYV4VLProcessor:
        return self._processor

    def _merge_and_resolve_mm_processor_kwargs(
        self,
        mm_kwargs: Mapping[str, object],
    ) -> dict[str, Any]:
        merged = super()._merge_and_resolve_mm_processor_kwargs(mm_kwargs)
        operator = super()._merge_and_resolve_mm_processor_kwargs({})
        processor = self._processor
        for scope, component, default, label in (
            (
                "images_kwargs",
                processor.image_processor,
                DEFAULT_IMAGE_MAX_PIXELS,
                "HYV4 image",
            ),
            (
                "videos_kwargs",
                processor.video_processor,
                DEFAULT_VIDEO_MAX_PIXELS,
                "HYV4 video",
            ),
        ):
            apply_default_max_pixels(
                merged, operator, scope, component.size, default, label
            )
            # The checkpoint also stores the min/max_pixels aliases, and the
            # processor prefers them to size. An explicit min_pixels wins.
            size = merged[scope]["size"]
            if (min_pixels := merged[scope].get("min_pixels")) is not None:
                size["shortest_edge"] = min_pixels
            merged[scope]["min_pixels"] = size["shortest_edge"]
            merged[scope]["max_pixels"] = size["longest_edge"]
        videos = merged["videos_kwargs"]
        videos["max_frames"], source = resolve_default(
            videos.get("max_frames"),
            operator.get("videos_kwargs", {}).get("max_frames"),
            DEFAULT_VIDEO_MAX_FRAMES,
        )
        logger.info_once(
            "HYV4 video max_frames=%d source=%s", videos["max_frames"], source
        )
        return merged

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"image": None, "video": None}

    def get_max_frames_per_video(self) -> int:
        return self._merge_and_resolve_mm_processor_kwargs({})["videos_kwargs"][
            "max_frames"
        ]

    def get_data_parser(self):
        return HYV4VLDataParser(
            self.get_hf_config().vision_config,
            self.ctx.model_config.max_model_len,
            allow_missing_mm_embeddings=self.allow_missing_mm_embeddings,
        )

    def _most_image_features(self) -> tuple[ImageSize, int]:
        """Return an input size with the most tokens for one image, and the count.

        With resizing, the candidates are the aligned grids within the 200:1
        input ratio, plus the narrowest inputs at that ratio, whose rounded
        size can exceed it (80 x 15,960 resizes to 64 x 15,968). Without
        resizing, ``max_pixels`` is the largest area the processor or the
        media loader accepts, and any aligned size within it is taken as is.
        """
        processor = self.get_hf_processor().image_processor
        images = self._merge_and_resolve_mm_processor_kwargs({})["images_kwargs"]
        config = self.get_hf_config().vision_config
        patch_size = processor.patch_size
        factor = patch_size * processor.merge_size
        max_pixels = images["max_pixels"]
        min_pixels = images["min_pixels"]
        do_resize = images.get("do_resize", processor.do_resize)
        cells = max(1, max_pixels // factor**2)
        if do_resize:
            candidates = []
            for rows in range(1, math.isqrt(cells * 200) + 1):
                cols = min(cells // rows, rows * 200)
                if cols and rows <= cols * 200:
                    candidates.append((rows * factor, cols * factor))
            for width in range(1, math.isqrt(max_pixels // 200) + 2 * factor):
                cols = max(1, round(width / factor))
                candidates.append((200 * width, width))
                candidates.append((min(200 * width, cells // cols * factor), width))
            candidates += [(width, height) for height, width in candidates]
        else:
            candidates = [
                (rows * factor, cells // rows * factor) for rows in range(1, cells + 1)
            ]

        def tokens(size: tuple[int, int]) -> int:
            height, width = size
            if min(height, width) <= 0:
                return 0
            if do_resize:
                try:
                    height, width = smart_resize(
                        height, width, factor, min_pixels, max_pixels
                    )
                except ValueError:  # The processor rejects this input size.
                    return 0
            return vision_token_count(
                (1, height // patch_size, width // patch_size), config, "image"
            )

        # Prefer the most square input among equal counts.
        height, width = max(candidates, key=lambda size: (tokens(size), -max(size)))
        return ImageSize(width=width, height=height), tokens((height, width))

    def get_image_size_with_most_features(self):
        return self._most_image_features()[0]

    def get_dummy_video_shape(self, seq_len, mm_counts):
        processor = self.get_hf_processor().video_processor
        options = self._merge_and_resolve_mm_processor_kwargs({})["videos_kwargs"]
        config = self.get_hf_config().vision_config
        maximum = options["max_pixels"]
        max_frames = options["max_frames"]
        side = options.get("video_max_image_size", processor.video_max_image_size)
        available = max(1, seq_len // max(1, sum(mm_counts.values())))
        best = (
            0,
            1,
            config.patch_size * config.spatial_merge_size,
            config.patch_size * config.spatial_merge_size,
        )
        for frames in range(1, min(max_frames, available) + 1):
            height, width = adaptive_resize(
                side,
                side,
                frames,
                config.patch_size,
                config.spatial_merge_size,
                maximum,
                side,
                options.get(
                    "timestamp_token_per_frame", processor.timestamp_token_per_frame
                ),
                options.get(
                    "timestamp_token_reserve", processor.timestamp_token_reserve
                ),
            )
            grid = (frames, height // config.patch_size, width // config.patch_size)
            count = vision_token_count(grid, config, "video")
            overhead = frames * (processor.timestamp_token_per_frame + 2) + 2
            if count + overhead <= available and count > best[0]:
                best = (count, frames, height, width)
        return best[1:]

    def get_mm_max_tokens_per_item(self, seq_len, mm_counts):
        config = self.get_hf_config().vision_config
        image_tokens = self._most_image_features()[1]
        options = self._merge_and_resolve_mm_processor_kwargs({})["videos_kwargs"]
        factor = config.patch_size * config.spatial_merge_size
        max_frames = options["max_frames"]
        max_pixels = options["max_pixels"]
        video_tokens = 2 * (max_pixels // factor**2 + max_frames)
        video_tokens += 2 * max_frames * int(bool(config.cat_extra_token))
        return {"image": image_tokens, "video": video_tokens}


class HYV4VLDummyInputsBuilder(BaseDummyInputsBuilder[HYV4VLProcessingInfo]):
    def get_dummy_text(self, mm_counts):
        processor = self.info.get_hf_processor()
        return "".join(
            processor.get_placeholder(modality) * mm_counts.get(modality, 0)
            for modality in ("image", "video")
        )

    def get_dummy_mm_data(self, seq_len, mm_counts, mm_options):
        size = self.info.get_image_size_with_most_features()
        frames, height, width = self.info.get_dummy_video_shape(seq_len, mm_counts)
        videos = self._get_dummy_videos(
            width=width,
            height=height,
            num_frames=frames,
            num_videos=mm_counts.get("video", 0),
            overrides=mm_options.get("video"),
        )
        return {
            "image": self._get_dummy_images(
                width=size.width,
                height=size.height,
                num_images=mm_counts.get("image", 0),
                overrides=mm_options.get("image"),
            ),
            "video": [
                (
                    video,
                    {
                        "fps": 2.0,
                        "duration": len(video) / 2,
                        "total_num_frames": len(video),
                        "frames_indices": list(range(len(video))),
                        "do_sample_frames": False,
                        "video_backend": "opencv",
                    },
                )
                for video in videos
            ],
        }


class HYV4VLMultiModalProcessor(BaseMultiModalProcessor[HYV4VLProcessingInfo]):
    supports_image_batch_splitting = True

    def apply(self, inputs, timing_ctx):
        processor = self.info.get_hf_processor(**inputs.hf_processor_mm_kwargs)
        prompt = inputs.prompt
        if isinstance(prompt, str):
            prompt = self._apply_hf_processor_text_only(
                prompt, inputs.tokenization_kwargs
            )
        for modality in ("image", "video"):
            if inputs.mm_data_items.get_count(modality, strict=False):
                target = [
                    getattr(processor, f"{modality}_start_token_id"),
                    getattr(processor, f"{modality}_token_id"),
                    getattr(processor, f"{modality}_end_token_id"),
                ]
                prompt = replace_token_matches(
                    prompt,
                    target,
                    _cached_encode(
                        processor.tokenizer, f"<{modality}>", add_special_tokens=False
                    ),
                )
        inputs = replace(inputs, prompt=prompt)
        options = self.info.ctx.get_merged_mm_kwargs(inputs.hf_processor_mm_kwargs)
        intervals = options.get("second_per_grid_ts")
        if intervals is not None:
            videos = inputs.mm_data_items.get("video", ())
            mm_items = inputs.mm_data_items
            if not isinstance(videos, DictEmbeddingItems):
                if len(intervals) != len(videos):
                    raise ValueError("second_per_grid_ts must match video count")
                normalized = []
                for item, interval in zip(videos, intervals):
                    if item is None:
                        raise ValueError(
                            "Video timing overrides require media metadata"
                        )
                    frames, metadata = item
                    normalized.append(
                        (frames, {**metadata, "second_per_grid_t": float(interval)})
                    )
                mm_items = MultiModalDataItems(
                    {**inputs.mm_data_items, "video": VideoProcessorItems(normalized)}
                )
            kwargs = dict(inputs.hf_processor_mm_kwargs)
            kwargs.pop("second_per_grid_ts", None)
            inputs = replace(
                inputs, mm_data_items=mm_items, hf_processor_mm_kwargs=kwargs
            )
        return super().apply(inputs, timing_ctx)

    def _apply_hf_processor_mm_only(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        tokenization_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        valid_mm_items = mm_items.select(
            {key for key, count in mm_items.get_all_counts().items() if count > 0}
        )
        processor_data, passthrough_data = self._get_hf_mm_data(valid_mm_items)
        processor = self.info.get_hf_processor(**hf_processor_mm_kwargs)
        timestamps = None

        def process_media(**kwargs):
            nonlocal timestamps
            # The top-level processor unpacks video metadata and computes times.
            output = processor(**kwargs)
            # Keep time metadata out of the model-dtype cast for pixel tensors.
            timestamps = output.pop("video_timestamps", None)
            return output

        output = self.info.ctx.call_hf_processor_merged(
            process_media,
            processor_data,
            self.info._merge_and_resolve_mm_processor_kwargs(
                {**hf_processor_mm_kwargs, **tokenization_kwargs}
            ),
        )
        if timestamps is not None:
            output["video_timestamps"] = timestamps
        output.update(passthrough_data)
        return output

    def _get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs):
        return _get_vision_fields(
            hf_inputs, self.info.get_hf_config().vision_config.temporal_patch_size
        )

    def _get_prompt_updates(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs):
        processor = self.info.get_hf_processor(**hf_processor_mm_kwargs)

        def replacement(index: int, modality: str) -> PromptUpdateDetails:
            item = out_mm_kwargs[modality][index]
            grid = item[f"{modality}_grid_thw"].data
            timestamps = item["video_timestamps"].data if modality == "video" else None
            tokens = [
                getattr(processor, f"{modality}_start_token_id"),
                *processor.get_replacement(modality, grid, timestamps),
                getattr(processor, f"{modality}_end_token_id"),
            ]
            token_id = getattr(processor, f"{modality}_token_id")
            return PromptUpdateDetails.select_token_id(tokens, token_id)

        return [
            PromptReplacement(
                modality=modality,
                target=_cached_encode(
                    processor.tokenizer, f"<{modality}>", add_special_tokens=False
                ),
                replacement=partial(replacement, modality=modality),
            )
            for modality in ("image", "video")
        ]
