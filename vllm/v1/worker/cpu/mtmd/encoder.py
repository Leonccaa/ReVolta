# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import platform
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional as F

from vllm.logger import init_logger
from vllm.platforms import current_platform

from .convert import prepare_gguf, processor_configs
from .native import MediaEncodingError, MtmdContext, MtmdLibrary

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.multimodal.inputs import MultiModalFeatureSpec
    from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache

logger = init_logger(__name__)

_QWEN = "Qwen4ExpForConditionalGeneration"
_HY4 = "HYV4FlashVLForConditionalGeneration"


def validate_mtmd_config(config: "VllmConfig") -> None:
    model = config.model_config
    mm = model.get_multimodal_config()
    if not mm.mm_encoder_only:
        raise ValueError("--mm-encoder-backend mtmd requires --mm-encoder-only.")
    if not current_platform.is_cpu() or (sys.platform, platform.machine()) not in {
        ("linux", "x86_64"),
        ("darwin", "arm64"),
    }:
        raise ValueError(
            "mtmd requires the CPU encoder on Linux x86_64 or macOS arm64 (Metal)."
        )
    if model.architecture not in (_QWEN, _HY4):
        raise ValueError(
            f"mtmd does not support model architecture {model.architecture}."
        )
    ec = config.ec_transfer_config
    if not ec or ec.ec_connector != "ECExampleConnector" or ec.ec_role != "ec_producer":
        raise ValueError(
            "mtmd requires ECExampleConnector with ec_role=ec_producer. CPU EC "
            "can schedule a local encode for missing outputs, and CPU EC with "
            "NIXL can wait on unpublished outputs."
        )
    if model.architecture == _QWEN and (mm.video_pruning_rate or 0) > 0:
        raise ValueError("The mtmd backend does not support --video-pruning-rate > 0.")


class MtmdEncoder(nn.Module):
    def __init__(self, config: "VllmConfig") -> None:
        super().__init__()
        libraries = MtmdLibrary()
        model = config.model_config
        model_dir = Path(model.model)
        self.qwen = model.architecture == _QWEN
        vision = model.hf_config.vision_config
        self.patch = vision.patch_size
        self.merge = vision.spatial_merge_size
        self.temporal = vision.temporal_patch_size
        self.spatial_pool = 1 if self.qwen else vision.spatial_patch_size
        self.output_dtype = model.dtype
        width = vision.out_hidden_size
        if self.qwen:
            width *= 1 + len(vision.deepstack_visual_indexes)
        image, video = processor_configs(model_dir, self.qwen)
        self.normalization = {
            key: (
                torch.tensor(processor["image_mean"]).view(1, 3, 1, 1),
                torch.tensor(processor["image_std"]).view(1, 3, 1, 1),
            )
            for key, processor in (("image", image), ("video", video))
        }
        vocab, projector = prepare_gguf(model_dir, image, video)
        self.context = MtmdContext(libraries, vocab, projector, width)

    def close(self) -> None:
        self.context.close()

    def encode(self, feature: "MultiModalFeatureSpec") -> torch.Tensor:
        data = feature.data
        assert data is not None
        modality = feature.modality
        video = modality == "video"
        pixel_key = "pixel_values_videos" if video else "pixel_values"
        pixels = data[pixel_key].data
        grid = data[f"{modality}_grid_thw"].data
        assert isinstance(pixels, torch.Tensor) and isinstance(grid, torch.Tensor)
        t, h, w = grid.tolist()
        p, m = self.patch, self.merge
        rows, cols = h // m, w // m
        if self.qwen:
            # Undo the processor's spatial merge ordering and temporal
            # patchification. For images both temporal slices are identical.
            frames = pixels.reshape(t, rows, cols, m, m, 3, self.temporal, p, p)
            frames = frames.permute(0, 6, 5, 1, 3, 7, 2, 4, 8)
            frames = frames.reshape(t * self.temporal, 3, h * p, w * p)
            if not video:
                frames = frames[:1]
        else:
            frames = pixels.reshape(t, h, w, 3, p, p)
            frames = frames.permute(0, 3, 1, 4, 2, 5).reshape(t, 3, h * p, w * p)

        mean, std = self.normalization[modality]
        rgb = ((frames.float() * std + mean) * 255).round_().to(torch.uint8)
        rgb_array = rgb.permute(0, 2, 3, 1).contiguous().numpy()
        tokens = rows * (cols if self.qwen else cols + 1)
        output = self.context.encode(rgb_array, video, t, tokens)

        if not self.qwen and video and (self.temporal != 1 or self.spatial_pool != 1):
            # Hy4 applies pooling to the per-frame projection before inserting
            # the learned newline at the end of each output row.
            output = output.reshape(t, rows, cols + 1, -1)
            newline = output[0, 0, -1]
            projected = output[:, :, :-1]
            projected = projected.reshape(
                -1, self.temporal, rows, cols, output.shape[-1]
            )
            projected = projected.mean(dim=1).permute(0, 3, 1, 2)
            projected = F.avg_pool2d(projected, self.spatial_pool)
            projected = projected.permute(0, 2, 3, 1)
            newline = newline.expand(*projected.shape[:2], 1, -1)
            output = torch.cat((projected, newline), dim=2)

        output = output.reshape(-1, self.context.width).to(self.output_dtype)
        expected = feature.mm_position.get_num_embeds()
        if output.shape[0] != expected:
            raise MediaEncodingError(
                f"mtmd returned {output.shape[0]} tokens for {expected} placeholders"
            )
        if not torch.isfinite(output).all():
            raise MediaEncodingError("mtmd returned non-finite values")
        if not torch.any(output):
            raise MediaEncodingError("mtmd returned an all-zero output")
        return output

    def encode_scheduled(
        self, cache: "EncoderCache", scheduled: dict[str, list[int]]
    ) -> None:
        for request_id, indices in scheduled.items():
            for index in indices:
                feature = cache.mm_features[request_id][index]
                mm_hash = feature.identifier
                if feature.data is None or mm_hash in cache.encoder_outputs:
                    continue
                try:
                    cache.encoder_outputs[mm_hash] = self.encode(feature)
                except MediaEncodingError as exc:
                    logger.error(
                        "mtmd encoder request %s mm_hash %s: %s",
                        request_id,
                        mm_hash,
                        exc,
                    )
