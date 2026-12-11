# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2025 The HunYuan team.
# Adapted from vLLM #68296 for the Hy4 Flash SM70 text model and loader.

from collections.abc import Iterable, Iterator
from itertools import groupby
from typing import Any, cast

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsMRoPE,
    SupportsMultiModal,
)
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.utils import (
    StageMissingLayer,
    WeightsMapper,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.transformers_utils.processors.hy_v4 import vision_token_grid

from .mm_preprocess import (
    HYV4VLDummyInputsBuilder,
    HYV4VLMultiModalProcessor,
    HYV4VLProcessingInfo,
)
from .model import HYV4FlashForCausalLM
from .vision import HYV4VisionTransformer

_CHECKPOINT_PREFIXES = WeightsMapper(
    orig_to_new_prefix={
        "vit.vit.": "visual.",
        "vit.": "visual.",
        "model.": "language_model.model.",
        "lm_head.": "language_model.lm_head.",
    }
)


@MULTIMODAL_REGISTRY.register_processor(
    HYV4VLMultiModalProcessor,
    info=HYV4VLProcessingInfo,
    dummy_inputs=HYV4VLDummyInputsBuilder,
)
class HYV4FlashVLForConditionalGeneration(nn.Module, SupportsMultiModal, SupportsMRoPE):
    requires_raw_input_tokens = True
    packed_modules_mapping = {
        **HYV4FlashForCausalLM.packed_modules_mapping,
        "qkv": ["q_proj", "k_proj", "v_proj"],
    }
    # The quantization config also needs the wrapped text names.
    hf_to_vllm_mapper = HYV4FlashForCausalLM.hf_to_vllm_mapper | _CHECKPOINT_PREFIXES

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str:
        modality = modality.removesuffix("_embeds")
        if modality in ("image", "video"):
            return f"<{modality}>"
        raise ValueError(f"Unsupported HYV4 VL modality: {modality}")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.config = vllm_config.model_config.hf_config
        mm_config = vllm_config.model_config.get_multimodal_config()
        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = None
            # An encoder cache consumer reads the encoder outputs from the
            # EC connector instead of running the tower.
            if not vllm_config.is_ec_consumer_only and any(
                mm_config.get_limit_per_prompt(m) for m in ("image", "video")
            ):
                self.visual = HYV4VisionTransformer(
                    self.config.vision_config, prefix=maybe_prefix(prefix, "visual")
                )
        self.encoder_only = vllm_config.is_encoder_only
        if self.encoder_only:
            # Skip the text model, its MoE weights and Engram host tables.
            self.language_model = StageMissingLayer("language_model")
            self._language_model_names = ["language_model"]
            return
        with self._mark_language_model(vllm_config):
            self.language_model = HYV4FlashForCausalLM(
                vllm_config=vllm_config, prefix=maybe_prefix(prefix, "language_model")
            )
        self.token_lookback_depth = self.language_model.token_lookback_depth
        engram_hash = self.language_model.model.engram_hash
        # Placeholder rows carry vision embeddings, also when they come from
        # the EC connector, so Engram must not hash their token IDs.
        if engram_hash is not None:
            engram_hash.visual_token_ids = (
                self.config.image_token_id,
                self.config.video_token_id,
            )

    @staticmethod
    def get_model_state_cls():
        return HYV4FlashForCausalLM.get_model_state_cls()

    def embed_multimodal(self, **kwargs: Any) -> MultiModalEmbeddings:
        visual = cast(HYV4VisionTransformer, self.visual)
        outputs = []
        for key, pixels in kwargs.items():
            if key == "pixel_values":
                grid = kwargs["image_grid_thw"]
            elif key == "pixel_values_videos":
                grid = kwargs["video_grid_thw"]
            else:
                continue
            if isinstance(pixels, list):
                pixels = torch.cat(pixels)
            if isinstance(grid, list):
                grid = torch.stack(grid)
            outputs.extend(visual(pixels.flatten(0, -2), grid.reshape(-1, 3).tolist()))
        if self.encoder_only:
            # Image outputs are transposed views; the EC connector saves them
            # with safetensors, which accepts only contiguous tensors.
            return tuple(output.contiguous() for output in outputs)
        return tuple(outputs)

    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        lookback_token_ids=None,
        **kwargs,
    ):
        # Keep the existing 1D positions for text. The MRoPE model state can
        # supply a separate rope_positions keyword once the text layers use it.
        return self.language_model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds=inputs_embeds,
            lookback_token_ids=lookback_token_ids,
            **kwargs,
        )

    def compute_logits(self, hidden_states):
        return self.language_model.compute_logits(hidden_states)

    def get_mm_mapping(self):
        return MultiModelKeys.from_string_field(
            language_model="language_model",
            connector="visual.perceive",
            tower_model=["visual.embeddings", "visual.layers"],
        )

    def skip_checkpoint_weight(self, name: str) -> bool:
        if name.startswith("vit."):
            return self.visual is None
        if self.encoder_only:
            return True
        return self.language_model.skip_checkpoint_weight(name)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()

        def text_weights() -> Iterator[tuple[str, torch.Tensor]]:
            for root, group in groupby(
                _CHECKPOINT_PREFIXES.apply(weights),
                lambda item: item[0].split(".", 1)[0],
            ):
                if root == "visual":
                    if self.visual is not None:
                        names = self.visual.load_weights(
                            (name.removeprefix("visual."), value)
                            for name, value in group
                        )
                        loaded.update(f"visual.{name}" for name in names)
                else:
                    yield from (
                        (name.removeprefix("language_model."), value)
                        for name, value in group
                    )

        if self.encoder_only:
            # Load the vision groups; the loader already skips text weights.
            for _ in text_weights():
                pass
            return loaded
        # Text weights can be interleaved with vision across shards. Invoke the
        # text loader once so it opens and loads the large Engram tables once.
        names = self.language_model.load_weights(text_weights())
        loaded.update(f"language_model.{name}" for name in names)
        return loaded

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        positions = torch.arange(len(input_tokens)).repeat(3, 1)
        if not mm_features:
            return positions, 0
        tokens = torch.tensor(input_tokens, dtype=torch.long)
        data = MultiModalFeatureSpec.gather_kwargs(
            mm_features, {"image_grid_thw", "video_grid_thw"}
        )
        image_grids = [grid.tolist() for grid in data.get("image_grid_thw", [])]
        video_grids = [grid.tolist() for grid in data.get("video_grid_thw", [])]
        config = self.config
        vision = config.vision_config
        extra = int(bool(vision.cat_extra_token))
        starts = torch.where(tokens == config.image_start_token_id)[0].tolist()
        ends = torch.where(tokens == config.image_end_token_id)[0].tolist()
        start_pos = start_index = mm_index = scan = 0
        image_index = video_index = -1
        inside_video = False
        while mm_index < len(starts):
            marker = starts[mm_index]
            pos = marker + 1 + extra
            while scan < marker:
                if input_tokens[scan] == config.video_start_token_id:
                    inside_video = True
                elif input_tokens[scan] == config.video_end_token_id:
                    inside_video = False
                scan += 1
            is_video = inside_video
            if start_pos < pos:
                positions[:, start_pos:pos] = (
                    torch.arange(pos - start_pos) + start_index
                )
                start_index += pos - start_pos
            if is_video:
                video_index += 1
                frames, rows, cols = vision_token_grid(
                    video_grids[video_index], vision, "video"
                )
            else:
                image_index += 1
                frames, rows, cols = vision_token_grid(
                    image_grids[image_index], vision, "image"
                )
            count = rows * cols
            for frame in range(frames):
                begin = starts[mm_index + frame] + 1 + extra
                end = begin + count
                positions[0, begin:end] = start_index
                positions[1, begin:end] = (
                    torch.arange(rows).repeat_interleave(cols) + start_index
                )
                positions[2, begin:end] = torch.arange(cols).repeat(rows) + start_index
                start_index += max(rows, cols)
                if is_video and frame + 1 < frames:
                    bridge_start = ends[mm_index + frame]
                    bridge_end = starts[mm_index + frame + 1] + 1
                    positions[:, bridge_start:bridge_end] = (
                        torch.arange(bridge_end - bridge_start) + start_index
                    )
                    start_index += bridge_end - bridge_start
            start_pos = ends[mm_index + frames - 1] if is_video else pos + count
            mm_index += frames
        if start_pos < len(input_tokens):
            positions[:, start_pos:] = (
                torch.arange(len(input_tokens) - start_pos) + start_index
            )
        return positions, int(positions.max()) + 1 - len(input_tokens)
