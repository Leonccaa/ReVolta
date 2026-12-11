# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2025 The HunYuan team.
# Adapted from vLLM #68296 for eager Hy4 Flash on SM70.

from collections.abc import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.activation import get_act_fn
from vllm.model_executor.layers.attention.mm_encoder_attention import MMEncoderAttention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.v1.attention.backends.registry import AttentionBackendEnum


class HYV4VisionAttention(nn.Module):
    def __init__(self, config, prefix=""):
        super().__init__()
        tp = get_tensor_model_parallel_world_size()
        self.num_heads = config.num_attention_heads // tp
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.qkv = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            config.num_attention_heads,
            bias=True,
            prefix=f"{prefix}.qkv",
        )
        self.o_proj = RowParallelLinear(
            config.hidden_size,
            config.hidden_size,
            bias=True,
            prefix=f"{prefix}.o_proj",
        )
        self.attn = MMEncoderAttention(
            self.num_heads, self.head_dim, self.head_dim**-0.5, prefix=f"{prefix}.attn"
        )

    def forward(self, x, cu_seqlens, max_seqlen, sequence_lengths=None):
        qkv, _ = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        if self.attn.attn_backend == AttentionBackendEnum.FLASHINFER:
            q, k = q.contiguous(), k.contiguous()
        out = self.attn(
            q,
            k,
            v,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )
        return self.o_proj(out.reshape(*x.shape[:2], -1))[0]


class HYV4VisionMLP(nn.Module):
    def __init__(self, config, prefix=""):
        super().__init__()
        self.dense_h_to_4h = ColumnParallelLinear(
            config.hidden_size,
            config.intermediate_size,
            bias=True,
            prefix=f"{prefix}.dense_h_to_4h",
        )
        self.dense_4h_to_h = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=True,
            prefix=f"{prefix}.dense_4h_to_h",
        )
        self.act_fn = get_act_fn(config.hidden_act)

    def forward(self, x):
        x = self.act_fn(self.dense_h_to_4h(x)[0])
        return self.dense_4h_to_h(x)[0]


class HYV4VisionBlock(nn.Module):
    def __init__(self, config, prefix=""):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.LayerNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.self_attn = HYV4VisionAttention(config, f"{prefix}.self_attn")
        self.mlp = HYV4VisionMLP(config, f"{prefix}.mlp")

    def forward(self, x, **kwargs):
        x = x + self.self_attn(self.input_layernorm(x), **kwargs)
        return x + self.mlp(self.post_attention_layernorm(x))


class HYV4VisionPatchEmbed(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.position_edge = config.max_image_size // config.patch_size
        self.patch_embedding = nn.Conv2d(
            config.num_channels,
            config.hidden_size,
            config.patch_size,
            stride=config.patch_size,
            bias=True,
        )
        self.position_embedding = nn.Embedding(
            self.position_edge**2 + 1, config.hidden_size, dtype=torch.float32
        )

    def _patch_conv(self, pixel_values: torch.Tensor) -> torch.Tensor:
        config = self.config
        patches = pixel_values.reshape(
            -1, config.num_channels, config.patch_size, config.patch_size
        )
        return self.patch_embedding(patches).flatten(2).squeeze(-1).unsqueeze(0)

    def compute_pos_embeds(
        self, grid_thw: list[list[int]], dtype: torch.dtype
    ) -> torch.Tensor:
        """Interpolated position embedding per patch, `(num_patches, hidden)`."""
        positions = (
            self.position_embedding.weight[1:]
            .float()
            .reshape(1, self.position_edge, self.position_edge, self.config.hidden_size)
            .permute(0, 3, 1, 2)
        )
        positional = []
        for t, h, w in grid_thw:
            resized = F.interpolate(
                positions,
                scale_factor=(
                    (h + 0.1) / self.position_edge,
                    (w + 0.1) / self.position_edge,
                ),
                mode=self.config.interpolate_mode,
                align_corners=False,
            )
            positional.append(
                resized.flatten(2).transpose(1, 2).to(dtype).repeat(1, t, 1)
            )
        return torch.cat(positional, dim=1).squeeze(0)

    def forward(self, pixel_values, grid_thw):
        patches = self._patch_conv(pixel_values)
        pos_embeds = self.compute_pos_embeds(grid_thw, patches.dtype)
        return patches + pos_embeds.unsqueeze(0)


class HYV4VisionPatchMerger(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        dim, output, merge = (
            config.hidden_size,
            config.out_hidden_size,
            config.spatial_merge_size,
        )
        hidden = config.perceive_intermediate_size or dim * merge**2
        self.norm = RMSNorm(dim, eps=config.rms_norm_eps)
        self.proj = nn.Sequential(
            nn.Conv2d(dim, hidden, merge, stride=merge),
            nn.GELU(),
            nn.Conv2d(hidden, output, 1),
        )
        if config.use_image_newline_token:
            self.image_newline = nn.Parameter(torch.empty(output))
        if config.cat_extra_token:
            self.image_begin = nn.Parameter(torch.empty(output))
            self.image_end = nn.Parameter(torch.empty(output))

    def forward(self, x):
        config = self.config
        x = self.norm(x)
        dtype = x.dtype
        x = self.proj(x.permute(0, 3, 1, 2).contiguous())
        if x.shape[0] > 1:
            if x.device.type == "cpu":
                # CPU avg_pool3d does not implement BF16 temporal pooling.
                x = x.reshape(-1, config.temporal_patch_size, *x.shape[1:]).mean(dim=1)
            else:
                x = F.avg_pool3d(
                    x.permute(1, 0, 2, 3),
                    (config.temporal_patch_size, 1, 1),
                    stride=(config.temporal_patch_size, 1, 1),
                ).permute(1, 0, 2, 3)
            x = F.avg_pool2d(
                x, config.spatial_patch_size, stride=config.spatial_patch_size
            )
        b, c, h, _ = x.shape
        if config.use_image_newline_token:
            x = torch.cat(
                (
                    x,
                    self.image_newline.reshape(1, c, 1, 1).expand(b, c, h, 1).to(dtype),
                ),
                dim=-1,
            )
        x = x.flatten(2).transpose(1, 2)
        if config.cat_extra_token:
            x = torch.cat(
                (
                    self.image_begin.reshape(1, 1, -1).expand(b, 1, -1).to(dtype),
                    x,
                    self.image_end.reshape(1, 1, -1).expand(b, 1, -1).to(dtype),
                ),
                dim=1,
            )
        return x.reshape(-1, x.shape[-1])


class HYV4VisionTransformer(nn.Module):
    def __init__(self, config, prefix=""):
        super().__init__()
        self.config = config
        self.embeddings = HYV4VisionPatchEmbed(config)
        self.layers = nn.ModuleList(
            [
                HYV4VisionBlock(config, prefix=f"{prefix}.layers.{i}")
                for i in range(config.num_hidden_layers)
            ]
        )
        self.perceive = HYV4VisionPatchMerger(config)
        # MMEncoderAttention uses the platform ViT selector: for SM70 and
        # head_dim=72, the CUDA selector falls through to TORCH_SDPA.
        self.attn_backend = self.layers[0].self_attn.attn.attn_backend
        self.tp_size = get_tensor_model_parallel_world_size()

    @property
    def dtype(self):
        return self.embeddings.patch_embedding.weight.dtype

    @property
    def device(self):
        return self.embeddings.patch_embedding.weight.device

    def _encode(
        self, pixel_values: torch.Tensor, grid_thw: list[list[int]]
    ) -> torch.Tensor:
        """Patch embedding plus ViT layers over the packed patch sequence."""
        config = self.config
        lengths = [h * w for t, h, w in grid_thw for _ in range(t)]
        hidden = self.embeddings(
            pixel_values.to(device=self.device, dtype=self.dtype), grid_thw
        )
        cu = np.cumsum([0, *lengths], dtype=np.int32)
        max_seq = torch.tensor(
            MMEncoderAttention.compute_max_seqlen(self.attn_backend, cu),
            dtype=torch.int32,
        )
        seq_lens = MMEncoderAttention.maybe_compute_seq_lens(
            self.attn_backend, cu, self.device
        )
        cu_seqlens = MMEncoderAttention.maybe_recompute_cu_seqlens(
            self.attn_backend, cu, config.hidden_size, self.tp_size, self.device
        )
        for layer in self.layers:
            hidden = layer(
                hidden,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seq,
                sequence_lengths=seq_lens,
            )
        return hidden

    def _iter_item_states(
        self, hidden: torch.Tensor, grid_thw: list[list[int]]
    ) -> Iterable[torch.Tensor]:
        """Per-item `(frames, h, w, hidden)` slices with temporal padding."""
        config = self.config
        offset = 0
        for t, h, w in grid_thw:
            states = hidden[:, offset : offset + t * h * w].reshape(t, h, w, -1)
            offset += t * h * w
            if t > 1 and t % config.temporal_patch_size:
                pad = config.temporal_patch_size - t % config.temporal_patch_size
                states = torch.cat((states, states[-1:].expand(pad, -1, -1, -1)), dim=0)
            yield states

    def forward(
        self, pixel_values: torch.Tensor, grid_thw: list[list[int]]
    ) -> list[torch.Tensor]:
        hidden = self._encode(pixel_values, grid_thw)
        return [
            self.perceive(states) for states in self._iter_item_states(hidden, grid_thw)
        ]

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded = set()
        for name, weight in weights:
            for projection, shard in (
                ("q_proj", "q"),
                ("k_proj", "k"),
                ("v_proj", "v"),
            ):
                if f".{projection}." in name:
                    name = name.replace(f".{projection}.", ".qkv.")
                    param = params[name]
                    param.weight_loader(param, weight, shard)
                    break
            else:
                param = params[name]
                getattr(param, "weight_loader", default_weight_loader)(param, weight)
            loaded.add(name)
        return loaded
