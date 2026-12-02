# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Expand one Hy4 sliding-window request at a time for Flash-V100."""

from typing import TYPE_CHECKING

import torch

from .cache import QuerySpan
from .dcp import apply_attn_sink
from .kernels import is_ds_mla_cache, unpack_ds_mla_torch

if TYPE_CHECKING:
    from .attention import HYV4FlashAttention


def prefill_requests(spans: tuple[QuerySpan, ...], verify_rows: int) -> set[int]:
    # MRV2 schedules one token plus at most the configured draft tokens for
    # verification. Keep short chunks ambiguous rather than routing verify here.
    return {
        req for req, span in enumerate(spans) if span.end - span.begin > verify_rows
    }


def expand_window_kv(
    layer: "HYV4FlashAttention", table: torch.Tensor, span: QuerySpan
) -> tuple[torch.Tensor, torch.Tensor]:
    cache = layer.attn.kv_cache
    page = cache.shape[1]
    # Flash aligns query i with key i + N - M, i.e. the i-th newly written row.
    pos = torch.arange(
        max(0, span.prefix - layer.window + 1), span.length, device=cache.device
    )
    rows = cache[table[pos // page].long(), pos % page]
    if is_ds_mla_cache(cache):
        rows = unpack_ds_mla_torch(rows, layer.kv_lora_rank)
    latent, rope = rows.split((layer.kv_lora_rank, layer.qk_rope_head_dim), dim=-1)
    kv = layer.kv_b_proj(latent.contiguous())[0].view(
        -1, layer.num_local_heads, layer.qk_nope_head_dim + layer.v_head_dim
    )
    key, value = kv.transpose(0, 1).split(
        (layer.qk_nope_head_dim, layer.v_head_dim), dim=-1
    )
    key = torch.cat((key, rope.expand(layer.num_local_heads, -1, -1)), dim=-1)
    return key.unsqueeze(0), value.contiguous().unsqueeze(0)


def flash_window_attention(
    layer: "HYV4FlashAttention",
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> torch.Tensor:
    from flash_attn_v100.flash_attn_interface import _flash_attn_forward

    q = torch.cat((q_nope.transpose(0, 1), q_pe.transpose(0, 1)), dim=-1)
    out, lse, _, _ = _flash_attn_forward(
        q.unsqueeze(0),
        key,
        value,
        None,
        0.0,
        layer.scaling,
        True,
        layer.window - 1,
        0,
        0.0,
        None,
        False,
    )
    return apply_attn_sink(
        out[0].transpose(0, 1), lse[0].transpose(0, 1), layer.learnable_sink_param
    )


def window_prefill(
    layer: "HYV4FlashAttention",
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    table: torch.Tensor,
    span: QuerySpan,
) -> torch.Tensor:
    key, value = expand_window_kv(layer, table, span)
    return flash_window_attention(layer, q_nope, q_pe, key, value)
