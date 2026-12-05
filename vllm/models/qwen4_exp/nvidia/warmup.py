# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small startup probes for the SM70 Qwen4Exp kernel cache."""

import torch

from vllm import envs
from vllm.config import VllmConfig
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk

from .ops.qsa_device_history import MAX_SELECTION_WIDTH, try_qsa_paged_h6
from .ple_layer import _warmup_sm70_ple_ngram_ids
from .qsa import (
    Qwen4ExpQSAAttention,
    _warmup_sm70_qsa_folded8,
    _warmup_sm70_qsa_segments,
)


def warmup_sm70_qwen4_exp_kernels(
    vllm_config: VllmConfig, device: torch.device
) -> list[str]:
    forward_context = vllm_config.compilation_config.static_forward_context
    warmed = []
    if _warmup_sm70_qsa_folded8(forward_context, vllm_config):
        warmed.append("qsa_folded8")
    if _warmup_sm70_qsa_segments(forward_context, vllm_config):
        warmed.append("qsa_segments")
    if vllm_config.kernel_config.sm70_qsa_paged_h6_dcp1 and _warmup_sm70_qsa_h6(
        forward_context, device
    ):
        warmed.append("qsa_h6")
    if _warmup_sm70_ple_ngram_ids(forward_context):
        warmed.append("ple_ngram_ids")
    if _warmup_sm70_qwen38_router(vllm_config, device):
        warmed.append("qwen38_router")
    return warmed


def _warmup_sm70_qsa_h6(
    forward_context: dict[str, torch.nn.Module], device: torch.device
) -> bool:
    cases = {
        (
            layer.kv_cache_torch_dtype,
            layer.indexer.output_width,
            layer.host_history is not None,
        )
        for layer in forward_context.values()
        if isinstance(layer, Qwen4ExpQSAAttention)
        and layer.sm70_qsa_paged_h6_dcp1
        and 0 < layer.indexer.output_width <= MAX_SELECTION_WIDTH
    }
    for dtype, width, host in cases:
        # One live hot/GPU token exercises the reader without a model forward.
        q = torch.zeros((96, 6, 256), dtype=torch.float16, device=device)
        out = torch.empty_like(q)
        kv = q.new_zeros((1, 4, 1, 256), dtype=dtype)
        indices = q.new_full((96, width), -1, dtype=torch.int32)
        indices[:, 0] = 0
        table = indices.new_zeros((1, 1))
        requests = indices.new_zeros(96)
        positions = None if host else indices.new_zeros(96, dtype=torch.int64)
        lengths = None if host else indices.new_ones(1)
        scales = {}
        if dtype == torch.int8:
            scale = q.new_ones((1, 4, 1), dtype=torch.float32)
            scales = {"k_scale_cache": scale, "v_scale_cache": scale}
        for rows in (1, 4, 8, 64, 96):
            try_qsa_paged_h6(
                q[:rows],
                kv,
                kv,
                indices[:rows],
                table,
                requests[:rows],
                positions[:rows] if positions is not None else None,
                lengths,
                out[:rows],
                q[:rows],
                **scales,
            )
    return bool(cases)


def _warmup_sm70_qwen38_router(vllm_config: VllmConfig, device: torch.device) -> bool:
    model_config = vllm_config.model_config
    config = model_config.hf_text_config
    if (
        not envs.VLLM_SM70_QWEN38_ROUTER_TOPK
        or model_config.dtype != torch.float16
        or model_config.get_num_experts() != 512
        or config.num_experts_per_tok != 10
        or not getattr(config, "norm_topk_prob", True)
    ):
        return False

    logits = torch.zeros((10, 512), dtype=torch.float16, device=device)
    for rows in (5, 9, 10):
        probe = logits[:rows]
        fused_topk(probe, probe, topk=10, renormalize=True)
    return True
