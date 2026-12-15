# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the indexed draft weights before enabling a Qwen serving default."""

import json
from collections import defaultdict
from typing import Any

_EXPERTS = "mtp.layers.0.mlp.experts"


def _required_dtypes(expert_format: str, num_experts: int) -> dict[str, str]:
    # Both supported drafts have one layer and the same non-expert weights.
    modules = [
        "fc_embedding",
        "fc_hidden",
        "pre_fc_norm_embedding",
        "pre_fc_norm_hidden",
        "layers.0.self_attn.indexer.index_qk_proj",
        "layers.0.self_attn.indexer.k_layernorm",
        "layers.0.self_attn.indexer.q_layernorm",
        "layers.0.mlp.gate",
        "layers.0.mlp.shared_expert_gate",
    ]
    modules.extend(
        f"layers.0.self_attn.{name}"
        for name in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")
    )
    projections = ("gate_proj", "up_proj", "down_proj")
    modules.extend(f"layers.0.mlp.shared_expert.{name}" for name in projections)
    for prefix in (
        "hyper_connection_mixer",
        "layers.0.attn_hyper_connection",
        "layers.0.mlp_hyper_connection",
    ):
        modules.extend(
            f"{prefix}.{name}"
            for name in ("hc_norm", "input_mix_weight_down", "input_mix_weight_up")
        )
        if prefix != "hyper_connection_mixer":
            modules.append(f"{prefix}.block_inject_weight")
    required = {f"mtp.{name}.weight": "BF16" for name in modules}
    if expert_format == "BF16":
        required[f"{_EXPERTS}.gate_up_proj"] = "BF16"
        required[f"{_EXPERTS}.down_proj"] = "BF16"
    else:
        suffixes = (
            {"weight": "U8", "weight_scale": "F8_E4M3", "weight_scale_2": "F32"}
            if expert_format == "W4A16_NVFP4"
            else {"weight": "F8_E4M3", "weight_scale_inv": "BF16"}
        )
        for i in range(num_experts):
            for proj in projections:
                for suffix, dtype in suffixes.items():
                    required[f"{_EXPERTS}.{i}.{proj}.{suffix}"] = dtype
    return required


def _check_index(model: Any, expert_format: str, kv_cache_dtype: str) -> str | None:
    from safetensors import safe_open

    from vllm.transformers_utils.repo_utils import try_get_local_file

    index = try_get_local_file(
        model.model, "model.safetensors.index.json", model.revision
    )
    if index is None:
        return "no local safetensors index to verify the built-in draft"
    weight_map = json.loads(index.read_text())["weight_map"]
    required = _required_dtypes(expert_format, model.hf_text_config.num_experts)
    if kv_cache_dtype in ("fp8", "fp8_e4m3"):
        # Scalar E4M3 rejects a draft without calibrated K/V scales.
        required["mtp.layers.0.self_attn.k_scale"] = "F32"
        required["mtp.layers.0.self_attn.v_scale"] = "F32"
    # A view can reuse shards that contain other, unselected MTP tensors.
    by_shard: dict[str, list[str]] = defaultdict(list)
    for name in required:
        if name not in weight_map:
            return f"missing draft tensor {name}"
        by_shard[weight_map[name]].append(name)
    for shard, names in by_shard.items():
        with safe_open(index.parent / shard, framework="pt") as f:
            for name in names:
                if f.get_slice(name).get_dtype() != required[name]:
                    return f"expected {required[name]} for {name}"
    return None


def unavailable_reason(model: Any, kv_cache_dtype: str, *, qwen4: bool) -> str | None:
    from vllm.revolta_profile import has_nvfp4_weights

    if getattr(model.hf_text_config, "mtp_num_hidden_layers", 0) != 1:
        return "no supported built-in MTP layer"
    quant = getattr(model.hf_config, "quantization_config", None) or {}
    if qwen4:
        if model.quantization == "fp8":
            if _EXPERTS not in quant.get("modules_to_not_convert", []):
                return "use the Qwen4 FP8 checkpoint view with BF16 MTP experts"
        elif model.quantization is not None and not has_nvfp4_weights(model):
            return "no documented Qwen4 draft for this format"
        expert_format = "BF16"
    else:
        layers = quant.get("quantized_layers", {})
        expert_format = layers.get(_EXPERTS, {}).get("quant_algo")
        if not has_nvfp4_weights(model) or expert_format not in (
            "W4A16_NVFP4",
            "FP8_PB_WO",
        ):
            return "specify the matching Flash-Next draft with --speculative-config"
    try:
        return _check_index(model, expert_format, kv_cache_dtype)
    except Exception as exc:
        # Missing shards and unreadable headers must not prevent target-only serving.
        return f"could not verify indexed MTP weights ({exc})"
