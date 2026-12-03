# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import hashlib
import json
import math
import os
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory

import gguf
import torch
from filelock import FileLock
from safetensors import safe_open

from vllm import envs

from .native import LLAMA_CPP_BUILD, file_sha256

# Tensor layout and metadata follow llama.cpp b12931:
# conversion/qwen3vl.py, conversion/hy_v4_flash.py, and gguf-py/gguf/tensor_mapping.py.
_CONVERTER_VERSION = 1
_QWEN_BLOCK = {
    "attn.proj": "attn_out",
    "attn.qkv": "attn_qkv",
    "mlp.linear_fc1": "ffn_up",
    "mlp.linear_fc2": "ffn_down",
    "norm1": "ln1",
    "norm2": "ln2",
}
_HY4_BLOCK = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_out",
    "mlp.dense_h_to_4h": "ffn_up",
    "mlp.dense_4h_to_h": "ffn_down",
    "input_layernorm": "ln1",
    "post_attention_layernorm": "ln2",
}
_QWEN_TOWER = {
    "patch_embed.proj": "v.patch_embd",
    "pos_embed": "v.position_embd",
    "merger.norm": "v.post_ln",
    "merger.linear_fc1": "mm.0",
    "merger.linear_fc2": "mm.2",
}
_HY4_TOWER = {
    "embeddings.patch_embedding": "v.patch_embd",
    "embeddings.position_embedding": "v.position_embd",
    "perceive.norm": "mm.pre_norm",
    "perceive.proj.0": "mm.0",
    "perceive.proj.2": "mm.2",
}


def _publish(writer: gguf.GGUFWriter, target: Path) -> None:
    with TemporaryDirectory(dir=target.parent) as tmp:
        path = Path(tmp) / target.name
        try:
            writer.write_header_to_file(path)
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
        finally:
            writer.close()
        os.replace(path, target)


def _write_vocab(target: Path, model: Path) -> None:
    tokenizer = json.loads((model / "tokenizer.json").read_text())
    tokenizer_config = json.loads((model / "tokenizer_config.json").read_text())
    # GPT-2's reversible byte-to-Unicode alphabet.
    byte_symbols = [*range(33, 127), *range(161, 173), *range(174, 256)]
    tokens = [chr(i) for i in byte_symbols]
    tokens.extend(chr(256 + i) for i in range(256 - len(tokens)))
    normal = gguf.TokenType.NORMAL
    types = [normal] * len(tokens)

    added = tokenizer["added_tokens"] + list(
        tokenizer_config.get("added_tokens_decoder", {}).values()
    )
    seen = set(tokens)
    for entry in added:
        content = entry["content"]
        if content not in seen:
            seen.add(content)
            tokens.append(content)
            types.append(
                gguf.TokenType.CONTROL
                if entry.get("special")
                else gguf.TokenType.USER_DEFINED
            )

    # The BPE loader requires a merge. Only internal media markers are
    # tokenized, and their IDs are local to this vocabulary.
    merge = tokens[0] + tokens[0]
    if merge not in seen:
        tokens.append(merge)
        types.append(normal)
    # The vocab-only loader skips text hyperparameters. Both projectors use
    # the architecture's M-RoPE type, including Hy4.
    writer = gguf.GGUFWriter(target, "qwen3vl")
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("default")
    writer.add_token_list(tokens)
    writer.add_token_types(types)
    writer.add_token_merges([f"{tokens[0]} {tokens[0]}"])
    _publish(writer, target)


def _vision_metadata(
    writer: gguf.GGUFWriter, config: dict, image: dict, video: dict, qwen: bool
) -> None:
    depth = config["depth"] if qwen else config["num_hidden_layers"]
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
    writer.add_clip_has_vision_encoder(True)
    writer.add_clip_projector_type("qwen3vl_merger" if qwen else "hy_v4_flash")
    writer.add_vision_projection_dim(config["out_hidden_size"])
    writer.add_vision_patch_size(config["patch_size"])
    writer.add_vision_spatial_merge_size(config["spatial_merge_size"])
    writer.add_vision_embedding_length(config["hidden_size"])
    writer.add_vision_feed_forward_length(config["intermediate_size"])
    writer.add_vision_block_count(depth)
    writer.add_vision_head_count(
        config["num_heads"] if qwen else config["num_attention_heads"]
    )
    writer.add_vision_image_mean(image["image_mean"])
    writer.add_vision_image_std(image["image_std"])
    writer.add_vision_use_gelu(True)
    if qwen:
        writer.add_vision_image_size(
            config.get("image_size")
            or math.isqrt(config["num_position_embeddings"]) * config["patch_size"]
        )
        writer.add_vision_attention_layernorm_eps(1e-6)
        writer.add_array(
            "clip.vision.is_deepstack_layers",
            [i in config["deepstack_visual_indexes"] for i in range(depth)],
        )
    else:
        writer.add_vision_image_size(config["max_image_size"])
        writer.add_vision_attention_layernorm_eps(config["rms_norm_eps"])
    # The processor already resized the input. Hy4's video frames can be
    # smaller than its image minimum. The upper bounds cover both processors.
    writer.add_uint32("clip.vision.image_min_pixels", 1)
    writer.add_uint32(
        "clip.vision.image_max_pixels",
        max(image["size"]["longest_edge"], video["size"]["longest_edge"]),
    )


def _map_tensor(
    name: str, tensor: torch.Tensor, config: dict, qwen: bool
) -> Iterable[tuple[str, torch.Tensor]]:
    if qwen:
        name = name.removeprefix("model.").removeprefix("visual.")
        if name == "patch_embed.proj.weight":
            yield "v.patch_embd.weight", tensor[:, :, 0]
            yield "v.patch_embd.weight.1", tensor[:, :, 1]
            return
        if name.startswith("deepstack_merger_list."):
            _, index, rest = name.split(".", 2)
            layer = config["deepstack_visual_indexes"][int(index)]
            stem, suffix = rest.rsplit(".", 1)
            part = {"norm": "norm", "linear_fc1": "fc1", "linear_fc2": "fc2"}[stem]
            yield f"v.deepstack.{layer}.{part}.{suffix}", tensor
            return
    else:
        name = name.removeprefix("vit.").removeprefix("vit.")
        if name == "embeddings.position_embedding.weight":
            tensor = tensor[1:]
        if name == "perceive.image_newline":
            yield "v.image_newline", tensor
            return

    stem, suffix = name.rsplit(".", 1)
    if stem.startswith(("blocks.", "layers.")):
        _, layer, part = stem.split(".", 2)
        stem = f"v.blk.{layer}.{(_QWEN_BLOCK if qwen else _HY4_BLOCK)[part]}"
    else:
        stem = (_QWEN_TOWER if qwen else _HY4_TOWER)[stem]
    yield f"{stem}.{suffix}", tensor


def _write_mmproj(
    target: Path, config: dict, image: dict, video: dict, shards: dict[Path, list[str]]
) -> None:
    qwen = config["model_type"] == "qwen4_exp"
    vision = config["vision_config"]
    writer = gguf.GGUFWriter(target, "clip")
    _vision_metadata(writer, vision, image, video, qwen)
    for path, names in shards.items():
        with safe_open(path, framework="pt") as shard:
            for name in names:
                for new_name, tensor in _map_tensor(
                    name, shard.get_tensor(name), vision, qwen
                ):
                    dtype = (
                        torch.float32
                        if tensor.ndim == 1 or new_name == "v.position_embd.weight"
                        else torch.float16
                    )
                    writer.add_tensor(new_name, tensor.to(dtype).contiguous().numpy())
    _publish(writer, target)


def processor_configs(model: Path, qwen: bool) -> tuple[dict, dict]:
    if qwen:
        return (
            json.loads((model / "preprocessor_config.json").read_text()),
            json.loads((model / "video_preprocessor_config.json").read_text()),
        )
    config = json.loads((model / "processor_config.json").read_text())
    return config["image_processor"], config["video_processor"]


def _cache_path(filename: str, files: Iterable[Path]) -> Path:
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(file_sha256(path))
    return (
        Path(envs.VLLM_CACHE_ROOT)
        / "mtmd"
        / LLAMA_CPP_BUILD
        / str(_CONVERTER_VERSION)
        / digest.hexdigest()
        / filename
    )


def prepare_gguf(model: Path, image: dict, video: dict) -> tuple[Path, Path]:
    config_path = model / "config.json"
    config = json.loads(config_path.read_text())
    qwen = config["model_type"] == "qwen4_exp"
    vocab = _cache_path(
        "vocab.gguf",
        (config_path, model / "tokenizer.json", model / "tokenizer_config.json"),
    )
    vocab.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(vocab) + ".lock"):
        if not vocab.is_file():
            _write_vocab(vocab, model)

    index = model / "model.safetensors.index.json"
    weight_map = json.loads(index.read_text())["weight_map"]
    prefixes = ("model.visual.", "visual.") if qwen else ("vit.",)
    shards: dict[Path, list[str]] = defaultdict(list)
    for name, filename in weight_map.items():
        if name.startswith(prefixes):
            shards[model / filename].append(name)
    processors = (
        ("preprocessor_config.json", "video_preprocessor_config.json")
        if qwen
        else ("processor_config.json",)
    )
    projector = _cache_path(
        "mmproj.gguf",
        (config_path, index, *shards, *(model / name for name in processors)),
    )
    projector.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(projector) + ".lock"):
        if not projector.is_file():
            _write_mmproj(projector, config, image, video, shards)
    return vocab, projector
