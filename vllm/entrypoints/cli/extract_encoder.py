# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Extract the checkpoint subset that an `--mm-encoder-only` instance loads.

The new directory holds the model's small files unchanged and one safetensors
file with the tensors the encoder instance reads, selected by the model's own
encoder weight filter and copied without conversion.
"""

import argparse
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from vllm.entrypoints.cli.types import CLISubcommand

INDEX_FILE = "model.safetensors.index.json"
ENCODER_FILE = "model-encoder.safetensors"


def encoder_weight_filter(
    architecture: str, video_pruning: bool
) -> Callable[[str], bool]:
    """Return the model's own test for an encoder-only checkpoint tensor."""
    if architecture in {
        "Qwen4ExpForConditionalGeneration",
        "Qwen4MoeForConditionalGeneration",
    }:
        from vllm.models.qwen4_exp.nvidia.model import (
            MARKER_EMBED_WEIGHTS_MAPPER,
            Qwen4ExpForConditionalGeneration,
        )

        mapper = Qwen4ExpForConditionalGeneration.hf_to_vllm_mapper
        if video_pruning:
            mapper = mapper | MARKER_EMBED_WEIGHTS_MAPPER
        # Stand-in for the model instance: the filter reads only the mapper.
        qwen: Any = SimpleNamespace(hf_to_vllm_mapper=mapper)
        return lambda name: Qwen4ExpForConditionalGeneration._is_encoder_weight(
            qwen, name
        )
    if architecture == "HYV4FlashVLForConditionalGeneration":
        from vllm.models.hy_v4_flash.nvidia.vl_model import (
            HYV4FlashVLForConditionalGeneration,
        )

        hy4: Any = SimpleNamespace(visual=True, encoder_only=True)
        return lambda name: not (
            HYV4FlashVLForConditionalGeneration.skip_checkpoint_weight(hy4, name)
        )
    raise ValueError(f"No encoder-only weight filter for {architecture}")


def extract_encoder_checkpoint(
    source: Path, destination: Path, video_pruning: bool = False
) -> dict[str, str]:
    """Write the encoder-only checkpoint of *source* to a new *destination*."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    from vllm.transformers_utils.config import get_config

    architecture = get_config(source, trust_remote_code=False).architectures[0]
    is_encoder_weight = encoder_weight_filter(architecture, video_pruning)
    index = json.loads((source / INDEX_FILE).read_text())
    by_file: dict[str, list[str]] = {}
    for name, filename in index["weight_map"].items():
        if is_encoder_weight(name):
            by_file.setdefault(filename, []).append(name)
    if not by_file:
        raise ValueError(f"{source} has no encoder weights for {architecture}")

    destination.mkdir(parents=True)
    for path in sorted(source.iterdir()):
        if path.is_file() and path.suffix != ".safetensors" and path.name != INDEX_FILE:
            shutil.copy2(path, destination / path.name)

    tensors = {}
    for filename, names in sorted(by_file.items()):
        with safe_open(source / filename, framework="pt", device="cpu") as f:
            for name in names:
                tensors[name] = f.get_tensor(name)
    save_file(tensors, destination / ENCODER_FILE, metadata={"format": "pt"})
    weight_map = dict.fromkeys(sorted(tensors), ENCODER_FILE)
    total_size = sum(t.numel() * t.element_size() for t in tensors.values())
    new_index = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    (destination / INDEX_FILE).write_text(json.dumps(new_index, indent=2) + "\n")
    return weight_map


class ExtractEncoderSubcommand(CLISubcommand):
    name = "extract-encoder"

    @staticmethod
    def cmd(args: argparse.Namespace) -> None:
        weight_map = extract_encoder_checkpoint(
            Path(args.model), Path(args.output_dir), args.video_pruning
        )
        print(f"Wrote {len(weight_map)} encoder tensors to {args.output_dir}")

    def subparser_init(self, subparsers):
        parser = subparsers.add_parser(
            self.name,
            help="Extract the checkpoint files an --mm-encoder-only instance loads",
            description=__doc__,
        )
        parser.add_argument(
            "--model", required=True, help="Local model checkpoint directory"
        )
        parser.add_argument(
            "--output-dir", required=True, help="New directory to create"
        )
        parser.add_argument(
            "--video-pruning",
            action="store_true",
            help="Also keep the text embedding table that a Qwen4Exp encoder "
            "instance started with --video-pruning-rate above 0 loads",
        )
        return parser


def cmd_init():
    return [ExtractEncoderSubcommand()]
