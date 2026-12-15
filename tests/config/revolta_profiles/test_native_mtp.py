# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU coverage of the Qwen API's built-in MTP defaults."""

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from vllm.engine.arg_utils import EngineArgs
from vllm.revolta_profiles import qwen_mtp, qwen_qsa
from vllm.revolta_profiles.base import RevoltaProfileContext
from vllm.utils.argparse_utils import FlexibleArgumentParser

EXPERTS = "mtp.layers.0.mlp.experts"


def model(path, quant=None, **metadata):
    return SimpleNamespace(
        model=str(path),
        revision="pinned",
        quantization=quant,
        hf_config=SimpleNamespace(quantization_config=metadata),
        hf_text_config=SimpleNamespace(mtp_num_hidden_layers=1, num_experts=2),
        is_hybrid=True,
        runner_type="generate",
    )


def serve(target, *flags, tp=4, qwen4=True):
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    # Point --model at the local draft directory: with HF_HUB_OFFLINE=1 the
    # default model id would be looked up in the Hugging Face cache.
    args = EngineArgs.from_cli_args(
        parser.parse_args(["--model", target.model, *flags])
    )
    ctx = RevoltaProfileContext(True, True, "pex_p2p", True, tp)
    qwen_qsa.apply_serving_arguments(args, target, ctx, qwen4=qwen4)
    if args.speculative_config == {}:
        return args.create_speculative_config(target, None, revolta_hybrid_serving=True)
    return args.speculative_config


def write_draft(path, fmt, *, scales=()):
    types = {
        "BF16": torch.bfloat16,
        "U8": torch.uint8,
        "F8_E4M3": torch.float8_e4m3fn,
        "F32": torch.float32,
    }
    tensors = {
        name: torch.zeros(1, dtype=types[dtype])
        for name, dtype in qwen_mtp._required_dtypes(fmt, 2).items()
    }
    for kind in scales:
        tensors[f"mtp.layers.0.self_attn.{kind}_scale"] = torch.ones(1)
    save_file(tensors, path / "draft.safetensors")
    weight_map = dict.fromkeys(tensors, "draft.safetensors")
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    return weight_map


@pytest.mark.parametrize(
    ("limit", "expected"),
    [
        (1, [(1, 1, 3)]),
        (3, [(1, 1, 3), (2, 3, 2)]),
        (4, [(1, 1, 3), (2, 4, 2)]),
        (5, [(1, 1, 3), (2, 4, 2), (5, 5, 1)]),
        (16, [(1, 1, 3), (2, 4, 2), (5, 16, 1)]),
    ],
)
def test_qwen4_schedule(tmp_path, limit, expected):
    write_draft(tmp_path, "BF16")
    spec = serve(model(tmp_path, "modelopt_fp4"), "--max-num-seqs", str(limit), tp=2)
    assert spec["num_speculative_tokens_per_batch_size"] == expected
    assert spec["use_local_argmax_reduction"] is False
    assert spec["revision"] == "pinned"


def test_explicit_spec_skips_weight_check(tmp_path, monkeypatch):
    monkeypatch.setattr(qwen_mtp, "unavailable_reason", lambda *a, **kw: pytest.fail())
    target = model(tmp_path)
    assert serve(target, "--speculative-config", "{}") is None
    assert serve(target, "--spec-method", "mtp", "--spec-tokens", "1") == {
        "method": "mtp",
        "num_speculative_tokens": 1,
    }


def test_qwen4_view_only_uses_indexed_tensors(tmp_path):
    target = model(tmp_path, "fp8", modules_to_not_convert=[EXPERTS])
    assert serve(target) is None
    weights = write_draft(tmp_path, "BF16")
    assert serve(model(tmp_path, "fp8")) is None
    assert serve(target)["num_speculative_tokens"] == 3
    # The BF16 copy still exists, but the index points to a different shard.
    key = f"{EXPERTS}.gate_up_proj"
    weights[key] = "other.safetensors"
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weights})
    )
    assert serve(target) is None
    save_file({key: torch.zeros(1, dtype=torch.float8_e4m3fn)}, tmp_path / weights[key])
    assert serve(target) is None


@pytest.mark.parametrize("fmt", ["W4A16_NVFP4", "FP8_PB_WO"])
def test_flash_next_requires_matching_experts_and_scales(tmp_path, fmt):
    layers = {
        "model.layers.0.mlp.experts": {"quant_algo": "NVFP4"},
        EXPERTS: {"quant_algo": fmt},
    }
    target = model(tmp_path, "modelopt_mixed", quantized_layers=layers)
    weights = write_draft(tmp_path, fmt)
    assert serve(target, qwen4=False)["num_speculative_tokens"] == 4
    scale = "weight_scale_2" if fmt == "W4A16_NVFP4" else "weight_scale_inv"
    del weights[f"{EXPERTS}.1.down_proj.{scale}"]
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weights})
    )
    assert serve(target, qwen4=False) is None


@pytest.mark.parametrize("kv", ["fp8", "fp8_e4m3"])
def test_flash_next_scalar_kv_needs_both_draft_scales(tmp_path, kv):
    fmt = "W4A16_NVFP4"
    target = model(
        tmp_path, "modelopt_mixed", quantized_layers={EXPERTS: {"quant_algo": fmt}}
    )
    write_draft(tmp_path, fmt, scales=("k",))
    assert serve(target, "--kv-cache-dtype", kv, qwen4=False) is None
    assert (
        serve(target, "--kv-cache-dtype", "int8", qwen4=False)["num_speculative_tokens"]
        == 4
    )
    write_draft(tmp_path, fmt, scales=("k", "v"))
    assert (
        serve(target, "--kv-cache-dtype", kv, qwen4=False)["num_speculative_tokens"]
        == 4
    )


def test_only_decoding_instances_get_automatic_mtp(tmp_path):
    write_draft(tmp_path, "BF16")
    target = model(tmp_path)
    assert serve(target, "--mm-encoder-only") is None
    for role in ("ec_producer", "ec_consumer", "ec_both"):
        ec = json.dumps({"ec_connector": "ECExampleConnector", "ec_role": role})
        spec = serve(target, "--ec-transfer-config", ec)
        if role == "ec_producer":
            assert spec is None
        else:
            assert spec["num_speculative_tokens"] == 3
