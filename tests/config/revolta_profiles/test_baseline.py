# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Evaluate the launch defaults with metadata only and a simulated TP4 host."""

import importlib.util
import json
import logging
import os
import sys
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch
from pydantic import TypeAdapter

from vllm import envs, platforms, revolta_profile
from vllm.config import CompilationMode, CUDAGraphMode, VllmConfig
from vllm.engine import arg_utils
from vllm.engine.arg_utils import EngineArgs
from vllm.platforms.interface import DeviceCapability
from vllm.platforms.sm70_interconnect import _InterconnectDecision
from vllm.usage.usage_lib import UsageContext

SNAPSHOT = Path(__file__).with_name("baseline_snapshot.json")
MODELS = {
    "Qwen4ExpForCausalLM": "qfn",
    "Qwen4ExpForConditionalGeneration": "qfn",
    "Qwen4MoeForConditionalGeneration": "qwen4",
    "HYV4FlashForCausalLM": "hy4",
    "HYV4FlashVLForConditionalGeneration": "hy4",
}
QUANTIZATION = {
    "awq": {"quant_method": "awq", "bits": 4, "group_size": 32, "zero_point": True},
    "nvfp4": {"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16},
    "mixed": {
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": {
            "model.layers.0.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16}
        },
    },
    "fp8": {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [128, 128],
    },
    "bf16": None,
}
MODEL_QUANTS = {
    "qfn": {"awq", "nvfp4", "mixed"},
    "qwen4": {"nvfp4", "fp8", "bf16"},
    "hy4": {"awq", "nvfp4"},
}
SPECS = [
    ("none", 0),
    *[("mtp", k) for k in range(1, 6)],
    *[("dflash", k) for k in range(1, 8)],
    ("dflash", None),  # Default to the checkpoint's native width.
]
KV = {
    "gpu": (
        "auto",
        "float16",
        "fp8",
        "fp8_e4m3",
        "int8",
        "int8_per_token_head",
        "fp8_per_token_head",
        "int8_ds_mla",
        "fp8_ds_mla",
    ),
    "host": ("auto", "float16", "int8", "int8_ds_mla"),
}
INTERCONNECTS = ("no_p2p", "nvlink", "pex_p2p")

# Capture public sub-configs and provenance, without object identities or paths.
CONFIGS = (
    "attention_config",
    "cache_config",
    "compilation_config",
    "kernel_config",
    "load_config",
    "mamba_config",
    "scheduler_config",
)


def skip_reason(family, quant, method, placement, dtype):
    if quant not in MODEL_QUANTS[family]:
        return "checkpoint format outside model scope"
    if family == "hy4" and method != "none":
        return "Hy4 uses DFly2, outside the requested methods"
    if placement == "host" and family == "qwen4":
        return "Qwen4-35B-A3B Host KV unsupported"
    if family == "hy4" and dtype not in (
        "auto",
        "float16",
        "int8_ds_mla",
        "fp8_ds_mla",
    ):
        return "Hy4 uses MLA KV formats"
    if family != "hy4" and dtype.endswith("_ds_mla"):
        return "MLA KV format for a QSA model"
    if family == "qwen4" and dtype in ("fp8", "fp8_e4m3", "fp8_per_token_head"):
        return "Qwen4-35B-A3B documents INT8 and FP16 KV"
    return None


def write_config(path, config):
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return str(path)


def target_metadata(architecture, family, quant):
    config: dict[str, Any]
    if family == "hy4":
        config = {"model_type": "hy_v4_flash", "architectures": [architecture]}
        if architecture == "HYV4FlashVLForConditionalGeneration":
            config.update(text_config={}, vision_config={})
    else:
        qwen4 = family == "qwen4"
        text = {
            "model_type": "qwen4_moe_text" if qwen4 else "qwen4_exp_text",
            "hidden_size": 2048 if qwen4 else 2560,
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"],
            "num_attention_heads": 16 if qwen4 else 24,
            "head_dim": 256,
            "num_key_value_heads": 4 if qwen4 else 2,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32 if qwen4 else 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "moe_intermediate_size": 512 if qwen4 else 640,
            "num_experts": 256 if qwen4 else 512,
            "num_experts_per_tok": 8 if qwen4 else 10,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "mtp_num_hidden_layers": 1,
        }
        config = {
            "model_type": "qwen4_moe" if qwen4 else "qwen4_exp",
            "architectures": [architecture],
            "text_config": text,
            "dtype": "bfloat16",
        }
        if architecture.endswith("ConditionalGeneration"):
            config["vision_config"] = {}
    if QUANTIZATION[quant] is not None:
        config["quantization_config"] = QUANTIZATION[quant]
    return config


def dump_config(config, **kwargs):
    return config_adapter(config.__class__).dump_python(config, mode="json", **kwargs)


@lru_cache
def config_adapter(config_type):
    return TypeAdapter(config_type)


def capture(configs, initial_env, root):
    result = {name: dump_config(configs[name]) for name in CONFIGS}
    transfer = configs["kv_transfer_config"]
    result["kv_transfer_config"] = (
        dump_config(transfer, exclude={"engine_id"}) if transfer else None
    )
    parallel = configs["parallel_config"]
    result["parallel_config"] = {
        "enable_hc_sp": parallel.enable_hc_sp,
        "disable_custom_all_reduce": parallel.disable_custom_all_reduce,
        "disable_nccl_for_dp_synchronization": (
            parallel.disable_nccl_for_dp_synchronization
        ),
        "dcp_comm_backend": parallel.dcp_comm_backend,
        "worker_cls": parallel.worker_cls,
    }
    model = configs["model_config"]
    result["model_config"] = {
        "dtype": str(model.dtype),
        "quantization": model.quantization,
        "max_model_len": model.max_model_len,
        "disable_cascade_attn": model.disable_cascade_attn,
        "multimodal_config": (
            dump_config(model.multimodal_config) if model.multimodal_config else None
        ),
    }
    spec = configs["speculative_config"]
    result["speculative_config"] = None
    if spec is not None:
        values = dump_config(
            spec,
            exclude={
                "target_model_config",
                "target_parallel_config",
                "draft_model_config",
                "draft_parallel_config",
            },
        )
        values["model"] = Path(spec.model).relative_to(root).as_posix()
        values["draft_model"] = {
            "architecture": spec.draft_model_config.architecture,
            "dtype": str(spec.draft_model_config.dtype),
            "quantization": spec.draft_model_config.quantization,
            "max_model_len": spec.draft_model_config.max_model_len,
            "tensor_parallel_size": spec.draft_parallel_config.tensor_parallel_size,
        }
        values["resolved_dflash2_lookup"] = spec.resolved_dflash2_lookup.model_dump(
            mode="json"
        )
        result["speculative_config"] = values
    result["environment"] = {
        name: value
        for name, value in os.environ.items()
        if initial_env.get(name) != value and name != "TORCHINDUCTOR_CACHE_DIR"
    }
    capture_provenance(result)
    return result


def capture_provenance(result):
    # Store the JSON payload as fields so sources and values can be shared
    # across rows. Its whitespace is irrelevant to the environment contract.
    provenance = result["environment"].pop("VLLM_REVOLTA_PROFILE_PROVENANCE", None)
    result["profile_provenance"] = None
    if provenance is not None:
        payload = json.loads(provenance)
        result["profile_provenance"] = {
            "version": payload["version"],
            **payload["values"],
        }


def set_platform(patch):
    # The source-only CPU test runner has no native op registration module.
    # Config resolution uses the CUDA platform's Python methods only.
    with pytest.MonkeyPatch.context() as imports:
        if "vllm._C" not in sys.modules and importlib.util.find_spec("vllm._C") is None:
            imports.setitem(sys.modules, "vllm._C", ModuleType("vllm._C"))
        from vllm.platforms.cuda import CudaPlatformBase

    class Sm70Platform(CudaPlatformBase):
        @classmethod
        def device_count(cls):
            return 4

        @classmethod
        def get_device_capability(cls, device_id=None):
            return DeviceCapability(7, 0)

        @classmethod
        def get_device_name(cls, device_id=0):
            return "Tesla V100"

        @classmethod
        def get_device_total_memory(cls, device_id=0):
            return 32 * 2**30

    # Keep the object identity used by modules that imported current_platform.
    patch.setattr(platforms.current_platform, "__class__", Sm70Platform)
    patch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    patch.setattr("vllm.config.vllm.HAS_TRITON", True)
    patch.setattr(revolta_profile, "_cuda_ids_name_nvml_devices", lambda _: True)


def speculative_args(root, architecture, family, quant, method, width):
    if method == "none":
        return None
    spec = {"method": method}
    if width is not None:
        spec["num_speculative_tokens"] = width
    if method == "dflash":
        spec["model"] = write_config(
            root / "dflash2",
            {
                "model_type": "qwen3",
                "architectures": ["DFlash2DraftModel"],
                "hidden_size": 2048 if family == "qwen4" else 2560,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "max_position_embeddings": 32768,
                "dflash_config": {
                    "selector_top_k": 16,
                    "block_size": 8,
                    "target_feature_reduction": (
                        "hc_block_input" if family == "qwen4" else "hc_mean"
                    ),
                },
            },
        )
    elif method == "mtp" and family == "qfn" and quant != "mixed":
        spec["model"] = write_config(
            root / "mtp-fp8",
            target_metadata(architecture, family, "fp8"),
        )
        spec["quantization"] = "fp8"
    return spec


def evaluate(root, patch, case, *, env=None, **overrides):
    architecture, quant, method, width, placement, dtype, link, api = case
    family = MODELS[architecture]
    root = root / architecture / quant
    target = write_config(root / "target", target_metadata(architecture, family, quant))
    spec = speculative_args(root, architecture, family, quant, method, width)
    kernel = {}
    if placement == "host":
        host_kv: dict[str, Any] = {"enabled": True, "host_store_gib": 48}
        if family == "hy4":
            host_kv.update(prefill_gather="passes", staged_writethrough=False)
        kernel["long_context_kv"] = host_kv

    # Model-registry subprocesses also stay on the CPU.
    patch.setattr(
        os,
        "environ",
        {
            "VLLM_TARGET_DEVICE": "cpu",
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1",
            **(env or {}),
        },
    )
    patch.setattr(revolta_profile, "_PROFILE_VALUES", {})
    patch.setattr(revolta_profile, "_INITIAL_ENV", {})
    patch.setattr(revolta_profile, "_INHERITED_PROVENANCE", {})
    patch.setattr(
        revolta_profile,
        "_select_sm70_interconnect",
        lambda *_args: _InterconnectDecision(mode=link),
    )
    initial_env = dict(os.environ)
    kernel.update(overrides.pop("kernel_config", {}))
    args = EngineArgs(
        model=target,
        dtype="float16",
        max_model_len=16384,
        skip_tokenizer_init=True,
        tensor_parallel_size=4,
        decode_context_parallel_size={"qfn": 2, "qwen4": 1, "hy4": 4}[family],
        distributed_executor_backend="mp",
        disable_custom_all_reduce=link == "no_p2p",
        speculative_config=spec,
        kv_cache_dtype=dtype,
        kernel_config=kernel,
        kv_transfer_config=(
            {"kv_connector": "OffloadingConnector", "kv_role": "kv_both"}
            if placement == "host"
            else None
        ),
        **overrides,
    )
    stages = {}

    def make_config(**configs):
        stages["engine"] = capture(configs, initial_env, root)
        return VllmConfig(**configs)

    patch.setattr(arg_utils, "VllmConfig", make_config)
    config = args.create_engine_config(
        usage_context=UsageContext.OPENAI_API_SERVER if api else UsageContext.LLM_CLASS
    )
    stages["resolved"] = capture(vars(config), initial_env, root)
    stages["resolved"]["runner_config"] = {
        "use_v2_model_runner": config.use_v2_model_runner
    }
    return stages, config


def evaluate_matrix(root, patch):
    set_platform(patch)
    envs.disable_envs_cache()
    skipped: Counter[str] = Counter()
    cases = {}
    for arch, quant, (method, width), (placement, dtype), link, api in product(
        MODELS,
        QUANTIZATION,
        SPECS,
        [(place, dtype) for place in KV for dtype in KV[place]],
        INTERCONNECTS,
        (False, True),
    ):
        reason = skip_reason(MODELS[arch], quant, method, placement, dtype)
        if reason is not None:
            skipped[reason] += 1
            continue
        case = (arch, quant, method, width, placement, dtype, link, api)
        key = "/".join(map(str, case))
        with pytest.MonkeyPatch.context() as cell_patch:
            cases[key], _ = evaluate(root, cell_patch, case)
    return cases, dict(skipped)


def pack_section(records):
    # Each field has a small pool of distinct JSON values. An absent key uses
    # a null index. A field containing JSON null has an ordinary pool index.
    fields = sorted({key for record in records if record for key in record})
    values: dict[str, dict[str, int]] = {field: {} for field in fields}
    rows: list[list[int | None] | None] = []
    for record in records:
        if record is None:
            rows.append(None)
            continue
        row = []
        for field in fields:
            index = None
            if field in record:
                pool = values[field]
                encoded = json.dumps(record[field], sort_keys=True)
                index = pool.setdefault(encoded, len(pool))
            row.append(index)
        rows.append(row)
    return {
        "fields": {
            field: [json.loads(value) for value in pool]
            for field, pool in values.items()
        },
        "rows": rows,
    }


def unpack_section(section):
    fields = section["fields"]
    return [
        {
            field: pool[index]
            for (field, pool), index in zip(fields.items(), row, strict=True)
            if index is not None
        }
        if row is not None
        else None
        for row in section["rows"]
    ]


def pack(cases, skipped):
    columns = sorted(
        (stage, name)
        for stage, configs in next(iter(cases.values())).items()
        for name in configs
    )
    sections: dict[str, dict[str, int]] = {}
    rows: dict[str, dict[str, list[int]]] = {}
    for case, stages in sorted(cases.items()):
        row = []
        for stage, name in columns:
            values = sections.setdefault(name, {})
            encoded = json.dumps(stages[stage][name], sort_keys=True)
            row.append(values.setdefault(encoded, len(values)))
        architecture, _, arguments = case.partition("/")
        rows.setdefault(architecture, {})[arguments] = row
    return {
        "cases": rows,
        "columns": columns,
        "sections": {
            name: pack_section([json.loads(value) for value in values])
            for name, values in sections.items()
        },
        "skipped": skipped,
    }


@pytest.mark.parametrize("capture_sizes", [None, [5, 100]])
def test_flash_next_mtp_sizes_follow_final_split_policy(
    tmp_path, monkeypatch, capture_sizes
):
    set_platform(monkeypatch)
    envs.disable_envs_cache()
    case = ("Qwen4ExpForCausalLM", "awq", "mtp", 4, "gpu", "auto", "nvlink", True)
    stages, _ = evaluate(
        tmp_path,
        monkeypatch,
        case,
        env={
            "VLLM_1CAT_DISABLE_SM70_MTP_DEFAULTS": "0",
            "VLLM_SM70_QWEN38_WIDE_M_CAPTURE": "0",
        },
        max_num_seqs=32,
        kernel_config={"sm70_graph_sizes": {"speculative_request_sizes": [20]}},
        compilation_config=(
            {} if capture_sizes is None else {"cudagraph_capture_sizes": capture_sizes}
        ),
    )
    resolved = stages["resolved"]
    assert resolved["environment"]["VLLM_SM70_MTP_SPLIT_DRAFT_CUDAGRAPHS"] == "1"
    expected = [5, 80] if capture_sizes is None else capture_sizes
    assert resolved["compilation_config"]["cudagraph_capture_sizes"] == expected
    assert resolved["compilation_config"]["max_cudagraph_capture_size"] == max(expected)


@pytest.mark.parametrize("capture_sizes", [None, [5, 100]])
def test_flash_next_mtp_no_compile_capture_sizes(tmp_path, monkeypatch, capture_sizes):
    set_platform(monkeypatch)
    envs.disable_envs_cache()
    case = ("Qwen4ExpForCausalLM", "awq", "mtp", 4, "gpu", "auto", "nvlink", True)
    _, config = evaluate(
        tmp_path,
        monkeypatch,
        case,
        env={
            "VLLM_1CAT_DISABLE_SM70_MTP_DEFAULTS": "0",
            "VLLM_SM70_FLASH_V100_DECODE_GRAPH_NO_COMPILE": "1",
            "VLLM_SM70_MTP_SPLIT_DRAFT_CUDAGRAPHS": "1",
            "VLLM_SM70_QWEN38_WIDE_M_CAPTURE": "0",
        },
        max_num_seqs=32,
        compilation_config=(
            {} if capture_sizes is None else {"cudagraph_capture_sizes": capture_sizes}
        ),
    )
    compilation = config.compilation_config
    assert compilation.mode == CompilationMode.NONE
    assert compilation.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
    # main's automatic split MTP4 verifier table for this launch.
    expected = (
        [5, 10, 15, 20, 30, 40, 60, 80] if capture_sizes is None else capture_sizes
    )
    assert compilation.cudagraph_capture_sizes == expected
    assert compilation.max_cudagraph_capture_size == expected[-1]
    compilation.adjust_cudagraph_sizes_for_spec_decode(5, 4)
    assert compilation.cudagraph_capture_sizes == expected


@pytest.mark.parametrize(("method", "width"), [("none", None), ("mtp", 4)])
def test_flash_next_auto_full_graphs_respect_one_request(
    tmp_path, monkeypatch, method, width
):
    set_platform(monkeypatch)
    envs.disable_envs_cache()
    case = ("Qwen4ExpForCausalLM", "awq", method, width, "gpu", "auto", "nvlink", True)
    stages, config = evaluate(
        tmp_path,
        monkeypatch,
        case,
        env={"VLLM_SM70_MTP_SPLIT_DRAFT_CUDAGRAPHS": "0"},
        max_num_seqs=32,
        kernel_config={"sm70_graph_sizes": {"max_requests": 1}},
    )
    query_len = 1 if width is None else width + 1
    mode = config.compilation_config.cudagraph_mode
    assert mode == CUDAGraphMode.FULL_AND_PIECEWISE
    sizes = config.compilation_config.cudagraph_capture_sizes
    if width is None:
        assert sizes == [1]
        assert "VLLM_SM70_QWEN38_DUAL_COMPILE" not in stages["resolved"]["environment"]
    else:
        assert sizes == [1, 2, 4, 5, 8, 9, 18]
    from vllm.v1.worker.gpu import cudagraph_utils as cg

    monkeypatch.setattr(cg.current_platform, "get_global_graph_pool", lambda: None)
    monkeypatch.setattr(
        cg,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    manager = cg.CudaGraphManager(config, torch.device("cpu"), mode, query_len)
    full_graphs = manager._capture_descs[CUDAGraphMode.FULL]
    assert all(desc.num_reqs == 1 for desc in full_graphs)
    assert any(desc.num_tokens == query_len for desc in full_graphs)
    if width is not None:
        # The auxiliary buckets still contribute to PIECEWISE after alignment.
        piecewise_graphs = manager._capture_descs[CUDAGraphMode.PIECEWISE]
        assert [desc.num_tokens for desc in piecewise_graphs] == [10, 5]


@pytest.mark.skip_global_cleanup
def test_baseline_snapshot(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.ERROR, logger="vllm")
    expected = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    rows = {
        f"{architecture}/{case}": row
        for architecture, group in expected["cases"].items()
        for case, row in group.items()
    }
    sections = {
        name: unpack_section(section) for name, section in expected["sections"].items()
    }
    cases, skipped = evaluate_matrix(tmp_path, monkeypatch)
    assert skipped == expected["skipped"]
    assert cases.keys() == rows.keys()
    columns = [tuple(column) for column in expected["columns"]]
    for case, stages in cases.items():
        assert (
            sorted(
                (stage, name) for stage, configs in stages.items() for name in configs
            )
            == columns
        )
        for (stage, name), index in zip(columns, rows[case], strict=True):
            actual = json.dumps(stages[stage][name], sort_keys=True)
            baseline = json.dumps(sections[name][index], sort_keys=True)
            assert actual == baseline, (case, stage, name)


def snapshot_text(snapshot):
    # Keep a case on one line and group rows by architecture.
    groups = []
    for architecture, group in snapshot["cases"].items():
        rows = ",\n".join(
            f"      {json.dumps(case)}: {json.dumps(row, separators=(',', ':'))}"
            for case, row in group.items()
        )
        groups.append(f"    {json.dumps(architecture)}: {{\n{rows}\n    }}")
    cases = ",\n".join(groups)
    sections = ",\n".join(
        f"    {json.dumps(name)}: "
        f"{json.dumps(section, sort_keys=True, separators=(',', ':'))}"
        for name, section in sorted(snapshot["sections"].items())
    )
    return (
        "{\n"
        f'  "cases": {{\n{cases}\n  }},\n'
        f'  "columns": {json.dumps(snapshot["columns"])},\n'
        f'  "sections": {{\n{sections}\n  }},\n'
        f'  "skipped": {json.dumps(snapshot["skipped"], sort_keys=True)}\n'
        "}\n"
    )


if __name__ == "__main__":
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        cases, skipped = evaluate_matrix(Path(directory), patch)
    SNAPSHOT.write_text(snapshot_text(pack(cases, skipped)), encoding="utf-8")
