# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests of SM70 policy defaults, before generic config validation.

Run without the model-loading parent fixtures or an installed vLLM build:
pytest --confcutdir=tests/config tests/config/test_sm70_compilation_policy.py
"""

import ast
import enum
import importlib.util
import os
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
COMPILE_POLICY = "VLLM_SM70_FLASH_V100_0DOT3_COMPILE_GRAPH"
DECODE_POLICY = "VLLM_SM70_FLASH_V100_DECODE_GRAPH_NO_COMPILE"


@pytest.fixture(scope="module")
def policy_module():
    env_spec = importlib.util.spec_from_file_location(
        "_sm70_test_envs", ROOT / "vllm/envs.py"
    )
    assert env_spec is not None and env_spec.loader is not None
    envs = importlib.util.module_from_spec(env_spec)
    env_spec.loader.exec_module(envs)

    compilation_tree = ast.parse((ROOT / "vllm/config/compilation.py").read_text())
    enums = [
        node
        for node in compilation_tree.body
        if isinstance(node, ast.ClassDef)
        and node.name in ("CompilationMode", "CUDAGraphMode")
    ]
    compilation = next(
        node
        for node in compilation_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "CompilationConfig"
    )
    for field in ("mode", "cudagraph_mode"):
        default = next(
            node.value
            for node in compilation.body
            if isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == field
        )
        assert isinstance(default, ast.Constant) and default.value is None

    path = ROOT / "vllm/config/vllm.py"
    tree = ast.parse(path.read_text())
    config = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "VllmConfig"
    )
    post_init = next(
        node
        for node in config.body
        if isinstance(node, ast.FunctionDef) and node.name == "__post_init__"
    )
    starts = [
        i
        for i, node in enumerate(post_init.body)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name)
            and target.id == "sm70_compile_disabled_by_user"
            for target in node.targets
        )
    ]
    ends = [
        i
        for i, node in enumerate(post_init.body)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "sm70_flash_no_compile_graph"
    ]
    assert len(starts) == len(ends) == 1 and starts[0] < ends[0]
    policy = ast.parse("def apply_policy(self):\n    pass\n").body[0]
    assert isinstance(policy, ast.FunctionDef)
    # Execute the entire real baseline and both policy branches, not copied
    # assignments. Leave model loading and later compatibility checks outside.
    policy.body = post_init.body[starts[0] : ends[0] + 1]
    helper_names = {
        "_is_sm70_dflash2_verifier_contract",
        "_is_sm70_qwen38_decode_compile_contract",
        "_apply_sm70_qwen38_decode_defaults",
        "_apply_sm70_qwen38_hybrid_ple_defaults",
        "_sm70_nomtp_cudagraph_capture_sizes",
        "_sm70_max_cudagraph_capture_size",
        "_configure_sm70_dflash2_graph_cache",
        "_should_disable_legacy_sm70_graph_profiler",
        "_sm70_tight_vram",
    }
    qsa = ast.parse((ROOT / "vllm/revolta_profiles/qwen_qsa.py").read_text())
    helpers = [
        node
        for node in (*tree.body, *qsa.body)
        if (isinstance(node, ast.FunctionDef) and node.name in helper_names)
        or (
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name)
                and target.id
                in (
                    "_SM70_NOMTP_CUDAGRAPH_CAPTURE_SIZES",
                    "SM70_TIGHT_VRAM_BUDGET_BYTES",
                )
                for target in node.targets
            )
        )
    ]
    module = ModuleType("_sm70_test_policy")
    module.__dict__.update(
        enum=enum,
        os=os,
        envs=envs,
        logger=Mock(),
        torch=torch,
        sm70_glm5_dflash_tp8_pp1_verifier=False,
    )
    future = ast.parse("from __future__ import annotations").body
    exec(
        compile(
            ast.fix_missing_locations(
                ast.Module(body=[*future, *enums, *helpers, policy], type_ignores=[])
            ),
            str(path),
            "exec",
        ),
        module.__dict__,
    )
    return module


@pytest.fixture
def policy(policy_module, monkeypatch):
    monkeypatch.setattr(os, "environ", {})
    platform = SimpleNamespace(
        is_cuda=lambda: True,
        is_device_capability=lambda capability, device_id=0: capability == (7, 0),
        get_device_total_memory=lambda device_id=0: 32 << 30,
    )
    monkeypatch.setattr(policy_module, "current_platform", platform, raising=False)
    monkeypatch.setattr(
        policy_module,
        "_any_participating_device_is_capability",
        lambda cfg, capability: platform.is_device_capability(capability),
        raising=False,
    )
    monkeypatch.setattr(
        policy_module,
        "_any_participating_device_is_pre_ampere",
        lambda cfg: True,
        raising=False,
    )
    monkeypatch.setattr(
        policy_module, "_participating_cuda_device_ids", lambda cfg: (0,), raising=False
    )
    policy_module.logger.reset_mock()
    return policy_module


def _config(**overrides: object) -> SimpleNamespace:
    compilation: dict[str, object] = dict(
        mode=None,
        cudagraph_mode=None,
        cudagraph_capture_sizes=None,
        max_cudagraph_capture_size=None,
        use_inductor_graph_partition=None,
        pass_config=SimpleNamespace(eliminate_noops=False),
        inductor_compile_config={},
        inductor_compile_config_defaults=set(),
    )
    compilation.update(overrides)
    return SimpleNamespace(
        model_config=None,
        speculative_config=None,
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        cache_config=SimpleNamespace(cache_dtype="auto", gpu_memory_utilization=0.9),
        attention_config=SimpleNamespace(backend=None),
        scheduler_config=SimpleNamespace(max_num_seqs=10, max_num_batched_tokens=2048),
        kernel_config=SimpleNamespace(
            ir_op_priority=SimpleNamespace(),
            sm70_graph_sizes=SimpleNamespace(decode_request_sizes=(1, 2, 4, 8, 16, 32)),
        ),
        compilation_config=SimpleNamespace(**compilation),
        use_v2_model_runner=False,
        is_speculative_draft=False,
    )


@pytest.mark.parametrize("policy_name", [COMPILE_POLICY, DECODE_POLICY])
@pytest.mark.parametrize(
    "mode", [None, "NONE", "STOCK_TORCH_COMPILE", "DYNAMO_TRACE_ONCE", "VLLM_COMPILE"]
)
@pytest.mark.parametrize(
    "graph_mode",
    [None, "NONE", "PIECEWISE", "FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"],
)
def test_explicit_fields_survive_policy(
    policy, monkeypatch, policy_name, mode, graph_mode
):
    monkeypatch.setenv(policy_name, "1")
    compile_mode = getattr(policy.CompilationMode, mode) if mode is not None else None
    cudagraph_mode = (
        getattr(policy.CUDAGraphMode, graph_mode) if graph_mode is not None else None
    )
    config = _config(mode=compile_mode, cudagraph_mode=cudagraph_mode)
    policy.apply_policy(config)

    default_mode, default_graph = (
        ("VLLM_COMPILE", "FULL_AND_PIECEWISE")
        if policy_name == COMPILE_POLICY
        else ("NONE", "FULL_DECODE_ONLY")
    )
    assert config.compilation_config.mode == getattr(
        policy.CompilationMode, default_mode if mode is None else mode
    )
    assert config.compilation_config.cudagraph_mode == getattr(
        policy.CUDAGraphMode, default_graph if graph_mode is None else graph_mode
    )


def test_baseline_still_auto_enables_unset_fields(policy):
    assert COMPILE_POLICY not in os.environ
    config = _config()
    policy.apply_policy(config)
    assert os.environ[COMPILE_POLICY] == "1"
    assert config.compilation_config.mode == policy.CompilationMode.VLLM_COMPILE
    assert (
        config.compilation_config.cudagraph_mode
        == policy.CUDAGraphMode.FULL_AND_PIECEWISE
    )
    assert config.compilation_config.cudagraph_capture_sizes == [1, 2, 4, 8, 10]
    assert config.compilation_config.max_cudagraph_capture_size == 10


@pytest.mark.parametrize(
    "field,value",
    [
        ("mode", "NONE"),
        ("mode", "STOCK_TORCH_COMPILE"),
        ("cudagraph_mode", "NONE"),
        ("cudagraph_mode", "PIECEWISE"),
        ("cudagraph_mode", "FULL_AND_PIECEWISE"),
    ],
)
def test_automatic_baseline_preserves_explicit_fields(policy, field, value):
    assert COMPILE_POLICY not in os.environ
    modes = policy.CompilationMode if field == "mode" else policy.CUDAGraphMode
    explicit = getattr(modes, value)
    config = _config(**{field: explicit})
    policy.apply_policy(config)
    assert os.environ[COMPILE_POLICY] == "1"
    assert getattr(config.compilation_config, field) == explicit


@pytest.mark.parametrize("policy_name", [COMPILE_POLICY, DECODE_POLICY])
def test_explicit_capture_settings_survive_policy(policy, monkeypatch, policy_name):
    monkeypatch.setenv(policy_name, "1")
    config = _config(
        cudagraph_capture_sizes=[7],
        max_cudagraph_capture_size=7,
        use_inductor_graph_partition=True,
    )
    policy.apply_policy(config)
    assert config.compilation_config.cudagraph_capture_sizes == [7]
    assert config.compilation_config.max_cudagraph_capture_size == 7
    assert config.compilation_config.use_inductor_graph_partition is True


@pytest.mark.parametrize("policy_name", [COMPILE_POLICY, DECODE_POLICY])
def test_policy_log_reports_preserved_modes(policy, monkeypatch, policy_name):
    monkeypatch.setenv(policy_name, "1")
    config = _config(
        mode=policy.CompilationMode.STOCK_TORCH_COMPILE,
        cudagraph_mode=policy.CUDAGraphMode.NONE,
    )
    policy.apply_policy(config)
    messages = [
        call.args[0] % call.args[1:] for call in policy.logger.info_once.call_args_list
    ]
    assert any(
        "policy:" in message
        and "mode=STOCK_TORCH_COMPILE, cudagraph_mode=NONE" in message
        for message in messages
    )


@pytest.mark.parametrize("policy_name", [COMPILE_POLICY, DECODE_POLICY])
def test_policy_requires_cuda(policy, monkeypatch, policy_name):
    monkeypatch.setenv(policy_name, "1")
    monkeypatch.setattr(policy.current_platform, "is_cuda", lambda: False)
    config = _config()
    policy.apply_policy(config)
    assert config.compilation_config.mode is None
    assert config.compilation_config.cudagraph_mode is None


@pytest.mark.parametrize("policy_name", [COMPILE_POLICY, DECODE_POLICY])
def test_policy_requires_sm70(policy, monkeypatch, policy_name):
    monkeypatch.setenv(policy_name, "1")
    monkeypatch.setattr(
        policy.current_platform,
        "is_device_capability",
        lambda capability, device_id=0: capability == (8, 0),
    )
    monkeypatch.setattr(
        policy, "_any_participating_device_is_pre_ampere", lambda cfg: False
    )
    config = _config()
    policy.apply_policy(config)
    assert config.compilation_config.mode is None
    assert config.compilation_config.cudagraph_mode is None


def test_explicit_baseline_opt_out_remains_effective(policy, monkeypatch):
    monkeypatch.setenv(COMPILE_POLICY, "0")
    config = _config()
    policy.apply_policy(config)
    assert os.environ[COMPILE_POLICY] == "0"
    assert config.compilation_config.mode is None
    assert config.compilation_config.cudagraph_mode is None


@pytest.mark.parametrize("policy_name", [COMPILE_POLICY, DECODE_POLICY])
@pytest.mark.parametrize("budget", [1, 2, 8, 50, 2048])
def test_policy_capture_cap_respects_token_budget(
    policy, monkeypatch, policy_name, budget
):
    monkeypatch.setenv(policy_name, "1")
    config = _config()
    config.scheduler_config.max_num_batched_tokens = budget
    policy.apply_policy(config)
    sizes = config.compilation_config.cudagraph_capture_sizes
    eligible = [size for size in sizes if size <= budget]
    assert config.compilation_config.max_cudagraph_capture_size == max(eligible)


@pytest.mark.parametrize("policy_name", [COMPILE_POLICY, DECODE_POLICY])
@pytest.mark.parametrize("budget,expected", [(3, 2), (7, 4), (50, 8)])
def test_policy_infers_cap_from_explicit_capture_sizes(
    policy, monkeypatch, policy_name, budget, expected
):
    monkeypatch.setenv(policy_name, "1")
    config = _config(cudagraph_capture_sizes=[2, 4, 8])
    config.scheduler_config.max_num_batched_tokens = budget
    policy.apply_policy(config)
    assert config.compilation_config.cudagraph_capture_sizes == [2, 4, 8]
    assert config.compilation_config.max_cudagraph_capture_size == expected


DUAL_COMPILE = "VLLM_SM70_QWEN38_DUAL_COMPILE"


def _qwen38_fp16_config(max_num_seqs: int) -> SimpleNamespace:
    config = _config()
    config.model_config = SimpleNamespace(
        architectures=("Qwen4ExpForCausalLM",),
        dtype=torch.float16,
        enforce_eager=False,
        hf_text_config=SimpleNamespace(),
        multimodal_config=None,
        quantization=None,
    )
    config.parallel_config = SimpleNamespace(
        tensor_parallel_size=1,
        enable_expert_parallel=False,
        enable_dbo=False,
        pipeline_parallel_size=1,
        data_parallel_backend="mp",
        data_parallel_size=1,
        data_parallel_size_local=1,
        ensure_ple_offload_ipc_path=lambda: None,
    )
    config.scheduler_config.max_num_seqs = max_num_seqs
    return config


def test_dual_compile_skipped_for_single_token_full_capture(policy):
    config = _qwen38_fp16_config(1)
    policy.apply_policy(config)

    assert DUAL_COMPILE not in os.environ


def test_dual_compile_skipped_for_capped_single_token_full_capture(policy):
    config = _qwen38_fp16_config(2)
    config.compilation_config.max_cudagraph_capture_size = 1
    policy.apply_policy(config)

    assert DUAL_COMPILE not in os.environ


def test_dual_compile_auto_enabled_for_multi_token_full_capture(policy):
    config = _qwen38_fp16_config(2)
    policy.apply_policy(config)

    assert os.environ[DUAL_COMPILE] == "1"


def test_dual_compile_auto_enabled_for_single_seq_explicit_capture_sizes(policy):
    config = _qwen38_fp16_config(1)
    config.compilation_config.cudagraph_capture_sizes = [2]
    policy.apply_policy(config)

    assert os.environ[DUAL_COMPILE] == "1"


def test_dual_compile_auto_enabled_for_single_seq_without_full_graphs(policy):
    config = _qwen38_fp16_config(1)
    config.compilation_config.cudagraph_mode = policy.CUDAGraphMode.PIECEWISE
    policy.apply_policy(config)

    assert os.environ[DUAL_COMPILE] == "1"


@pytest.mark.parametrize(
    ("card_gib", "utilization", "benchmark"),
    [
        # A 16 GB V100 at 0.95, and a 32 GB card limited to the same budget.
        (16, 0.95, False),
        (32, 0.473, False),
        (32, 0.9, True),
    ],
)
def test_combo_benchmark_default_follows_the_device_budget(
    policy, card_gib, utilization, benchmark
):
    # The trial inputs of combo-kernel benchmarking need memory the compile
    # after the KV cache allocation may not have on 16 GB cards.
    policy.current_platform.get_device_total_memory = lambda device_id=0: (
        card_gib << 30
    )
    config = _config()
    config.cache_config.gpu_memory_utilization = utilization
    policy.apply_policy(config)
    inductor = config.compilation_config.inductor_compile_config
    assert inductor["combo_kernels"] is True
    assert inductor["benchmark_combo_kernel"] is benchmark
    # Compile-time Triton autotuning: off on a tight budget, else left to
    # torch (standalone_compile turns it on).
    if benchmark:
        assert "triton.autotune_at_compile_time" not in inductor
    else:
        assert inductor["triton.autotune_at_compile_time"] is False


def test_combo_benchmark_replaces_the_compilation_default(policy):
    # CompilationConfig fills in benchmark_combo_kernel=True when the user set
    # neither key; that default still follows the device budget.
    policy.current_platform.get_device_total_memory = lambda device_id=0: 16 << 30
    config = _config(
        inductor_compile_config={"combo_kernels": True, "benchmark_combo_kernel": True},
        inductor_compile_config_defaults={"benchmark_combo_kernel"},
    )
    config.cache_config.gpu_memory_utilization = 0.95
    policy.apply_policy(config)
    assert (
        config.compilation_config.inductor_compile_config["benchmark_combo_kernel"]
        is False
    )


@pytest.mark.parametrize(("card_gib", "explicit"), [(16, True), (32, False)])
def test_explicit_combo_benchmark_is_kept(policy, card_gib, explicit):
    policy.current_platform.get_device_total_memory = lambda device_id=0: (
        card_gib << 30
    )
    config = _config(inductor_compile_config={"benchmark_combo_kernel": explicit})
    config.cache_config.gpu_memory_utilization = 0.95
    policy.apply_policy(config)
    assert (
        config.compilation_config.inductor_compile_config["benchmark_combo_kernel"]
        is explicit
    )


def test_explicit_compile_time_autotune_is_kept(policy):
    policy.current_platform.get_device_total_memory = lambda device_id=0: 16 << 30
    config = _config(inductor_compile_config={"triton.autotune_at_compile_time": True})
    config.cache_config.gpu_memory_utilization = 0.95
    policy.apply_policy(config)
    inductor = config.compilation_config.inductor_compile_config
    assert inductor["triton.autotune_at_compile_time"] is True
    assert inductor["benchmark_combo_kernel"] is False
