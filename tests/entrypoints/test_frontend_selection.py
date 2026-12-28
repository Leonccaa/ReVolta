# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only startup selection, including propagation to EngineCore."""

import json
import os
import subprocess
from types import SimpleNamespace

import pytest

from vllm import envs
from vllm.entrypoints.cli import frontend_selection as selection
from vllm.entrypoints.openai.cli_args import make_arg_parser
from vllm.utils.argparse_utils import FlexibleArgumentParser


@pytest.fixture
def serve(monkeypatch):
    args = make_arg_parser(FlexibleArgumentParser()).parse_args(
        [
            "local-model",
            "--language-model-only",
            "-tp",
            "4",
            "-dcp",
            "2",
            "--reasoning-parser",
            "qwen3",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "qwen3_coder",
        ]
    )
    args.model = args.model_tag
    model = SimpleNamespace(
        runner_type="generate",
        hf_config=SimpleNamespace(
            model_type="qwen4_exp", quantization_config={"quant_algo": "NVFP4"}
        ),
        hf_text_config=SimpleNamespace(num_experts=512),
    )
    monkeypatch.setattr(
        selection.AsyncEngineArgs,
        "from_cli_args",
        lambda _: SimpleNamespace(create_model_config=lambda: model),
    )
    monkeypatch.setattr(selection, "entry_points", lambda **kwargs: [])
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "auto")
    monkeypatch.setenv("VLLM_RUST_FRONTEND_PATH", "/test/vllm-rs")
    return args, model


def test_spec_aliases_survive_frontend_probe(tmp_path):
    args = make_arg_parser(FlexibleArgumentParser()).parse_args(
        ["model", "--speculative-config", '{"method":"mtp"}', "--spec-tokens", "5"]
    )
    args.model = str(tmp_path)
    for _ in range(2):
        engine = selection.AsyncEngineArgs.from_cli_args(args)
        assert engine.speculative_config == {
            "method": "mtp",
            "num_speculative_tokens": 5,
        }
        assert args.speculative_config == {"method": "mtp"}


def test_default_and_forced_python_skip_probe(serve, monkeypatch):
    args, _ = serve
    monkeypatch.setattr(selection, "check_rust_frontend", lambda *_: pytest.fail())
    monkeypatch.delenv("VLLM_USE_RUST_FRONTEND")
    assert selection.select_frontend(args) is None
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "0")
    assert selection.select_frontend(args) is None
    assert envs.VLLM_RUST_FRONTEND_PATH is None


@pytest.mark.parametrize("mode", ["1", "auto"])
def test_serve_reuses_checked_args(serve, monkeypatch, mode):
    args, _ = serve
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", mode)
    calls = []
    monkeypatch.setattr(selection, "check_rust_frontend", lambda *a: calls.append(a))
    result = selection.select_frontend(args)
    assert result is not None
    assert calls == [("/test/vllm-rs", result.args_json)]
    assert json.loads(result.args_json)["model_tag"] == args.model
    assert os.environ["VLLM_USE_RUST_FRONTEND"] == "1"
    assert envs.VLLM_USE_RUST_FRONTEND is True


@pytest.mark.parametrize(
    "attr,value",
    [
        ("api_server_count", 2),
        ("data_parallel_size", 2),
        ("language_model_only", False),
        ("tensor_parallel_size", 1),
        ("decode_context_parallel_size", 1),
        ("enable_lora", True),
        ("sanitize_control_tokens", True),
        ("reasoning_parser", None),
        ("tool_call_parser", None),
        ("enable_auto_tool_choice", False),
        ("enable_dashboard", True),
        ("grpc", True),
    ],
)
def test_auto_scope(serve, monkeypatch, attr, value):
    args, _ = serve
    setattr(args, attr, value)
    monkeypatch.setattr(selection, "check_rust_frontend", lambda *_: pytest.fail())
    assert selection.select_frontend(args) is None
    assert os.environ["VLLM_USE_RUST_FRONTEND"] == "0"


@pytest.mark.parametrize("case", ["model", "runner", "plugin", "quantization"])
def test_auto_model_and_plugins(serve, monkeypatch, case):
    args, model = serve
    if case == "runner":
        model.runner_type = "pooling"
    elif case == "model":
        model.hf_text_config.num_experts = 128
    elif case == "quantization":
        model.hf_config.quantization_config = None
    else:
        monkeypatch.setattr(selection, "_has_plugin", lambda _: True)
    monkeypatch.setattr(selection, "check_rust_frontend", lambda *_: pytest.fail())
    assert selection.select_frontend(args) is None
    assert envs.VLLM_USE_RUST_FRONTEND is False


@pytest.mark.parametrize(
    "result", [None, "{}", "not JSON", '{"supported":false,"reason":"ignored flag"}']
)
def test_auto_falls_back_but_forced_fails(serve, monkeypatch, result):
    args, _ = serve

    def run(*a, **kw):
        if result is None:
            raise FileNotFoundError("missing binary")
        return subprocess.CompletedProcess([], 0, result, "")

    monkeypatch.setattr(subprocess, "run", run)
    assert selection.select_frontend(args) is None
    assert envs.VLLM_USE_RUST_FRONTEND is False
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "1")
    with pytest.raises((ValueError, RuntimeError, FileNotFoundError)):
        selection.select_frontend(args)


def test_dp_from_environment(serve, monkeypatch):
    args, _ = serve
    monkeypatch.setenv("VLLM_DP_SIZE", "2")
    monkeypatch.setattr(selection, "check_rust_frontend", lambda *_: pytest.fail())
    assert selection.select_frontend(args) is None
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "1")
    with pytest.raises(ValueError, match="DP1"):
        selection.select_frontend(args)


def test_headless_standalone_rust(serve, monkeypatch):
    args, _ = serve
    args.headless = True
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "1")
    assert selection.select_frontend(args) is None
    assert envs.VLLM_USE_RUST_FRONTEND is True


def test_missing_packaged_binary(serve, monkeypatch, tmp_path):
    args, _ = serve
    monkeypatch.setattr(envs, "__file__", str(tmp_path / "envs.py"))
    monkeypatch.delenv("VLLM_RUST_FRONTEND_PATH")
    assert selection.select_frontend(args) is None
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "1")
    with pytest.raises(FileNotFoundError, match="vllm-rs"):
        selection.select_frontend(args)
