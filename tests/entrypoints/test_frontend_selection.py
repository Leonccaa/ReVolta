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
        quantization="modelopt_fp4",
        architectures=["Qwen4ExpForConditionalGeneration"],
        hf_config=SimpleNamespace(
            model_type="qwen4_exp", quantization_config={"quant_algo": "NVFP4"}
        ),
        hf_text_config=SimpleNamespace(num_experts=512),
    )

    def create_model_config():
        from vllm.transformers_utils.model_arch_config_convertor import (
            ModelArchConfigConvertorBase,
        )

        converter = ModelArchConfigConvertorBase(model.hf_config, model.hf_text_config)
        model.model_arch_config = SimpleNamespace(
            quantization_config=converter.get_quantization_config()
        )
        return model

    monkeypatch.setattr(
        selection.AsyncEngineArgs,
        "from_cli_args",
        lambda _: SimpleNamespace(create_model_config=create_model_config),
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


@pytest.mark.parametrize("mode", ["auto", "hf"])
def test_sanitize_hf_requires_support_at_startup(serve, monkeypatch, mode):
    args, _ = serve
    args.tokenizer_mode = mode
    args.sanitize_control_tokens = True
    checked = []
    monkeypatch.setattr(
        selection, "check_rust_frontend", lambda _, s: checked.append(s)
    )
    result = selection.select_frontend(args)
    assert result is not None and checked == [result.args_json]
    assert json.loads(result.args_json)["tokenizer_mode"] == "hf_sanitized"
    assert args.tokenizer_mode == mode


@pytest.mark.parametrize(
    "attr,value",
    [
        ("api_server_count", 2),
        ("data_parallel_size", 2),
        ("tensor_parallel_size", 1),
        ("decode_context_parallel_size", 1),
        ("enable_lora", True),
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


@pytest.fixture
def image_service(serve, monkeypatch):
    from vllm.config.multimodal import MultiModalConfig

    args, model = serve
    args.language_model_only = False
    args.limit_mm_per_prompt = {"image": 16, "video": 0}
    model.is_multimodal_model = True
    model.multimodal_config = MultiModalConfig(
        limit_per_prompt=args.limit_mm_per_prompt
    )
    model.get_multimodal_config = lambda: model.multimodal_config
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "1")
    monkeypatch.setattr(selection, "check_rust_frontend", lambda *_: None)
    return args, model


@pytest.mark.parametrize(
    ("loader", "fields", "accepted"),
    [
        ("awq", {"bits": 4, "group_size": 32}, True),
        ("awq", {"w_bit": 4, "q_group_size": 32}, True),
        ("awq", {"bits": 4, "group_size": 32, "q_group_size": 128}, False),
        ("awq", {"bits": 4, "group_size": 128, "q_group_size": 32}, True),
        ("awq_marlin", {"bits": 4, "group_size": 32, "q_group_size": 128}, True),
        ("awq", {"bits": 8, "group_size": 32}, False),
        ("gptq", {"bits": 4, "group_size": 32}, False),
    ],
)
@pytest.mark.parametrize("hy4", [False, True])
def test_auto_awq(image_service, monkeypatch, loader, fields, accepted, hy4):
    args, model = image_service
    if hy4:
        model.architectures = ["HYV4FlashVLForConditionalGeneration"]
        args.decode_context_parallel_size = 4
        args.reasoning_parser = args.tool_call_parser = "hy_v4"
        args.chat_template_content_format = "openai"
    args.mm_processor_cache_gb = 0
    model.quantization = loader
    model.hf_config.quantization_config = {
        "quant_method": "awq" if loader == "awq_marlin" else loader,
        **fields,
    }
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "auto")
    assert (selection.select_frontend(args) is not None) is accepted


@pytest.mark.parametrize("top_group", [None, 128])
def test_auto_text_quantization(image_service, monkeypatch, top_group):
    args, model = image_service
    args.mm_processor_cache_gb = 0
    model.quantization = "awq"
    quant = {"quant_method": "awq", "bits": 4, "group_size": 32}
    model.hf_text_config.quantization_config = quant
    model.hf_config.text_config = model.hf_text_config
    model.hf_config.quantization_config = (
        None if top_group is None else dict(quant, group_size=top_group)
    )
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "auto")
    assert (selection.select_frontend(args) is not None) == (top_group is None)


@pytest.mark.parametrize(("cache", "size"), [("shm", 1), ("lru", 0), ("lru", 1)])
def test_auto_local_media_uses_forced_payload(image_service, monkeypatch, cache, size):
    from vllm.config.multimodal import MultiModalConfig

    args, model = image_service
    args.mm_processor_cache_type = cache
    args.mm_processor_cache_gb = size
    args.limit_mm_per_prompt = {"image": 16, "video": 2}
    model.multimodal_config = MultiModalConfig(
        limit_per_prompt=args.limit_mm_per_prompt,
        mm_processor_cache_type=cache,
        mm_processor_cache_gb=size,
    )
    monkeypatch.setattr("shutil.which", lambda name: name)
    forced = selection.select_frontend(args)
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "auto")
    auto = selection.select_frontend(args)
    assert auto is not None and auto == forced
    assert envs.VLLM_USE_RUST_FRONTEND is True


@pytest.mark.parametrize("native", [True, False], ids=["qwen4", "hy4"])
@pytest.mark.parametrize("text_only", [False, True])
def test_auto_model_profiles(image_service, monkeypatch, native, text_only):
    from vllm.revolta_profiles import Qwen4_35BA3BProfile

    args, model = image_service
    args.mm_processor_cache_gb = 0
    args.language_model_only = text_only
    args.reasoning_parser = args.tool_call_parser = "qwen4" if native else "hy_v4"
    if native:
        args.decode_context_parallel_size = 1
        args.tokenizer_mode = "qwen4"
        args.sanitize_control_tokens = True
        model.architectures = ["Qwen4MoeForConditionalGeneration"]
        model.hf_text_config = SimpleNamespace(**dict(Qwen4_35BA3BProfile.GDN_SHAPE))
        model.quantization = "fp8"
        model.hf_config.quantization_config = {"quant_method": "fp8"}
    else:
        args.decode_context_parallel_size = 4
        args.chat_template_content_format = "openai"
        model.architectures = ["HYV4FlashVLForConditionalGeneration"]
        model.hf_config.quantization_config = {
            "quant_method": "awq",
            "bits": 4,
            "group_size": 32,
        }

    forced = selection.select_frontend(args)
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "auto")
    assert forced is not None and selection.select_frontend(args) == forced
    if not text_only:
        assert selection.probe_rust_frontend(args, automatic=True, epd=True) == forced
        encoder = make_arg_parser(FlexibleArgumentParser()).parse_args(
            [
                args.model,
                "--mm-encoder-only",
                "--mm-processor-cache-gb=0",
                "--tokenizer-mode",
                args.tokenizer_mode,
            ]
        )
        encoder.model = encoder.model_tag
        selection.probe_rust_frontend(encoder, automatic=True, epd=True)

    if not native:
        args.chat_template_content_format = "auto"
        auto = selection.probe_rust_frontend(args, automatic=True)
        assert selection.probe_rust_frontend(args, automatic=False) == auto
        assert json.loads(auto.args_json)["chat_template_content_format"] == (
            "string" if text_only else "string_with_media_prefix"
        )
        assert args.chat_template_content_format == "auto"
        with monkeypatch.context() as patch:
            patch.setattr(args, "trust_request_chat_template", True)
            custom = selection.probe_rust_frontend(args, automatic=False)
            assert "chat_template_content_format" not in json.loads(custom.args_json)
        args.interleave_mm_strings = True
        interleaved = selection.probe_rust_frontend(args, automatic=True)
        assert (
            json.loads(interleaved.args_json)["chat_template_content_format"]
            == "string"
        )

    args.sanitize_control_tokens = False
    for obj, field, unsupported in [
        (model.hf_config, "quantization_config", None),
        (args, "decode_context_parallel_size", 2),
        (args, "tool_call_parser", "qwen3_coder"),
        (args, "tokenizer_mode", "hf")
        if native
        else (args, "chat_template", "custom template"),
    ]:
        with monkeypatch.context() as patch:
            patch.setattr(obj, field, unsupported)
            patch.setenv("VLLM_USE_RUST_FRONTEND", "auto")
            assert selection.select_frontend(args) is None
            assert envs.VLLM_USE_RUST_FRONTEND is False


@pytest.mark.parametrize(
    "method,allowed",
    [("fp8", (2, 4)), ("modelopt_mixed", (1, 2, 4))],
)
def test_qwen4_auto_parallel_sizes(image_service, monkeypatch, method, allowed):
    from vllm.revolta_profiles import Qwen4_35BA3BProfile

    args, model = image_service
    args.mm_processor_cache_type = "shm"
    model.multimodal_config.mm_processor_cache_type = "shm"
    args.decode_context_parallel_size = 1
    args.tokenizer_mode = args.reasoning_parser = args.tool_call_parser = "qwen4"
    model.architectures = ["Qwen4MoeForConditionalGeneration"]
    model.hf_text_config = SimpleNamespace(**dict(Qwen4_35BA3BProfile.GDN_SHAPE))
    model.quantization = method
    model.hf_config.quantization_config = (
        {"quant_method": "fp8"}
        if method == "fp8"
        else {"quantized_layers": {"experts": {"quant_algo": "NVFP4"}}}
    )
    for tp in (1, 2, 4, 8):
        args.tensor_parallel_size = tp
        monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "auto")
        frontend = selection.select_frontend(args)
        assert (frontend is not None) == (tp in allowed)
        if frontend is not None:
            assert json.loads(frontend.args_json)["mm_shm_cache_buffer_name"]


def test_auto_epd_probes_both_roles(image_service, monkeypatch, tmp_path):
    from vllm.entrypoints.cli import serve_epd

    args = SimpleNamespace(
        host="localhost",
        port=8000,
        encoder_port=8001,
        engine_port=8002,
        router_metrics_port=29000,
        encoder_device="cpu",
    )
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "auto")
    monkeypatch.delenv("ENCODER_MAX_BATCH_SIZE", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    calls = []
    monkeypatch.setattr(selection, "check_rust_frontend", lambda *a: calls.append(a))

    def backend(role):
        config = {"ec_connector": "ECExampleConnector", "ec_role": role}
        return [
            "local-model",
            "--ec-transfer-config",
            json.dumps(config),
            "--mm-processor-cache-type",
            "shm",
        ]

    backends = {
        "encoder": [*backend("ec_producer"), "--mm-encoder-only"],
        "engine": [
            *backend("ec_consumer"),
            "-tp",
            "4",
            "-dcp",
            "2",
            "--reasoning-parser",
            "qwen3",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "qwen3_coder",
        ],
    }
    assert not serve_epd._use_rust(args, backends)
    assert not calls
    router = tmp_path / "vllm-router"
    router.write_text("#!/bin/sh\necho --epd-config\n")
    router.chmod(0o755)
    assert serve_epd._use_rust(args, backends)
    assert len(calls) == 2
    with monkeypatch.context() as patch:
        patch.setenv("ENCODER_MAX_BATCH_SIZE", "2")
        assert not serve_epd._use_rust(args, backends)
    for option in ("-tp", "-pp", "-pcp"):
        parallel = [*backends["encoder"], option, "2"]
        assert not serve_epd._use_rust(args, {**backends, "encoder": parallel})
    backends["engine"].append("--sanitize-control-tokens")
    assert serve_epd._use_rust(args, backends)
    assert len(calls) == 4
    assert json.loads(calls[-1][1])["tokenizer_mode"] == "hf_sanitized"
    backends["engine"].pop()
    for tokens in backends.values():
        tokens[tokens.index("shm")] = "lru"
    assert serve_epd._use_rust(args, backends)
    assert [json.loads(a[1])["mm_processor_cache_type"] for a in calls[4:]] == [
        "lru",
        "lru",
    ]

    def old_binary(_binary, payload):
        if not json.loads(payload).get("mm_encoder_only"):
            raise RuntimeError("unsupported LRU")

    monkeypatch.setattr(selection, "check_rust_frontend", old_binary)
    assert not serve_epd._use_rust(args, backends)
    assert envs.VLLM_USE_RUST_FRONTEND is None


@pytest.mark.parametrize("connector", ["ECCPUConnector", "ECExampleConnector"])
def test_image_service_accepts_external_consumer(image_service, connector, monkeypatch):
    from vllm.config.ec_transfer import ECTransferConfig

    args, _ = image_service
    args.ec_transfer_config = ECTransferConfig(
        ec_connector=connector, ec_role="ec_consumer"
    )
    args.mm_processor_cache_gb = 0
    assert selection.select_frontend(args) is not None
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "auto")
    assert selection.select_frontend(args) is None


def test_rust_encoder_uses_shared_storage_and_the_model_limits(
    image_service, monkeypatch
):
    from vllm.config.ec_transfer import ECTransferConfig
    from vllm.config.multimodal import MultiModalConfig

    args, model = image_service
    args.ec_transfer_config = ECTransferConfig(
        ec_connector="ECExampleConnector", ec_role="ec_producer"
    )
    with pytest.raises(ValueError, match="external encoder"):
        selection.select_frontend(args)
    args.mm_encoder_only = True
    args.limit_mm_per_prompt = {"video": 0}
    model.multimodal_config = MultiModalConfig(
        limit_per_prompt=args.limit_mm_per_prompt
    )
    monkeypatch.setenv("VLLM_MAX_MEDIA_REQUEST_ITEMS", "0")
    frontend = selection.select_frontend(args)
    assert frontend is not None
    assert json.loads(frontend.args_json)["limit_mm_per_prompt"] == {
        "image": 128,
        "video": 0,
    }
    args.ec_transfer_config.ec_connector = "ECCPUConnector"
    with pytest.raises(ValueError, match="external encoder"):
        selection.select_frontend(args)


def test_local_files_require_a_budget_aware_binary(
    image_service, monkeypatch, tmp_path
):
    from vllm.v1.utils import check_rust_frontend

    args, _ = image_service
    args.allowed_local_media_path = str(tmp_path)
    args.mm_processor_cache_gb = 0
    monkeypatch.setattr(selection, "check_rust_frontend", check_rust_frontend)
    verdict = {"supported": True}

    def probe(cmd, **kwargs):
        assert json.loads(cmd[-1])["allowed_local_media_path"] == str(tmp_path)
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(verdict))

    monkeypatch.setattr(subprocess, "run", probe)
    with pytest.raises(ValueError, match="local media budget"):
        selection.select_frontend(args)
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "auto")
    assert selection.select_frontend(args) is None
    verdict["local_media_budget"] = True
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "auto")
    assert selection.select_frontend(args) is not None


def test_image_service_passes_resolved_limits(image_service, monkeypatch):
    args, _ = image_service
    monkeypatch.setenv("VLLM_MEDIA_URL_ALLOW_REDIRECTS", "0")
    monkeypatch.setenv("VLLM_MEDIA_FETCH_MAX_RETRIES", "5")
    monkeypatch.setenv("VLLM_IMAGE_FETCH_TIMEOUT", "2")
    monkeypatch.setenv("VLLM_HTTP_MAX_REQUEST_BODY_SIZE", "167772160")
    monkeypatch.setenv("VLLM_MAX_MEDIA_REQUEST_ITEMS", "8")
    monkeypatch.setenv("VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", "4194304")
    frontend = selection.select_frontend(args)
    assert frontend is not None
    payload = json.loads(frontend.args_json)
    assert payload["limit_mm_per_prompt"] == {"image": 8, "video": 0}
    assert payload["mm_processor_kwargs"] == {"images_kwargs": {"max_pixels": 1048576}}
    assert payload["http_max_request_body_size"] == 167772160
    assert payload["media_url_allow_redirects"] is False
    assert payload["media_fetch_max_retries"] == 5
    assert payload["media_limits"]["fetch_timeout_secs"] == 2
    assert payload["media_limits"]["decoded_bytes"] == 4194304
    assert args.limit_mm_per_prompt == {"image": 16, "video": 0}
    assert not args.mm_processor_kwargs


@pytest.mark.parametrize("limit", [None, 0, 2])
def test_image_service_passes_new_image_limit(image_service, limit):
    args, _ = image_service
    args.mm_max_new_images = limit
    frontend = selection.select_frontend(args)
    assert frontend is not None
    assert json.loads(frontend.args_json)["media_limits"]["max_new_images"] == limit


@pytest.mark.parametrize("has_space", [False, True])
def test_default_lru_keeps_policy_with_or_without_shm(
    image_service, monkeypatch, has_space
):
    args, model = image_service
    size = model.multimodal_config.mm_processor_cache_gb
    monkeypatch.setattr(
        "shutil.disk_usage",
        lambda path: SimpleNamespace(free=(size + int(has_space)) * (1 << 30)),
    )
    monkeypatch.setenv("VLLM_OBJECT_STORAGE_SHM_BUFFER_NAME", "example_buffer")
    frontend = selection.select_frontend(args)
    assert frontend is not None
    payload = json.loads(frontend.args_json)
    assert payload["mm_processor_cache_type"] == "lru"
    assert payload.get("mm_shm_cache_buffer_name") == (
        "example_buffer" if has_space else None
    )
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "auto")
    assert selection.select_frontend(args) == frontend


def test_image_service_shares_processor_buffer_name(image_service, monkeypatch):
    args, model = image_service
    args.mm_processor_cache_type = "shm"
    model.multimodal_config.mm_processor_cache_type = "shm"
    monkeypatch.setenv("VLLM_OBJECT_STORAGE_SHM_BUFFER_NAME", "example_buffer")
    frontend = selection.select_frontend(args)
    assert frontend is not None
    payload = json.loads(frontend.args_json)
    assert payload["mm_processor_cache_type"] == "shm"
    assert payload["mm_shm_cache_buffer_name"] == "example_buffer"


def test_image_service_uses_model_count_and_operator_pixels(image_service, monkeypatch):
    from vllm.platforms import current_platform

    args, model = image_service
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    del model.multimodal_config.limit_per_prompt["image"]
    args.limit_mm_per_prompt = {"video": 0}
    args.mm_processor_kwargs = {
        "max_pixels": 123456,
        "images_kwargs": {"max_pixels": 524288},
    }
    frontend = selection.select_frontend(args)
    assert frontend is not None
    payload = json.loads(frontend.args_json)
    assert payload["limit_mm_per_prompt"] == {"image": 128, "video": 0}
    assert payload["mm_processor_kwargs"] == {"images_kwargs": {"max_pixels": 524288}}


@pytest.mark.parametrize("case", ["model", "epd", "embeds", "resize", "trusted"])
def test_image_service_keeps_unhandled_configurations_on_python(
    image_service, monkeypatch, case
):
    args, model = image_service
    args.mm_processor_cache_gb = 0
    if case == "model":
        model.architectures = ["MuseGlimmerForConditionalGeneration"]
    elif case == "epd":
        from vllm.config.ec_transfer import ECTransferConfig

        args.ec_transfer_config = ECTransferConfig(
            ec_connector="ECCPUConnector", ec_role="ec_producer"
        )
    elif case == "embeds":
        model.multimodal_config.enable_mm_embeds = True
    elif case == "resize":
        args.mm_processor_kwargs = {"do_resize": False}
    elif case == "trusted":
        args.trust_request_mm_kwargs = True
    with pytest.raises(ValueError):
        selection.select_frontend(args)
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "auto")
    assert selection.select_frontend(args) is None
    assert envs.VLLM_USE_RUST_FRONTEND is False


@pytest.mark.parametrize(
    "architecture",
    ["Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration"],
)
@pytest.mark.parametrize(("videos", "frames"), [(1, None), (2, 16)])
def test_video_service_resolves_media_options(
    image_service, monkeypatch, videos, frames, architecture
):
    args, model = image_service
    model.architectures = [architecture]
    monkeypatch.setattr("shutil.which", lambda name: name)
    monkeypatch.setenv("VLLM_VIDEO_FETCH_TIMEOUT", "17")
    monkeypatch.setenv("VLLM_VIDEO_LOADER_BACKEND", "opencv_dynamic")
    mm = model.multimodal_config
    mm.limit_per_prompt["video"].count = videos
    if frames:
        args.media_io_kwargs = {"video": {"num_frames": frames}}
        mm.media_io_kwargs = args.media_io_kwargs
    frontend = selection.select_frontend(args)
    assert frontend is not None
    payload = json.loads(frontend.args_json)
    assert "media_io_kwargs" not in payload
    assert payload["limit_mm_per_prompt"] == {"image": 16, "video": videos}
    assert payload["mm_processor_kwargs"]["videos_kwargs"] == {
        "max_pixels": 4194304,
        "num_frames": frames or 8,
    }
    assert payload["media_limits"]["video_fetch_timeout_secs"] == 17
    assert payload["video_loader_backend"] == "opencv_dynamic"


@pytest.mark.parametrize("case", ["decoder", "frames", "fps", "resize", "max_frames"])
def test_video_service_rejects_unsupported_settings(image_service, monkeypatch, case):
    args, model = image_service
    mm = model.multimodal_config
    mm.limit_per_prompt["video"].count = 1
    monkeypatch.setattr(
        "shutil.which", lambda name: None if case == "decoder" else name
    )
    if case == "frames":
        mm.media_io_kwargs = {"video": {"num_frames": 65}}
    elif case == "fps":
        mm.media_io_kwargs = {"video": {"fps": 3}}
    elif case == "max_frames":
        args.mm_processor_kwargs = {"videos_kwargs": {"max_frames": 32}}
    elif case == "resize":
        args.mm_processor_kwargs = {"videos_kwargs": {"do_resize": False}}
    with pytest.raises(ValueError):
        selection.select_frontend(args)


def test_pixel_limits_merge_before_aliases(image_service, monkeypatch):
    args, model = image_service
    model.multimodal_config.limit_per_prompt["video"].count = 1
    monkeypatch.setattr("shutil.which", lambda name: name)
    args.mm_processor_kwargs = {
        "size": {"shortest_edge": 16384, "longest_edge": 524288},
        "images_kwargs": {"size": {"longest_edge": 393216}},
        "videos_kwargs": {"min_pixels": 65536, "max_pixels": 262144},
    }
    frontend = selection.select_frontend(args)
    assert frontend is not None
    assert json.loads(frontend.args_json)["mm_processor_kwargs"] == {
        "images_kwargs": {"min_pixels": 16384, "max_pixels": 393216},
        "videos_kwargs": {"min_pixels": 65536, "max_pixels": 262144, "num_frames": 8},
    }


@pytest.mark.parametrize(
    "size",
    [
        256,
        {"width": 256},
        {"shortest_edge": 0},
        {"shortest_edge": 2048, "longest_edge": 1024},
    ],
)
def test_image_service_rejects_unsupported_size(image_service, size):
    args, _ = image_service
    args.mm_processor_kwargs = {"size": size}
    with pytest.raises(ValueError):
        selection.select_frontend(args)


def test_video_only_ignores_image_pixel_ceiling(image_service, monkeypatch):
    args, model = image_service
    mm = model.multimodal_config
    mm.limit_per_prompt["image"].count = 0
    mm.limit_per_prompt["video"].count = 1
    args.mm_processor_kwargs = {"min_pixels": 2097152}
    monkeypatch.setattr("shutil.which", lambda name: name)
    frontend = selection.select_frontend(args)
    assert frontend is not None
    assert json.loads(frontend.args_json)["mm_processor_kwargs"] == {
        "videos_kwargs": {
            "min_pixels": 2097152,
            "max_pixels": 4194304,
            "num_frames": 8,
        },
    }


def test_hy4_video_service_uses_processor_limits(image_service, monkeypatch):
    args, model = image_service
    model.architectures = ["HYV4FlashVLForConditionalGeneration"]
    monkeypatch.setattr("shutil.which", lambda name: name)
    mm = model.multimodal_config
    mm.limit_per_prompt["video"].count = 1
    frontend = selection.select_frontend(args)
    assert frontend is not None
    payload = json.loads(frontend.args_json)
    assert payload["mm_processor_kwargs"] == {
        "images_kwargs": {"max_pixels": 1048576},
        "videos_kwargs": {"max_pixels": 12582912, "max_frames": 16, "num_frames": 16},
    }
    mm.media_io_kwargs = {"video": {"num_frames": 17}}
    with pytest.raises(ValueError, match="at most 16 frames"):
        selection.select_frontend(args)

    args.mm_processor_kwargs = {"videos_kwargs": {"max_frames": 32}}
    for io, count in (({}, 16), ({"video": {"num_frames": 32}}, 32)):
        mm.media_io_kwargs = io
        frontend = selection.select_frontend(args)
        assert frontend is not None
        video = json.loads(frontend.args_json)["mm_processor_kwargs"]["videos_kwargs"]
        assert video == {"max_pixels": 12582912, "max_frames": 32, "num_frames": count}
    args.mm_processor_kwargs = {"videos_kwargs": {"max_frames": 0}}
    with pytest.raises(ValueError, match="max_frames"):
        selection.select_frontend(args)
