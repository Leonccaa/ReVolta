# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Round-trip engine media arguments through the serve parser."""

import shlex

import pytest

from vllm.entrypoints.cli.serve_epd import _backend_args, _serve_parser


@pytest.mark.parametrize(
    ("dest", "args"),
    [
        ("allowed_local_media_path", "--allowed-local-media-path /media"),
        ("allowed_media_domains", "--allowed_media_domains a.example b.example"),
        ("code_revision", "--code-revision=code"),
        ("config_format", "--config-format hf"),
        ("enable_mm_embeds", "--enable-mm-embeds"),
        ("hf_config_path", "--hf-config-path config"),
        ("hf_overrides", "--hf-overrides.vision_config.hidden_size=32"),
        ("interleave_mm_strings", "--interleave-mm-strings"),
        ("language_model_only", "--language-model-only"),
        ("limit_mm_per_prompt", "--limit-mm-per-prompt.image=2"),
        ("limit_mm_per_prompt", "--limit-mm-per-prompt null"),
        ("media_io_kwargs", "--media_io_kw.video.num_frames 16"),
        ("media_io_kwargs", "--media-io-kwargs null"),
        (
            "mm_processor_kwargs",
            "--mm-processor-kw.max_pixels=65536 --mm-processor-kwargs.min_pixels=32768",
        ),
        ("mm_max_new_images", "--mm-max-new-images 0"),
        ("mm_max_new_images", "--mm-max-new-images 2"),
        ("model_impl", "--model-impl vllm"),
        ("revision", "--revision=revision"),
        ("served_model_name", "--served-model vision -1"),
        ("served_model_name", "--served-model-name=-1.0"),
        ("revision", "--revision=-1.0"),
        ("skip_tokenizer_init", "--skip-tokenizer-init"),
        ("tokenizer", "--tokenizer tokenizer"),
        ("tokenizer_mode", "--tokenizer-mode hf"),
        ("tokenizer_revision", "--tokenizer-revision tokenizer-revision"),
        ("trust_remote_code", "--trust-remote-code --no-trust-remote-code"),
        ("trust_request_mm_kwargs", "--trust-request-mm-kwargs"),
        ("video_pruning_rate", "--video-pruning-rate 0.1"),
    ],
)
def test_media_round_trip(dest, args, monkeypatch):
    monkeypatch.delenv("ENCODER_MAX_BATCH_SIZE", raising=False)
    encoder, engine = _backend_args("", args)
    parser = _serve_parser()
    assert engine == shlex.split(args)
    assert getattr(parser.parse_args(["test", *encoder]), dest) == getattr(
        parser.parse_args(["test", *engine]), dest
    )


@pytest.mark.parametrize(
    "args",
    [
        "--served-model vision -1",
        "--mm_processor_kwargs.min_pixels=64",
        "--trust-remote-code",
    ],
)
def test_encoder_media_options_rejected(args):
    with pytest.raises(ValueError, match="only in --engine-args"):
        _backend_args(args, "")


def test_error_lists_all_media_options():
    with pytest.raises(ValueError) as error:
        _backend_args("--revision old --enable-mm-embeds", "")
    assert "--revision" in str(error.value)
    assert "--enable-mm-embeds" in str(error.value)


def test_non_media_options_pass_through():
    encoder_args = "--mm-processor-cache-gb 1 --max-num-seqs 2"
    engine_args = "--io-processor-plugin my-plugin --dtype float"
    encoder, engine = _backend_args(encoder_args, engine_args)
    assert encoder == shlex.split(encoder_args)
    assert engine == shlex.split(engine_args)
    assert "--io-processor-plugin" not in encoder


@pytest.mark.parametrize(
    ("encoder_args", "engine_args"),
    [
        ("--model other", ""),
        ("", "--model=other"),
        ("", "--model=Qwen/Qwen3-0.6B"),
        ("--model Qwen/Qwen3-0.6B", ""),
    ],
)
def test_backend_model_rejected(encoder_args, engine_args):
    with pytest.raises(ValueError, match="serve-epd MODEL argument"):
        _backend_args(encoder_args, engine_args)


def test_dotted_value_that_looks_like_model_is_kept():
    args = "--hf-overrides.id2label.0 --model="
    encoder, engine = _backend_args("", args)
    assert engine == shlex.split(args)
    parsed = _serve_parser().parse_args(["test", *encoder])
    assert parsed.hf_overrides == {"id2label": {"0": "--model="}}


def test_config_file_model_is_allowed(tmp_path):
    config = tmp_path / "settings.yaml"
    config.write_text("model: other\nmax-num-seqs: 2\n")
    encoder, engine = _backend_args("", f"--config {config}")
    assert engine == ["--config", str(config)]
    assert encoder == []


def test_new_image_limit_at_encoder(monkeypatch):
    monkeypatch.delenv("ENCODER_MAX_BATCH_SIZE", raising=False)
    limit = "--mm-max-new-images=1"
    assert _backend_args(limit, "") == ([limit], [])
    assert _backend_args(limit, limit) == ([limit], [limit])
    with pytest.raises(ValueError, match="Conflicting"):
        _backend_args(limit, "--mm-max-new-images=2")
    monkeypatch.setenv("ENCODER_MAX_BATCH_SIZE", "1")
    with pytest.raises(ValueError, match="ENCODER_MAX_BATCH_SIZE"):
        _backend_args("", limit)
