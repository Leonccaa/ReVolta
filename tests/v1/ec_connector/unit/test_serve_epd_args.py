# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Forward engine media arguments to the encoder."""

import argparse
import json
import shlex

from vllm.entrypoints.cli.serve_epd import _backend_args
from vllm.utils.argparse_utils import FlexibleArgumentParser


def parser():
    result = FlexibleArgumentParser()
    result.add_argument("--mm-processor-kwargs", type=json.loads)
    result.add_argument("--limit-mm-per-prompt", type=json.loads)
    result.add_argument("--served-model-name", nargs="+")
    result.add_argument("--allowed-media-domains", nargs="+")
    result.add_argument("--revision")
    result.add_argument("--dtype")
    result.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction)
    return result


def test_engine_media_options_override_encoder_and_warn(capfd):
    encoder = (
        "--mm_processor_kwargs.min_pixels=64 --revision old "
        "--no-trust-remote-code --model other --dtype float"
    )
    engine = (
        "--mm-processor-kwargs.max_pixels=1024 --revision new "
        "--trust-remote-code --served-model-name alias1 alias2 "
        "--allowed-media-domains example.org example.com "
        "--limit-mm-per-prompt '{\"image\": 2}' --model ignored "
        "--mm-processor-cache-gb 2"
    )
    encoder_tokens, engine_tokens = _backend_args(encoder, engine)
    output = capfd.readouterr()
    warning = output.out + output.err
    assert "--model" not in encoder_tokens and "--model" not in engine_tokens
    assert "--mm-processor-cache-gb" not in encoder_tokens
    assert "--mm-processor-cache-gb" in engine_tokens
    assert "--dtype" in encoder_tokens
    assert "--mm_processor_kwargs.min_pixels=64" not in encoder_tokens
    parsed = parser().parse_args([*encoder_tokens, "--dtype", "half"])
    assert parsed.mm_processor_kwargs == {"max_pixels": 1024}
    assert parsed.limit_mm_per_prompt == {"image": 2}
    assert parsed.revision == "new"
    assert parsed.trust_remote_code is True
    assert parsed.served_model_name == ["alias1", "alias2"]
    assert parsed.allowed_media_domains == ["example.org", "example.com"]
    assert parsed.dtype == "half"
    assert "--mm-processor-kwargs" in warning
    assert "--trust-remote-code" in warning
    assert "--revision" in warning


def test_preserves_distinct_encoder_options_without_warning(capfd):
    encoder, engine = _backend_args(
        "--mm-processor-cache-gb 1 --max-num-seqs 2",
        "--media-io-kwargs.video.num_frames 16 --dtype float",
    )
    assert encoder == [
        "--mm-processor-cache-gb",
        "1",
        "--max-num-seqs",
        "2",
        "--media-io-kwargs.video.num_frames",
        "16",
    ]
    assert engine[-2:] == ["--dtype", "float"]
    output = capfd.readouterr()
    assert "Encoder arguments overridden" not in output.out + output.err


def test_forwards_media_and_model_configuration_options():
    engine_tokens = [
        "--allowed-local-media-path",
        "/media",
        "--allowed-media-domains",
        "example.org",
        "example.com",
        "--code-revision",
        "code",
        "--config-format",
        "hf",
        "--enable-mm-embeds",
        "--hf-config-path",
        "configuration",
        "--hf-overrides.vision_config.hidden_size=32",
        "--interleave-mm-strings",
        "--language-model-only",
        "--limit-mm-per-prompt.image=2",
        "--media-io-kwargs.video.num_frames=16",
        "--mm-processor-kwargs.max_pixels=256",
        "--model-impl",
        "vllm",
        "--revision",
        "revision",
        "--served-model-name",
        "a",
        "b",
        "--skip-tokenizer-init",
        "--tokenizer",
        "tokenizer",
        "--tokenizer-mode",
        "hf",
        "--tokenizer-revision",
        "tokenizer-revision",
        "--trust-remote-code",
        "--trust-request-mm-kwargs",
        "--video-pruning-rate",
        "0.1",
    ]
    encoder, engine = _backend_args("", shlex.join(engine_tokens))
    assert encoder == engine_tokens
    assert engine == engine_tokens


def test_abbreviated_engine_alias_is_forwarded():
    encoder, engine = _backend_args("", "--served-model vision")
    assert encoder == ["--served-model-name", "vision"]

    from vllm.entrypoints.openai.cli_args import make_arg_parser

    parsed_encoder = make_arg_parser(FlexibleArgumentParser()).parse_args(
        ["test", *encoder]
    )
    parsed_engine = make_arg_parser(FlexibleArgumentParser()).parse_args(
        ["test", *engine]
    )
    assert parsed_encoder.served_model_name == parsed_engine.served_model_name
    assert parsed_encoder.served_model_name == ["vision"]


def test_abbreviated_encoder_option_is_overridden(capfd):
    encoder, engine = _backend_args(
        "--media-io-kw.video.num_frames=8",
        '--media_io_kwargs \'{"video": {"num_frames": 16}}\'',
    )
    output = capfd.readouterr()

    from vllm.entrypoints.openai.cli_args import make_arg_parser

    parsed_encoder = make_arg_parser(FlexibleArgumentParser()).parse_args(
        ["test", *encoder]
    )
    parsed_engine = make_arg_parser(FlexibleArgumentParser()).parse_args(
        ["test", *engine]
    )
    assert parsed_encoder.media_io_kwargs == {"video": {"num_frames": 16}}
    assert parsed_engine.media_io_kwargs == parsed_encoder.media_io_kwargs
    assert "--media-io-kw.video.num_frames=8" not in encoder
    assert "--media-io-kwargs" in output.out + output.err


def test_abbreviated_dotted_json_is_canonicalized():
    encoder, _ = _backend_args("", "--media_io_kw.video.num_frames 16")
    assert encoder == ["--media-io-kwargs.video.num_frames", "16"]

    from vllm.entrypoints.cli.serve_epd import _serve_parser

    parsed = _serve_parser().parse_args(["test", *encoder])
    assert parsed.media_io_kwargs == {"video": {"num_frames": 16}}


def test_pooling_io_plugin_is_not_forwarded():
    encoder, engine = _backend_args("", "--io-processor-plugin my-plugin")
    assert encoder == []
    assert engine == ["--io-processor-plugin", "my-plugin"]
