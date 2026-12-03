# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Forward engine media arguments to the encoder."""

import argparse
import json
import logging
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


def test_engine_media_options_override_encoder_and_warn(caplog):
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
    with caplog.at_level(logging.WARNING):
        encoder_tokens, engine_tokens = _backend_args(encoder, engine)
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
    assert any("--mm-processor-kwargs" in record.message for record in caplog.records)
    assert any("--trust-remote-code" in record.message for record in caplog.records)
    assert any("--revision" in record.message for record in caplog.records)


def test_preserves_distinct_encoder_options_without_warning(caplog):
    with caplog.at_level(logging.WARNING):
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
    assert not caplog.records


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
        "--io-processor-plugin",
        "plugin",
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
