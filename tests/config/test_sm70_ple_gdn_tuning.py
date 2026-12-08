# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KernelConfig.sm70_ple_tuning and sm70_gdn_tuning: defaults, native bounds,
and batches above a configured band taking the generic path."""

import os
from types import SimpleNamespace

import pytest
import torch
from pydantic import ValidationError
from torch import nn

from vllm.config.kernel import KernelConfig, Sm70GdnTuningConfig, Sm70PleTuningConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.kernels.ple.ngram import Sm70PLENgramCapability
from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn
from vllm.models.qwen4_exp.nvidia import ple_layer
from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpNGramEmbedding
from vllm.revolta_profile import apply_kernel_defaults
from vllm.revolta_profiles.qwen38_flash_next import Qwen38FlashNextProfile
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

pytestmark = pytest.mark.skip_global_cleanup


def test_defaults_are_the_former_constants():
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=2)
    )
    kernel = KernelConfig()
    apply_kernel_defaults(kernel, Qwen38FlashNextProfile.kernel_config_defaults(cfg))
    ple = kernel.sm70_ple_tuning
    assert (ple.spec_conv_max_requests, ple.spec_conv_max_rows) == (8, 64)
    assert (ple.ngram_min_tokens, ple.ngram_max_tokens) == (2, 32)
    assert (ple.ngram_wide_max_tokens, ple.ngram_max_requests) == (48, 32)
    assert ple.ngram_cpu_max_tokens == 16
    gdn_tuning = kernel.sm70_gdn_tuning
    assert gdn_tuning.tail_copy_tokens == (5, 20)
    assert gdn_tuning.mixed_qkv_verify_max_tokens == 16
    assert gdn_tuning.mixed_qkv_verify_tail_copy_tokens == (20,)
    assert (gdn_tuning.wide_min_tokens, gdn_tuning.wide_max_tokens) == (2, 64)


def test_kernel_config_cli_override_wins_over_profile():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(
        [
            "--kernel-config",
            '{"sm70_ple_tuning":{"spec_conv_max_requests":4,"ngram_max_tokens":40},'
            '"sm70_gdn_tuning":{"tail_copy_tokens":[5,10,20]}}',
        ]
    )
    config = EngineArgs.from_cli_args(args).kernel_config
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=2)
    )
    defaults = Qwen38FlashNextProfile.kernel_config_defaults(cfg)
    audit = apply_kernel_defaults(config, defaults)
    assert audit["sm70_ple_tuning"]["source"] == "explicit"
    assert audit["sm70_gdn_tuning"]["source"] == "explicit"
    assert config.sm70_ple_tuning.spec_conv_max_requests == 4
    assert config.sm70_ple_tuning.spec_conv_max_rows == 64
    assert config.sm70_ple_tuning.ngram_max_tokens == 40
    assert config.sm70_gdn_tuning.tail_copy_tokens == (5, 10, 20)


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("spec_conv_max_requests", 9, r"8 requests .*v154\.cu:622,696"),
        ("spec_conv_max_rows", 65, r"64 rows .*v154\.cu:607,680"),
    ],
)
def test_ple_spec_native_bounds(field, value, reason):
    with pytest.raises(ValidationError, match=reason):
        KernelConfig(sm70_ple_tuning={field: value})


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("tail_copy", [False, True])
def test_gdn_bands_follow_the_configuration(monkeypatch, wide, tail_copy):
    monkeypatch.setenv("VLLM_SM70_QWEN38_WIDE_M_GDN", "1" if wide else "0")
    monkeypatch.setenv("VLLM_SM70_GDN_TAIL_COPY", "1" if tail_copy else "0")
    tuning = Sm70GdnTuningConfig(
        tail_copy_tokens=(10,),
        mixed_qkv_verify_max_tokens=8,
        mixed_qkv_verify_tail_copy_tokens=(12,),
        wide_min_tokens=4,
        wide_max_tokens=24,
    )
    layer = SimpleNamespace(spec_state_replay=False, sm70_gdn_tuning=tuning)
    admits = gdn.QwenGatedDeltaNetAttention._mixed_qkv_verify_admits
    for tokens in range(0, 70):
        wide_band = wide and 4 <= tokens <= 24
        expected = 1 < tokens <= 8 or (tail_copy and tokens == 12) or wide_band
        assert admits(layer, tokens) == expected, tokens  # type: ignore[arg-type]
        expected = tokens == 10 or wide_band
        assert gdn._sm70_gdn_tail_copy_tokens_ok(tokens, tuning) == expected, tokens
    # Replay still takes every batch.
    layer.spec_state_replay = True
    assert admits(layer, 65)  # type: ignore[arg-type]


@pytest.mark.skipif(os.getenv("TRITON_INTERPRET") != "1", reason="CPU Triton required")
@pytest.mark.parametrize(
    "field,limit,requests,wide,tail_copy",
    [
        ("tail_copy_tokens", (20,), 1, False, True),
        ("mixed_qkv_verify_max_tokens", 9, 2, False, False),
        ("mixed_qkv_verify_tail_copy_tokens", (), 4, False, True),
        ("wide_min_tokens", 26, 5, True, False),
        ("wide_max_tokens", 24, 5, True, False),
    ],
)
def test_gdn_outside_configured_band_matches_mixed_verifier(
    monkeypatch, field, limit, requests, wide, tail_copy
):
    monkeypatch.setenv("VLLM_SM70_QWEN38_WIDE_M_GDN", str(int(wide)))
    monkeypatch.setenv("VLLM_SM70_GDN_TAIL_COPY", str(int(tail_copy)))
    monkeypatch.setenv("VLLM_SM70_MTP_GDN_DIRECT_OUTPUT", "1")
    monkeypatch.setattr(gdn.current_platform, "is_device_capability", lambda _: True)
    monkeypatch.setattr(gdn, "is_conv_state_dim_first", lambda: True)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))

    layer = gdn.QwenGatedDeltaNetAttention.__new__(gdn.QwenGatedDeltaNetAttention)
    nn.Module.__init__(layer)
    layer.prefix = "gdn"
    layer.tp_size = 4
    layer.num_k_heads, layer.num_v_heads = 16, 48
    layer.key_dim, layer.value_dim = 2048, 6144
    layer.head_k_dim = layer.head_v_dim = 128
    layer.conv1d = nn.Conv1d(
        2560, 2560, 4, groups=2560, bias=False, dtype=torch.float16
    )
    layer.activation = "silu"
    layer.A_log = torch.zeros(12)
    layer.dt_bias = torch.zeros(12, dtype=torch.float16)
    layer.spec_state_replay = False
    layer.enable_packed_recurrent_decode = False
    layer.enable_sm70_fused_sigmoid_mixed_qkv = True
    layer.enable_sm70_dflash2_fused_gdn_verify = False
    layer.enable_sm70_dflash2_fused_qkv_pack = False

    tokens = requests * 5
    metadata = GDNAttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=requests,
        num_spec_decode_tokens=tokens,
        num_actual_tokens=tokens,
        spec_query_start_loc=torch.arange(0, tokens + 1, 5, dtype=torch.int32),
        spec_state_indices_tensor=torch.arange(1, tokens + 1, dtype=torch.int32).view(
            -1, 5
        ),
        spec_sequence_masks=torch.ones(requests, dtype=torch.bool),
        num_accepted_tokens=torch.full((requests,), 2, dtype=torch.int32),
        max_query_len=5,
    )
    monkeypatch.setattr(
        gdn,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"gdn": metadata}),
    )
    generator = torch.Generator().manual_seed(431)
    width = 4096 if field == "tail_copy_tokens" else 2560
    qkv = torch.randn(tokens, width, dtype=torch.float16, generator=generator)
    a, b = torch.randn(2, tokens, 12, dtype=torch.float16, generator=generator)
    conv = torch.randn(tokens + 1, 2560, 7, dtype=torch.float16, generator=generator)
    state = torch.randn(tokens + 1, 12, 128, 128, generator=generator) * 0.1
    mixed_verifier = gdn.fused_sigmoid_gating_delta_rule_update_mixed_qkv
    calls = []

    def record_mixed(**kwargs):
        calls.append(True)
        return mixed_verifier(**kwargs)

    monkeypatch.setattr(
        gdn, "fused_sigmoid_gating_delta_rule_update_mixed_qkv", record_mixed
    )

    def run(tuning):
        layer.sm70_gdn_tuning = tuning
        cache = conv.clone(), state.clone()
        output = torch.empty(tokens, 12, 128, dtype=torch.float16)
        with torch.inference_mode():
            layer._forward_core(qkv.clone()[:, :2560], b, a, output, cache)
        return output, *cache

    expected = run(Sm70GdnTuningConfig())
    assert calls == [True]
    calls.clear()
    actual = run(Sm70GdnTuningConfig(**{field: limit}))
    assert not calls
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _cpu_ngram_module(tuning: Sm70PleTuningConfig) -> Qwen4ExpNGramEmbedding:
    module = Qwen4ExpNGramEmbedding.__new__(Qwen4ExpNGramEmbedding)
    nn.Module.__init__(module)
    module.ngram_size = 3
    module.heads_per_ngram = 8
    module.ngram_heads = 16
    module.eos_token_id = 248044
    module._sm70_ple_ngram = Sm70PLENgramCapability(tuning)
    module.register_buffer("positions_buffer", torch.arange(64))
    module.register_buffer("padded_buffer", torch.empty(4, 64, dtype=torch.long))
    module.register_buffer(
        "layer_multipliers",
        torch.tensor([3229177723303, 2164907095717, 1840338581269]),
    )
    module.register_buffer(
        "ngram_heads_vocab_sizes",
        torch.tensor([20000003 + 14 * i for i in range(16)]),
    )
    module.register_buffer(
        "ngram_heads_offsets", torch.tensor([20000003 * i for i in range(16)])
    )
    return module


@pytest.mark.skipif(os.getenv("TRITON_INTERPRET") != "1", reason="CPU Triton required")
@pytest.mark.parametrize(
    "field,limit,wide",
    [
        ("ngram_min_tokens", 7, False),
        ("ngram_max_tokens", 5, False),
        ("ngram_wide_max_tokens", 5, True),
        ("ngram_max_requests", 2, False),
    ],
)
def test_ngram_batch_outside_band_takes_the_torch_path(monkeypatch, field, limit, wide):
    monkeypatch.setenv("VLLM_SM70_PLE_NGRAM_BATCH", "1")
    monkeypatch.setenv("VLLM_SM70_QWEN38_WIDE_M_PLE", str(int(wide)))
    monkeypatch.setattr(ple_layer, "is_offload_process", lambda: False)
    monkeypatch.setattr(
        ple_layer.current_platform, "is_device_capability", lambda _: True
    )
    # Simulate SM70 admission while running both implementations on CPU.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    layer = _cpu_ngram_module(Sm70PleTuningConfig())
    ids = torch.tensor([11, 23, 4, layer.eos_token_id, 9, 42], dtype=torch.int32)
    starts = torch.tensor([0, 1, 4, 6], dtype=torch.int32)
    history = torch.tensor([[6, 5], [8, 7], [3, 2]], dtype=torch.int32)
    expected = layer.compute_ngram_ids(ids, starts, history)

    layer._sm70_ple_ngram = Sm70PLENgramCapability(
        Sm70PleTuningConfig(**{field: limit})
    )
    monkeypatch.setattr(
        ple_layer, "sm70_ple_ngram_ids", lambda *args: pytest.fail("Triton route taken")
    )
    actual = layer.compute_ngram_ids(ids, starts, history)
    assert torch.equal(actual, expected)


def test_ngram_cpu_batch_above_band_takes_the_torch_path(monkeypatch):
    monkeypatch.setattr(ple_layer, "is_offload_process", lambda: True)
    small = _cpu_ngram_module(Sm70PleTuningConfig())
    narrow = _cpu_ngram_module(Sm70PleTuningConfig(ngram_cpu_max_tokens=4))
    calls = []
    original = Qwen4ExpNGramEmbedding._compute_ngram_ids_cpu_small

    def record(self, *args):
        calls.append(self._sm70_ple_ngram.tuning.ngram_cpu_max_tokens)
        return original(self, *args)

    monkeypatch.setattr(Qwen4ExpNGramEmbedding, "_compute_ngram_ids_cpu_small", record)
    generator = torch.Generator().manual_seed(20261208)
    starts = torch.tensor([0, 3, 7, 10], dtype=torch.int32)
    ids = torch.randint(0, 248050, (10,), generator=generator, dtype=torch.int32)
    context = torch.randint(0, 248050, (3, 2), generator=generator, dtype=torch.int32)
    ids[ids % 7 == 0] = small.eos_token_id
    expected = small.compute_ngram_ids(ids, starts, context)
    actual = narrow.compute_ngram_ids(ids, starts, context)
    assert calls == [16]
    assert torch.equal(actual, expected)
