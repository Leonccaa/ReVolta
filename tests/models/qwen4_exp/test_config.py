# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm.config import ModelConfig, VllmConfig
from vllm.model_executor.model_loader.utils import get_model_architecture
from vllm.model_executor.models.config import (
    Qwen3_5ForConditionalGenerationConfig,
    Qwen4ExpForConditionalGenerationConfig,
)
from vllm.models.qwen4_exp.config import Qwen4ExpTextConfig
from vllm.models.qwen4_exp.nvidia.model_state import Qwen4ExpModelState
from vllm.tokenizers.registry import resolve_tokenizer_args
from vllm.v1.attention.backends.short_conv_attn import (
    PleShortConvAttentionMetadataBuilder,
)
from vllm.v1.worker.gpu.model_states.mamba_hybrid import (
    MambaHybridAttnMetadata,
    MambaHybridModelState,
)


def test_sm70_v2_route_accepts_prefix_caching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        Qwen3_5ForConditionalGenerationConfig,
        "verify_and_update_config",
        lambda _config: None,
    )
    text_config = SimpleNamespace(
        hc_count=4,
        ple_layer_ids=[2],
        indexer_n_heads=4,
        rope_parameters={"mrope_section": [11, 11, 10]},
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(rope_parameters={"mrope_interleaved": True}),
            hf_text_config=text_config,
            multimodal_config=SimpleNamespace(language_model_only=True),
        ),
        cache_config=SimpleNamespace(enable_prefix_caching=True),
        parallel_config=SimpleNamespace(
            enable_dbo=False, ubatch_size=1, decode_context_parallel_size=1
        ),
        speculative_config=None,
        use_v2_model_runner=True,
    )

    Qwen4ExpForConditionalGenerationConfig.verify_and_update_config(vllm_config)
    assert "mrope_section" not in text_config.rope_parameters
    assert "mrope_interleaved" not in vllm_config.model_config.hf_config.rope_parameters


@pytest.mark.skip_global_cleanup
def test_sm70_route_accepts_multimodal_tower_and_preserves_mrope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        Qwen3_5ForConditionalGenerationConfig,
        "verify_and_update_config",
        lambda _config: None,
    )
    text_config = SimpleNamespace(
        hc_count=4,
        ple_layer_ids=[2],
        indexer_n_heads=4,
        rope_parameters={"mrope_section": [11, 11, 10]},
    )
    multimodal_config = SimpleNamespace(language_model_only=False)
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(rope_parameters={}),
            hf_text_config=text_config,
            multimodal_config=multimodal_config,
        ),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        parallel_config=SimpleNamespace(
            enable_dbo=False, ubatch_size=1, decode_context_parallel_size=1
        ),
        speculative_config=None,
    )

    Qwen4ExpForConditionalGenerationConfig.verify_and_update_config(vllm_config)

    assert text_config.rope_parameters == {"mrope_section": [11, 11, 10]}


@pytest.mark.parametrize(
    "architecture",
    [
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4MoeForConditionalGeneration",
    ],
)
def test_qwen4_exp_defaults_to_v2_even_when_quantized_moe(
    architecture: str,
) -> None:
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            runner_type="generate",
            architectures=[architecture],
            is_moe=True,
            is_quantized=True,
        )
    )

    assert VllmConfig._is_default_v2_model_runner_model(vllm_config)


def test_qwen4_moe_checkpoint_config_loads(tmp_path) -> None:
    """A `qwen4_moe` config.json with nested text/vision configs loads through
    ModelConfig and resolves to the Qwen4Exp model implementation."""
    text_config = Qwen4ExpTextConfig(
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        split_ngram_parts=128,
    ).to_dict()
    config = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {**text_config, "model_type": "qwen4_moe_text"},
        "vision_config": {"model_type": "qwen4_moe_vision"},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))

    model_config = ModelConfig(str(tmp_path), skip_tokenizer_init=True)

    assert model_config.hf_config.model_type == "qwen4_exp"
    assert model_config.hf_text_config.num_hidden_layers == 2
    assert model_config.hf_text_config.split_ngram_parts == 128
    assert model_config.architecture == "Qwen4MoeForConditionalGeneration"
    model_cls, arch = get_model_architecture(model_config)
    assert arch == "Qwen4MoeForConditionalGeneration"
    qwen4_exp = import_module("vllm.models.qwen4_exp")
    assert model_cls is qwen4_exp.Qwen4ExpForConditionalGeneration


_NATIVE_TOKENIZER = """
from transformers import PreTrainedTokenizer


class NativeTokenizer(PreTrainedTokenizer):
    def apply_chat_template(self, conversation, **kwargs):
        return []
"""


def _write_qwen4_checkpoint(path, tokenizer: str) -> None:
    text_config = Qwen4ExpTextConfig(
        num_hidden_layers=2, layer_types=["linear_attention", "full_attention"]
    ).to_dict()
    config = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {**text_config, "model_type": "qwen4_moe_text"},
        "vision_config": {"model_type": "qwen4_moe_vision"},
    }
    (path / "config.json").write_text(json.dumps(config))
    if tokenizer == "native":
        (path / "tokenization_native.py").write_text(_NATIVE_TOKENIZER)
        tokenizer_config = {
            "tokenizer_class": "NativeTokenizer",
            "auto_map": {
                "AutoTokenizer": ["tokenization_native.NativeTokenizer", None]
            },
        }
    else:
        tokenizer_config = {"tokenizer_class": "TokenizersBackend"}
    (path / "tokenizer_config.json").write_text(json.dumps(tokenizer_config))


@pytest.mark.parametrize(
    ("tokenizer", "trust_remote_code", "tokenizer_mode", "skip", "expected", "loaded"),
    [
        ("native", True, "auto", False, "qwen4", "qwen4"),
        ("native", False, "auto", False, "auto", "hf"),
        ("compat", True, "auto", False, "auto", "hf"),
        ("compat", False, "qwen4", False, "qwen4", "qwen4"),
        ("compat", True, "auto", True, "qwen4", "qwen4"),
    ],
)
def test_qwen4_tokenizer_mode_follows_native_chat_encoding(
    tmp_path, tokenizer, trust_remote_code, tokenizer_mode, skip, expected, loaded
) -> None:
    """Qwen4 defaults to the qwen4 tokenizer mode only when the tokenizer
    class encodes chat natively; otherwise auto stays and loads as hf. Without
    tokenizer init there is no tokenizer to check."""
    checkpoint = tmp_path / tokenizer
    checkpoint.mkdir()
    _write_qwen4_checkpoint(checkpoint, tokenizer)

    model_config = ModelConfig(
        str(checkpoint),
        tokenizer_mode=tokenizer_mode,
        trust_remote_code=trust_remote_code,
        skip_tokenizer_init=skip,
    )

    assert model_config.tokenizer_mode == expected
    # The tokenizer and the renderer load for the resolved mode.
    resolved_mode, *_ = resolve_tokenizer_args(
        str(checkpoint), tokenizer_mode=model_config.tokenizer_mode
    )
    assert resolved_mode == loaded


def test_qwen4_exp_rejects_explicit_v1_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "vllm.config.vllm.envs.VLLM_USE_V2_MODEL_RUNNER",
        False,
    )
    vllm_config = SimpleNamespace(
        is_cpu_encoder_only=False,
        speculative_config=None,
        model_config=SimpleNamespace(
            architectures=["Qwen4ExpForCausalLM"],
        ),
    )

    with pytest.raises(ValueError, match="requires Model Runner V2"):
        VllmConfig.use_v2_model_runner.fget(vllm_config)


def test_initial_sm70_v2_route_accepts_native_mtp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        Qwen3_5ForConditionalGenerationConfig,
        "verify_and_update_config",
        lambda _config: None,
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                hc_count=4,
                ple_layer_ids=[2],
                indexer_n_heads=4,
            ),
            multimodal_config=None,
        ),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        parallel_config=SimpleNamespace(
            enable_dbo=False, ubatch_size=1, decode_context_parallel_size=1
        ),
        speculative_config=SimpleNamespace(method="mtp"),
    )

    Qwen4ExpForConditionalGenerationConfig.verify_and_update_config(vllm_config)


def test_initial_sm70_v2_route_rejects_unvalidated_speculator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        Qwen3_5ForConditionalGenerationConfig,
        "verify_and_update_config",
        lambda _config: None,
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                hc_count=4,
                ple_layer_ids=[2],
                indexer_n_heads=4,
            ),
            multimodal_config=None,
        ),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        parallel_config=SimpleNamespace(
            enable_dbo=False, ubatch_size=1, decode_context_parallel_size=1
        ),
        # DFlash is admitted only with a declared feature contract
        # (test_dflash_capture.py); other learned proposers stay rejected.
        speculative_config=SimpleNamespace(method="dspark"),
    )

    with pytest.raises(NotImplementedError, match="supports only its native MTP"):
        Qwen4ExpForConditionalGenerationConfig.verify_and_update_config(vllm_config)


def test_qwen4_exp_registers_v2_model_state() -> None:
    from vllm.models.qwen4_exp.nvidia.model import (
        Qwen4ExpForCausalLM,
        Qwen4ExpForConditionalGeneration,
    )

    assert Qwen4ExpForCausalLM.get_model_state_cls() is Qwen4ExpModelState
    assert Qwen4ExpForConditionalGeneration.get_model_state_cls() is Qwen4ExpModelState


def test_qwen4_exp_v2_model_state_uses_committed_ngram_context() -> None:
    model_state = object.__new__(Qwen4ExpModelState)
    model_state.uses_ngram_embedding = True
    model_state.ngram_context_len = 3
    model_state.ngram_eos_token_id = 99
    model_state.ngram_context = torch.empty((4, 3), dtype=torch.int32)
    model_state.ngram_context_offsets = torch.arange(-3, 0, dtype=torch.int64)
    model_state.ple_query_start_loc = torch.empty(5, dtype=torch.int32)
    # 1CatAI #988 added the fused-input admission state; keep the torch path.
    model_state._ple_kernel_config = SimpleNamespace(
        ple_input_prepare=False, ple_input_preparations={}
    )
    model_state._ple_input_hardware = False

    input_batch = SimpleNamespace(
        num_reqs=2,
        num_reqs_after_padding=3,
        idx_mapping=torch.tensor([1, 0]),
        query_start_loc=torch.tensor([0, 2, 3, 3], dtype=torch.int32),
    )
    req_states = SimpleNamespace(
        num_computed_tokens=SimpleNamespace(gpu=torch.tensor([3, 1])),
        all_token_ids=SimpleNamespace(
            gpu=torch.tensor([[1, 2, 3, 4], [20, 21, 22, 23]], dtype=torch.int32)
        ),
    )

    with patch.object(MambaHybridModelState, "prepare_inputs", return_value={}):
        model_inputs = model_state.prepare_inputs(input_batch, req_states)

    torch.testing.assert_close(
        model_inputs["query_start_loc"],
        torch.tensor([0, 2, 3, 3], dtype=torch.int32),
    )
    torch.testing.assert_close(
        model_inputs["ngram_context"],
        torch.tensor([[99, 99, 20], [1, 2, 3], [99, 99, 99]], dtype=torch.int32),
    )


def test_qwen4_exp_ple_builder_receives_v2_decode_metadata() -> None:
    num_accepted_tokens = torch.tensor([1, 2], dtype=torch.int32)
    num_decode_draft_tokens_cpu = torch.tensor([-1, 2], dtype=torch.int32)
    metadata = MambaHybridAttnMetadata(
        is_prefilling=torch.tensor([False, False]),
        num_accepted_tokens=num_accepted_tokens,
        num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
    )
    builder = PleShortConvAttentionMetadataBuilder.__new__(
        PleShortConvAttentionMetadataBuilder
    )

    kwargs = metadata.get_extra_attn_kwargs(builder, num_reqs=2)

    torch.testing.assert_close(kwargs["num_accepted_tokens"], num_accepted_tokens)
    torch.testing.assert_close(
        kwargs["num_decode_draft_tokens_cpu"], num_decode_draft_tokens_cpu
    )


def test_qwen4_exp_qsa_owns_qkv_projection_for_private_qwen3_api() -> None:
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAAttention

    class AddRotaryOffset(torch.nn.Module):
        def forward(self, positions, query, key):
            del positions
            return query + 1, key + 2

    layer = object.__new__(Qwen4ExpQSAAttention)
    torch.nn.Module.__init__(layer)
    layer.q_size = 4
    layer.kv_size = 2
    layer.num_heads = 2
    layer.num_kv_heads = 1
    layer.head_dim = 2
    layer.q_norm = torch.nn.Identity()
    layer.k_norm = torch.nn.Identity()
    layer.rotary_emb = AddRotaryOffset()
    qkv = torch.arange(12, dtype=torch.float32).reshape(1, 12)

    query, key, value, gate = layer._project_qkv_gate(
        qkv, torch.tensor([0], dtype=torch.int64)
    )

    torch.testing.assert_close(query, torch.tensor([[1, 2, 5, 6.0]]))
    torch.testing.assert_close(gate, torch.tensor([[2, 3, 6, 7.0]]))
    torch.testing.assert_close(key, torch.tensor([[10, 11.0]]))
    torch.testing.assert_close(value, torch.tensor([[10, 11.0]]))


def test_qwen4_exp_qsa_uses_private_mrope_signature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.models.qwen4_exp.nvidia import indexer_qsa

    calls = []

    def private_triton_mrope(
        query,
        key,
        cos,
        sin,
        mrope_section,
        head_size,
        rotary_dim,
        mrope_interleaved,
    ):
        calls.append(
            (
                cos.shape,
                sin.shape,
                mrope_section,
                head_size,
                rotary_dim,
                mrope_interleaved,
            )
        )
        return query, key

    monkeypatch.setattr(indexer_qsa, "triton_mrope", private_triton_mrope)
    cache = torch.zeros(16, 4)
    rotary_emb = SimpleNamespace(
        rotary_dim=2,
        mrope_section=[1, 0, 0],
        mrope_interleaved=True,
        _match_cos_sin_cache_dtype=lambda _tensor: cache,
    )
    tensor = torch.arange(8, dtype=torch.float32).reshape(2, 1, 4)
    positions = torch.tensor([[0, 1], [2, 3], [4, 5]])

    output = indexer_qsa.apply_qsa_rope(rotary_emb, positions, tensor)

    torch.testing.assert_close(output, tensor)
    assert calls == [
        (torch.Size([3, 2, 2]), torch.Size([3, 2, 2]), [1, 0, 0], 4, 2, True)
    ]
