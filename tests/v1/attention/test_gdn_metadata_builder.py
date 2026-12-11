# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for GDNAttentionMetadataBuilder.build().

When there is no prefill, SM70 Qwen MTP keeps ordinary non-spec decode
rows on the decode fastpath while routing speculative verification separately.
When a prefill is present, the layer sends the whole non-spec group through
its chunk path.
"""

import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode, unset_fake_temporarily

import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as qwen_gdn
from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_vllm_config,
)
from vllm.config import SpeculativeConfig, VllmConfig, set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import set_forward_context
from vllm.model_executor import parameter
from vllm.model_executor.layers import linear
from vllm.model_executor.layers.mamba.gdn import base
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    _qwen_gdn_run_recurrent_core,
    _sm70_qwen_gdn_full_forward_enabled,
    _sm70_qwen_gdn_spec_core_enabled,
    qwen_gdn_attention_core_spec_commit,
)
from vllm.v1.attention.backends import gdn_attn
from vllm.v1.attention.backends.gdn_attn import (
    GDNAttentionMetadata,
    GDNAttentionMetadataBuilder,
    build_gdn_spec_decode_state_contract,
    gdn_spec_metadata_tensors,
    get_registered_gdn_spec_metadata_tensors,
    prepare_dflash2_gdn_group_metadata,
    select_gdn_state_block_ids,
)
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.worker import workspace
from vllm.v1.worker.gpu.attn_utils import compute_common_gdn_attn_metadata
from vllm.v1.worker.gpu.model_states import mamba_hybrid
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

BLOCK_SIZE = 16
DEVICE = torch.device("cpu")


@pytest.fixture
def native_gdn_workspace(monkeypatch):
    manager = workspace.WorkspaceManager(DEVICE)
    monkeypatch.setattr(workspace, "_manager", manager)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    return manager


@pytest.mark.parametrize(
    "runner_v2,tp,lane",
    [(True, 1, False), (False, 1, False), (True, 2, False), (True, 1, True)],
)
def test_native_gdn_prefill_workspace_reuse(
    monkeypatch, local_gdn_model, native_gdn_workspace, runner_v2, tp, lane
):
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", str(int(runner_v2)))
    # The MRV2 CPU tests' setup: the config check, not a kernel, needs Triton.
    monkeypatch.setattr("vllm.config.vllm.HAS_TRITON", True)
    config = create_vllm_config(
        model_name=local_gdn_model, dtype=torch.float16, max_num_batched_tokens=256
    )
    config.cache_config.mamba_ssm_cache_dtype = "float32"
    if lane:
        # With the prefill lane on the main path steps up to 64 tokens: the
        # workspace is reserved for them, not max_num_batched_tokens.
        config.prefill_lane_config.enabled = True
        config.scheduler_config.max_num_scheduled_tokens = 64
        config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
        config.scheduler_config.main_step_buffer_tokens = config.main_step_max_tokens()
    assert config.main_step_max_tokens() == (64 if lane else 256)
    gdn_config = SimpleNamespace(
        hidden_size=256,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        linear_num_key_heads=4 if tp == 1 else 16,
        linear_num_value_heads=12 if tp == 1 else 32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )
    manager = native_gdn_workspace
    get_simultaneous = manager.get_simultaneous

    def get_cpu_buffers(*shapes_and_dtypes):
        with unset_fake_temporarily():
            return get_simultaneous(*shapes_and_dtypes)

    # Build fake accelerator weights but reserve real CPU workspace storage.
    with monkeypatch.context() as patch:
        for source in (base, linear, parameter):
            patch.setattr(source, "get_tensor_model_parallel_rank", lambda: 0)
            patch.setattr(source, "get_tensor_model_parallel_world_size", lambda: tp)
        patch.delenv("VLLM_SM70_GDN_NATIVE_PREFILL", raising=False)
        patch.setattr(
            qwen_gdn.current_platform, "is_device_capability", lambda c: c == 70
        )
        patch.setattr(
            qwen_gdn.flashnext_prefill_ops,
            "has_sm70_flashnext_prefill_ops",
            lambda: True,
        )
        patch.setattr(
            qwen_gdn, "_resolve_gdn_prefill_backend", lambda _: ("flashqla_sm70",) * 2
        )
        patch.setattr(manager, "get_simultaneous", get_cpu_buffers)
        with set_current_vllm_config(config), FakeTensorMode(), torch.device("cuda"):
            qwen_gdn.QwenGatedDeltaNetAttention(
                gdn_config, config, "layers.0.linear_attn"
            )
    if not runner_v2:
        assert manager._current_workspaces == [None]
        return

    manager.lock()
    max_tokens = config.main_step_max_tokens()
    heads = 12 if tp == 1 else 16
    full = qwen_gdn._sm70_native_gdn_prefill_workspace(max_tokens, heads)
    storage = full[0].untyped_storage().data_ptr()
    for tokens in (1, max_tokens - 1, max_tokens):
        assert all(
            buf.untyped_storage().data_ptr() == storage
            for buf in qwen_gdn._sm70_native_gdn_prefill_workspace(tokens, heads)
        )
    # Beyond the step the locked workspace refuses to grow.
    with pytest.raises(AssertionError, match="locked"):
        qwen_gdn._sm70_native_gdn_prefill_workspace(max_tokens + 1, heads)


def test_sm70_qwen_gdn_warmup_uses_bound_forward_context(monkeypatch):
    calls: list[str] = []

    class BoundGDNLayer:
        def _warmup_sm70_causal_conv1d_real_state(self) -> bool:
            calls.append("bound")
            return True

    monkeypatch.setattr(
        qwen_gdn.envs, "VLLM_SM70_AUX_KERNEL_WARMUP", True, raising=False
    )
    monkeypatch.setattr(
        qwen_gdn.current_platform,
        "is_device_capability",
        lambda capability: capability == 70,
    )

    assert qwen_gdn._warmup_sm70_qwen_gdn_causal_conv1d(
        {"unrelated": object(), "model.layers.0.linear_attn": BoundGDNLayer()}
    )
    assert calls == ["bound"]


def test_disabled_gdn_core_dump_avoids_cuda_runtime_query(monkeypatch):
    monkeypatch.delenv("VLLM_SM70_DUMP_GDN_CORE_DIR", raising=False)
    monkeypatch.delenv("VLLM_SM70_DUMP_GDN_GRAPH_BUFFERS", raising=False)
    monkeypatch.delenv("VLLM_SM70_DUMP_GDN_GRAPH_DIR", raising=False)

    def fail_debug_work(*_args, **_kwargs):
        raise AssertionError("disabled debug hook performed debug work")

    cuda_module = vars(qwen_gdn.torch)["cuda"]
    monkeypatch.setattr(cuda_module, "is_current_stream_capturing", fail_debug_work)
    monkeypatch.setattr(qwen_gdn, "_sm70_gdn_graph_buffer_copy", fail_debug_work)
    qwen_gdn._sm70_dump_gdn_core_tensor(
        "input_qkv",
        "layer.0",
        torch.zeros(1),
    )


def test_mamba_hybrid_passes_seq_lens_cpu_upper_bound(monkeypatch):
    """Flash-V100 metadata must not lazily copy seq_lens back from the GPU."""

    captured_kwargs = None

    def capture_build_attn_metadata(**kwargs):
        nonlocal captured_kwargs
        captured_kwargs = kwargs
        return {}

    monkeypatch.setattr(
        mamba_hybrid,
        "build_attn_metadata",
        capture_build_attn_metadata,
    )
    state = object.__new__(MambaHybridModelState)
    state.max_model_len = 4096
    seq_lens_cpu_upper_bound = torch.tensor([130], dtype=torch.int32)
    input_batch = SimpleNamespace(
        num_reqs=1,
        num_tokens=8,
        num_reqs_after_padding=1,
        num_tokens_after_padding=8,
        query_start_loc_np=np.array([0, 8], dtype=np.int32),
        num_scheduled_tokens=np.array([8], dtype=np.int32),
        is_prefilling_np=np.array([False]),
        query_start_loc=torch.tensor([0, 8], dtype=torch.int32),
        seq_lens=torch.tensor([123], dtype=torch.int32),
        seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
        dcp_local_seq_lens=None,
        prefix_anchor_lens=None,
        is_dummy_batch=False,
    )
    state.prepare_attn(
        input_batch,
        CUDAGraphMode.NONE,
        block_tables=(),
        slot_mappings=torch.empty((0, 8), dtype=torch.int32),
        attn_groups=[],
        kv_cache_config=SimpleNamespace(kv_cache_groups=[]),
        for_capture=True,
    )

    assert captured_kwargs is not None
    assert captured_kwargs["seq_lens_cpu_upper_bound"] is seq_lens_cpu_upper_bound


@pytest.fixture
def local_gdn_model(tmp_path: Path) -> str:
    model_dir = tmp_path / "gdn-test-model"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "config.json").write_text(
        """
{
  "architectures": ["LlamaForCausalLM"],
  "model_type": "llama",
  "hidden_size": 1024,
  "intermediate_size": 4096,
  "num_hidden_layers": 1,
  "num_attention_heads": 4,
  "num_key_value_heads": 1,
  "head_dim": 256,
  "vocab_size": 32000,
  "max_position_embeddings": 2048,
  "bos_token_id": 1,
  "eos_token_id": 2,
  "rope_theta": 10000.0
}
""",
        encoding="utf-8",
    )
    return str(model_dir)


@dataclass
class GDNBuildTestCase:
    """Specification for a GDN metadata builder classification test."""

    seq_lens: list[int]
    query_lens: list[int]
    num_decode_draft_tokens: list[int] | None  # None = no spec config
    num_speculative_tokens: int
    expected_num_decodes: int
    expected_num_prefills: int
    expected_num_prefill_tokens: int
    expected_num_spec_decodes: int


GDN_BUILD_TEST_CASES = {
    # The original #34845 crash: non-spec query_len=1 + spec decode
    "mixed_decode_and_spec_decode": GDNBuildTestCase(
        seq_lens=[65, 20],
        query_lens=[1, 3],
        num_decode_draft_tokens=[-1, 2],
        num_speculative_tokens=2,
        expected_num_decodes=1,
        expected_num_prefills=0,
        expected_num_prefill_tokens=0,
        expected_num_spec_decodes=1,
    ),
    # All requests are spec decodes — no reclassification needed
    "pure_spec_decode": GDNBuildTestCase(
        seq_lens=[50, 30],
        query_lens=[3, 3],
        num_decode_draft_tokens=[2, 2],
        num_speculative_tokens=2,
        expected_num_decodes=0,
        expected_num_prefills=0,
        expected_num_prefill_tokens=0,
        expected_num_spec_decodes=2,
    ),
    # No speculative config at all — standard decode path
    "pure_regular_decode": GDNBuildTestCase(
        seq_lens=[40, 30, 20],
        query_lens=[1, 1, 1],
        num_decode_draft_tokens=None,
        num_speculative_tokens=0,
        expected_num_decodes=3,
        expected_num_prefills=0,
        expected_num_prefill_tokens=0,
        expected_num_spec_decodes=0,
    ),
    # Multi-token prefill alongside spec decode — no decode to reclassify
    "spec_decode_with_real_prefill": GDNBuildTestCase(
        seq_lens=[100, 20],
        query_lens=[50, 3],
        num_decode_draft_tokens=[-1, 2],
        num_speculative_tokens=2,
        expected_num_decodes=0,
        expected_num_prefills=1,
        expected_num_prefill_tokens=50,
        expected_num_spec_decodes=1,
    ),
    # All three types in one batch — metadata counts each type separately
    "prefill_decode_and_spec_decode": GDNBuildTestCase(
        seq_lens=[100, 65, 20],
        query_lens=[50, 1, 3],
        num_decode_draft_tokens=[-1, -1, 2],
        num_speculative_tokens=2,
        expected_num_decodes=1,
        expected_num_prefills=1,
        expected_num_prefill_tokens=50,
        expected_num_spec_decodes=1,
    ),
    # Multiple non-spec query_len=1 requests stay on the decode fastpath
    "multiple_decodes_kept_decode": GDNBuildTestCase(
        seq_lens=[40, 50, 60, 20],
        query_lens=[1, 1, 1, 3],
        num_decode_draft_tokens=[-1, -1, -1, 2],
        num_speculative_tokens=2,
        expected_num_decodes=3,
        expected_num_prefills=0,
        expected_num_prefill_tokens=0,
        expected_num_spec_decodes=1,
    ),
    # Zero-length padded sequence excluded from counts
    "zero_length_padding_with_spec": GDNBuildTestCase(
        seq_lens=[16, 65, 20],
        query_lens=[0, 1, 3],
        num_decode_draft_tokens=[-1, -1, 2],
        num_speculative_tokens=2,
        expected_num_decodes=1,
        expected_num_prefills=0,
        expected_num_prefill_tokens=0,
        expected_num_spec_decodes=1,
    ),
}


def _create_gdn_builder(
    model_name: str,
    num_speculative_tokens: int = 0,
    use_full_cuda_graph: bool = False,
    mamba_cache_mode: str = "none",
    max_cudagraph_capture_size: int = 4,
    device: torch.device = DEVICE,
    speculative_method: str = "ngram",
) -> GDNAttentionMetadataBuilder:
    """Create a GDNAttentionMetadataBuilder with minimal config."""
    vllm_config = create_vllm_config(model_name=model_name, block_size=BLOCK_SIZE)
    vllm_config.cache_config.mamba_cache_mode = mamba_cache_mode
    if use_full_cuda_graph:
        vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
        vllm_config.compilation_config.max_cudagraph_capture_size = (
            max_cudagraph_capture_size
        )
    else:
        # Keep the helper's default contract explicit. The repository-wide
        # compilation default may select FULL graphs on CUDA platforms, which
        # would pad otherwise eager metadata and make these tests route-dependent.
        vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    if num_speculative_tokens > 0:
        vllm_config.speculative_config = SpeculativeConfig(
            method="ngram",
            num_speculative_tokens=num_speculative_tokens,
        )
        # MTP construction normally needs the target/draft model configs. The
        # metadata-only fixture has no draft model, but the builder only needs
        # its method and width.
        vllm_config.speculative_config.method = speculative_method
    mamba_spec = MambaSpec(
        block_size=BLOCK_SIZE,
        shapes=((16, 64),),
        dtypes=(torch.float16,),
        num_speculative_blocks=num_speculative_tokens,
    )
    return GDNAttentionMetadataBuilder(
        kv_cache_spec=mamba_spec,
        layer_names=["layer.0"],
        vllm_config=vllm_config,
        device=device,
    )


def _clear_envs_cache() -> None:
    cache_clear = getattr(
        getattr(qwen_gdn.envs, "__getattr__", None), "cache_clear", None
    )
    if cache_clear is not None:
        cache_clear()


def _build(
    builder: GDNAttentionMetadataBuilder,
    batch_spec: BatchSpec,
    num_decode_draft_tokens: list[int] | None = None,
    use_common_metadata: bool = False,
    is_prefilling: list[bool] | None = None,
) -> GDNAttentionMetadata:
    """Build GDN attention metadata, optionally with spec-decode kwargs."""
    common = create_common_attn_metadata(batch_spec, BLOCK_SIZE, DEVICE)
    if is_prefilling is not None:
        common = common.replace(
            is_prefilling=torch.tensor(is_prefilling, dtype=torch.bool, device=DEVICE)
        )
    kwargs: dict = {}
    if num_decode_draft_tokens is not None:
        num_decode_draft_tokens_cpu = torch.tensor(
            num_decode_draft_tokens, dtype=torch.int32, device="cpu"
        )
        num_accepted_tokens = torch.ones(
            batch_spec.batch_size, dtype=torch.int32, device=DEVICE
        )
        kwargs["num_decode_draft_tokens_cpu"] = num_decode_draft_tokens_cpu
        kwargs["num_accepted_tokens"] = num_accepted_tokens
        if use_common_metadata:
            kwargs["common_gdn_metadata"] = compute_common_gdn_attn_metadata(
                num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
                query_start_loc=common.query_start_loc,
                query_start_loc_cpu=common.query_start_loc_cpu,
                num_spec_state_tokens=builder.num_spec_state_tokens,
                legacy_mixed_decode_routing=(
                    qwen_gdn.envs.VLLM_SM70_MTP_LEGACY_GDN_MIXED_DECODE_ROUTING
                ),
            )
    return builder.build(common_prefix_len=0, common_attn_metadata=common, **kwargs)


@pytest.mark.parametrize(
    ("method", "toolkit", "primary", "legacy", "original"),
    [
        pytest.param("dflash", "missing", None, None, False, id="dflash-no-toolkit"),
        pytest.param("mtp", "runtime", None, None, False, id="mtp-runtime-only"),
        pytest.param("dflash", "nvcc", None, None, True, id="dflash-toolkit"),
        pytest.param("mtp", "nvcc", None, None, True, id="mtp-toolkit"),
        pytest.param("dflash", "missing", "1", "0", True, id="primary-on"),
        pytest.param("mtp", "nvcc", "", "1", False, id="primary-off"),
        pytest.param("mtp", "runtime", None, " yes ", True, id="legacy-on"),
        pytest.param("dflash", "nvcc", None, " off ", False, id="legacy-off"),
    ],
)
def test_sm70_flashqla_prefill_route(
    monkeypatch,
    request,
    tmp_path,
    local_gdn_model,
    method,
    toolkit,
    primary,
    legacy,
    original,
):
    # Substitute TileLang's CUDA home and the GPU kernels, leaving metadata,
    # GDN profiling warmup, and actual prefill dispatch on the real code path.
    cuda_home = tmp_path / "cuda"
    if toolkit != "missing":
        (cuda_home / "lib64").mkdir(parents=True)
    if toolkit == "nvcc":
        nvcc = cuda_home / "bin" / "nvcc"
        nvcc.parent.mkdir()
        nvcc.touch()
        nvcc.chmod(0o755)
    monkeypatch.setitem(
        sys.modules,
        "tilelang.env",
        SimpleNamespace(CUDA_HOME=str(cuda_home) if toolkit != "missing" else ""),
    )
    if cached_default := getattr(
        gdn_attn, "_sm70_flashqla_default_original_prefill", None
    ):
        cached_default.cache_clear()
        request.addfinalizer(cached_default.cache_clear)
    for name, value in (
        ("VLLM_SM70_FLASHQLA_ORIGINAL_PREFILL", primary),
        ("FLASH_QLA_SM70_USE_ORIGINAL_TILELANG", legacy),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    monkeypatch.setenv("VLLM_SM70_FLASHQLA_DIRECT_OUTPUT", "1")
    monkeypatch.setenv("VLLM_SM70_FLASHQLA_INDEXED_PREFILL", "0")
    monkeypatch.setattr(qwen_gdn, "_SM70_GDN_PREFILL_WARMUP_KEYS", set())
    monkeypatch.setattr(qwen_gdn, "_sm70_profile_trace_enabled", lambda: False)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)

    def fake_post_conv(**kwargs):
        tokens = kwargs["a"].shape[0]
        qkv = torch.ones((1, tokens, 1, 128), dtype=torch.float16)
        gate = torch.zeros((1, tokens, 1), dtype=torch.float32)
        return qkv, qkv, qkv, gate, gate

    monkeypatch.setattr(qwen_gdn, "causal_conv1d_fn", lambda x, *_a, **_kw: x)
    monkeypatch.setattr(qwen_gdn, "fused_post_conv_prep", fake_post_conv)
    monkeypatch.setattr(
        qwen_gdn,
        "fused_sigmoid_gating_delta_rule_update_mixed_qkv_out",
        lambda **_: None,
    )
    calls = []

    def fake_original(**kwargs):
        calls.append(("tilelang", False, kwargs["chunk_indices"] is not None))
        return None, None, kwargs["v"], None, kwargs["initial_state"] + 1

    def fake_vlk(**kwargs):
        calls.append(("vlk", kwargs["gate_is_exp"], False))
        return kwargs["v"], kwargs["initial_state"] + 1

    chunk_module = "flash_qla.ops.gated_delta_rule.chunk"
    monkeypatch.setitem(
        sys.modules,
        chunk_module,
        SimpleNamespace(chunk_gated_delta_rule_fwd_sm70_tilelang=fake_original),
    )
    monkeypatch.setitem(
        sys.modules,
        f"{chunk_module}.sm70",
        SimpleNamespace(chunk_gated_delta_rule_fwd_sm70_vlk_varlen=fake_vlk),
    )
    builder = _create_gdn_builder(
        local_gdn_model, num_speculative_tokens=4, speculative_method=method
    )
    builder.gdn_prefill_backend = "flashqla_sm70"
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[5], query_lens=[5]), BLOCK_SIZE, DEVICE
    )
    common.block_table_tensor.fill_(1)
    draft_counts = torch.tensor([-1], dtype=torch.int32)
    metadata = builder.build(
        common_prefix_len=0,
        common_attn_metadata=common,
        num_decode_draft_tokens_cpu=draft_counts,
        num_accepted_tokens=torch.ones(1, dtype=torch.int32),
        common_gdn_metadata=compute_common_gdn_attn_metadata(
            num_decode_draft_tokens_cpu=draft_counts,
            query_start_loc=common.query_start_loc,
            query_start_loc_cpu=common.query_start_loc_cpu,
            num_spec_state_tokens=builder.num_spec_state_tokens,
            legacy_mixed_decode_routing=False,
        ),
    )

    layer = qwen_gdn.QwenGatedDeltaNetAttention.__new__(
        qwen_gdn.QwenGatedDeltaNetAttention
    )
    torch.nn.Module.__init__(layer)
    layer._prefill_kernels_warmed_up = False
    layer.prefix = "linear_attn"
    layer.gdn_prefill_backend = "flashqla_sm70"
    layer.num_k_heads = layer.num_v_heads = layer.tp_size = 1
    layer.head_k_dim = layer.head_v_dim = 128
    layer.A_log = layer.dt_bias = torch.zeros(1)
    layer.activation = "silu"
    layer.conv1d = torch.nn.Conv1d(384, 384, 2, groups=384, bias=False)
    layer.get_state_dtype = lambda: (torch.float16, torch.float32)
    layer._can_use_flashqla_decode = lambda *_a, **_kw: False
    layer._can_use_dflash2_packed_gdn_verify = lambda **_kw: False
    layer._replay_reads_strided_qkv = lambda _qkv: False
    layer.spec_state_replay = False
    layer.enable_sm70_fused_sigmoid_mixed_qkv = True
    layer.enable_packed_recurrent_decode = True
    layer.enable_sm70_legacy_prefill_prep = False
    chunk_op = qwen_gdn.ChunkGatedDeltaRule.__new__(qwen_gdn.ChunkGatedDeltaRule)
    torch.nn.Module.__init__(chunk_op)
    chunk_op._use_v2_model_runner = builder.vllm_config.use_v2_model_runner
    chunk_op._sm70_gdn_prefill_roofline = False
    chunk_op._forward_method = chunk_op.forward_flashqla_sm70
    layer.chunk_gated_delta_rule = chunk_op

    context = SimpleNamespace(attn_metadata=None)
    monkeypatch.setattr(qwen_gdn, "get_forward_context", lambda: context)
    mixed_qkv = torch.zeros((5, 384), dtype=torch.float16)
    gate = torch.zeros((5, 1), dtype=torch.float16)
    out = torch.zeros((5, 1, 128), dtype=torch.float16)
    kv_cache = (torch.zeros(2, 1, 384), torch.zeros(2, 1, 128, 128))
    layer._forward_core(mixed_qkv, gate, gate, out, kv_cache)
    context.attn_metadata = {layer.prefix: metadata}
    layer._forward_core(mixed_qkv, gate, gate, out, kv_cache)

    if original:
        assert calls == [("tilelang", False, False), ("tilelang", False, True)]
    else:
        assert calls == [("vlk", False, False), ("vlk", True, False)]
    assert (metadata.chunk_offsets is not None) is original
    assert torch.all(out == 1)
    assert torch.all(kv_cache[1][metadata.non_spec_state_indices_tensor] == 1)


@pytest.mark.parametrize(
    ("cache_mode", "indexed", "with_spec", "batch_kind"),
    [
        *(
            ("none", indexed, with_spec, "prefill")
            for indexed, with_spec in product((False, True), repeat=2)
        ),
        ("align", True, True, "prefill"),
        ("none", True, True, "default_decode"),
        ("none", True, True, "chunk_decode"),
        ("none", True, True, "prefill_and_decode"),
    ],
)
@pytest.mark.usefixtures("native_gdn_workspace")
def test_native_gdn_prefill_mrv2_mixed_batch(
    monkeypatch,
    local_gdn_model,
    cache_mode,
    indexed,
    with_spec,
    batch_kind,
):
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    routing_env = "VLLM_SM70_MTP_LEGACY_GDN_MIXED_DECODE_ROUTING"
    if batch_kind in ("default_decode", "prefill_and_decode"):
        monkeypatch.delenv(routing_env, raising=False)
    else:
        monkeypatch.setenv(routing_env, "0")
    monkeypatch.setenv("VLLM_SM70_FLASHQLA_ORIGINAL_PREFILL", "1")
    monkeypatch.delenv("VLLM_SM70_GDN_NATIVE_PREFILL", raising=False)
    monkeypatch.setenv("VLLM_SM70_FLASHQLA_INDEXED_PREFILL", str(int(indexed)))
    monkeypatch.setenv("VLLM_SM70_FLASHQLA_DIRECT_OUTPUT", "1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        qwen_gdn.flashnext_prefill_ops, "has_sm70_flashnext_prefill_ops", lambda: True
    )
    monkeypatch.setattr(qwen_gdn, "_sm70_profile_trace_enabled", lambda: False)
    monkeypatch.setitem(
        sys.modules,
        "flash_qla.utils",
        SimpleNamespace(prepare_chunk_indices=lambda *_args: None),
    )

    def unexpected_tilelang(**kwargs):
        raise AssertionError("eligible prefill did not use the native kernel")

    monkeypatch.setitem(
        sys.modules,
        "flash_qla.ops.gated_delta_rule.chunk",
        SimpleNamespace(chunk_gated_delta_rule_fwd_sm70_tilelang=unexpected_tilelang),
    )
    calls = []

    def fake_native(*args):
        calls.append(args)
        args[13].fill_(1)
        if args[18]:
            args[8][args[11].long()] = 1
        else:
            args[14].fill_(1)

    monkeypatch.setattr(
        torch.ops.vllm_sm70_fn_prefill,
        "gdn_chunk_fwd_fused_sm70",
        fake_native,
        raising=False,
    )
    builder = _create_gdn_builder(
        local_gdn_model,
        num_speculative_tokens=4,
        speculative_method="mtp",
        mamba_cache_mode=cache_mode,
    )
    builder.gdn_prefill_backend = "flashqla_sm70"
    if batch_kind == "prefill":
        lengths = [220, *range(1, 9)]
        seq_lens = [220, *([16] * 8)]
        prefilling = [True] * 9
        expected_cu = [0, 220, 221, 223, 226, 230, 235, 241, 248, 256]
    elif batch_kind == "prefill_and_decode":
        lengths, seq_lens, prefilling = [1, 2], [65, 2], [False, True]
        expected_cu = [0, 1, 3]
    else:
        lengths, seq_lens, prefilling = [1], [65], [False]
        expected_cu = [0, 1]
    if with_spec:
        lengths.append(4)
        seq_lens.append(16)
        prefilling.append(False)
    rows = len(lengths)
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=seq_lens, query_lens=lengths), BLOCK_SIZE, DEVICE
    ).replace(
        is_prefilling=torch.tensor(prefilling, dtype=torch.bool),
        block_table_tensor=torch.arange(rows, dtype=torch.int32)
        .unsqueeze(1)
        .expand(-1, 20),
    )
    kwargs = {}
    if with_spec:
        drafts = torch.tensor([-1] * (rows - 1) + [3], dtype=torch.int32)
        kwargs = {
            "num_decode_draft_tokens_cpu": drafts,
            "num_accepted_tokens": torch.ones(rows, dtype=torch.int32),
            "common_gdn_metadata": compute_common_gdn_attn_metadata(
                num_decode_draft_tokens_cpu=drafts,
                query_start_loc=common.query_start_loc,
                query_start_loc_cpu=common.query_start_loc_cpu,
                num_spec_state_tokens=builder.num_spec_state_tokens,
                legacy_mixed_decode_routing=(
                    qwen_gdn.envs.VLLM_SM70_MTP_LEGACY_GDN_MIXED_DECODE_ROUTING
                ),
            ),
        }
    metadata = builder.build(common_prefix_len=0, common_attn_metadata=common, **kwargs)
    if batch_kind == "prefill_and_decode":
        assert (metadata.num_decodes, metadata.num_prefills) == (1, 1)
    assert metadata.non_spec_query_start_loc.tolist() == expected_cu
    expect_native = batch_kind != "default_decode"
    assert (metadata.chunk_offsets is not None) is expect_native

    def fake_post_conv(**kwargs):
        tokens = kwargs["a"].shape[0]
        q = torch.ones((tokens, 4, 128), dtype=torch.float16)
        v = torch.ones((tokens, 12, 128), dtype=torch.float16)
        gate = torch.zeros((tokens, 12), dtype=torch.float32)
        return q, q, v, gate, gate

    monkeypatch.setattr(qwen_gdn, "causal_conv1d_fn", lambda x, *_a, **_kw: x)
    monkeypatch.setattr(qwen_gdn, "causal_conv1d_update", lambda x, *_a, **_kw: x)
    monkeypatch.setattr(qwen_gdn, "fused_post_conv_prep", fake_post_conv)
    monkeypatch.setattr(
        qwen_gdn,
        "fused_sigmoid_gating_delta_rule_update",
        lambda **kwargs: (
            torch.full_like(kwargs["v"], 3 if "num_accepted_tokens" in kwargs else 2),
            kwargs["initial_state"],
        ),
    )
    layer = qwen_gdn.QwenGatedDeltaNetAttention.__new__(
        qwen_gdn.QwenGatedDeltaNetAttention
    )
    torch.nn.Module.__init__(layer)
    layer.prefix = "linear_attn"
    layer.gdn_prefill_backend = "flashqla_sm70"
    layer.num_k_heads, layer.num_v_heads, layer.tp_size = 4, 12, 1
    layer.key_dim, layer.value_dim = 512, 1536
    layer.head_k_dim = layer.head_v_dim = 128
    layer.A_log = layer.dt_bias = torch.zeros(12)
    layer.activation = "silu"
    layer.conv1d = torch.nn.Conv1d(2560, 2560, 2, groups=2560, bias=False)
    layer._can_use_flashqla_decode = lambda *_a, **_kw: False
    layer._can_use_dflash2_packed_gdn_verify = lambda **_kw: False
    layer._replay_reads_strided_qkv = lambda _qkv: False
    layer.spec_state_replay = False
    layer.enable_sm70_fused_sigmoid_mixed_qkv = True
    layer.enable_packed_recurrent_decode = True
    layer.enable_sm70_legacy_prefill_prep = False
    layer.enable_sm70_dflash2_fused_qkv_pack = False
    chunk_op = qwen_gdn.ChunkGatedDeltaRule.__new__(qwen_gdn.ChunkGatedDeltaRule)
    torch.nn.Module.__init__(chunk_op)
    chunk_op._use_v2_model_runner = builder.vllm_config.use_v2_model_runner
    chunk_op._sm70_gdn_prefill_roofline = False
    chunk_op._forward_method = chunk_op.forward_flashqla_sm70
    layer.chunk_gated_delta_rule = chunk_op
    monkeypatch.setattr(
        qwen_gdn,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={layer.prefix: metadata}),
    )
    tokens = sum(lengths)
    out = torch.zeros((tokens, 12, 128), dtype=torch.float16)
    kv_cache = (torch.zeros(rows, 1, 2560), torch.zeros(rows, 12, 128, 128))
    layer._forward_core(
        torch.zeros(tokens, 2560, dtype=torch.float16),
        torch.zeros(tokens, 12, dtype=torch.float16),
        torch.zeros(tokens, 12, dtype=torch.float16),
        out,
        kv_cache,
    )
    assert len(calls) == int(expect_native)
    non_spec_tokens = expected_cu[-1]
    if expect_native:
        assert calls[0][0].shape == (1, non_spec_tokens, 4, 128)
        assert torch.equal(calls[0][9], metadata.non_spec_query_start_loc)
        assert torch.equal(calls[0][10], metadata.chunk_indices)
        assert calls[0][18] is indexed
        if batch_kind == "prefill_and_decode":
            assert calls[0][12].tolist() == [True, False]
        assert torch.all(out[:non_spec_tokens] == 1)
        assert torch.all(kv_cache[1][metadata.non_spec_state_indices_tensor] == 1)
    else:
        assert torch.all(out[:non_spec_tokens] == 2)
    if with_spec:
        assert torch.all(out[non_spec_tokens:] == 3)


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("1", "native"),
        ("beta_fp16", "native"),
        ("qwen4", "native"),
        ("qwen4_wide", "wide"),
        ("qwen4_wide_disabled", "native"),
        ("qwen4_wide_tp2", "native"),
        ("qwen4_wrong_k_tp2", "tilelang"),
        ("disabled", "tilelang"),
        ("v1", "tilelang"),
        ("q_shape", "tilelang"),
        ("k_shape", "tilelang"),
        ("v_shape", "tilelang"),
        ("gate_dtype", "tilelang"),
        ("beta_dtype", "tilelang"),
        ("state_dtype", "tilelang"),
        ("capture", "tilelang"),
        ("missing_extension", "tilelang"),
        ("vlk", "vlk"),
        ("no_chunk_indices", "native"),
    ],
)
@pytest.mark.usefixtures("native_gdn_workspace")
def test_native_gdn_prefill_dispatch(monkeypatch, case, expected):
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0" if case == "v1" else "1")
    if case == "disabled":
        monkeypatch.setenv("VLLM_SM70_GDN_NATIVE_PREFILL", "0")
    else:
        monkeypatch.delenv("VLLM_SM70_GDN_NATIVE_PREFILL", raising=False)
    monkeypatch.setattr(
        qwen_gdn, "_sm70_flashqla_original_prefill_enabled", lambda: case != "vlk"
    )
    monkeypatch.setattr(
        qwen_gdn, "_resolve_gdn_prefill_backend", lambda _: ("flashqla_sm70",) * 2
    )
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: case == "capture"
    )
    monkeypatch.setattr(
        qwen_gdn.flashnext_prefill_ops,
        "has_sm70_flashnext_prefill_ops",
        lambda: case != "missing_extension",
    )
    calls: list[tuple[str, Any]] = []
    tokens = {"1": 1, "qwen4": 3344}.get(case, 256)
    if case.endswith("tp2"):
        num_v_heads = 16
    elif case.startswith("qwen4"):
        num_v_heads = 8
    else:
        num_v_heads = 11 if case == "v_shape" else 12
    wide_case = case.startswith("qwen4_wide")
    batch = 2 if wide_case else 1
    chunks = (tokens + 63) // 64
    indices = torch.tensor(
        [[req, i] for req in range(batch) for i in range(chunks // batch)],
        dtype=torch.int32,
    )
    monkeypatch.setitem(
        sys.modules,
        "flash_qla.utils",
        SimpleNamespace(prepare_chunk_indices=lambda cu, size: indices),
    )

    def fake_tilelang(**kwargs):
        calls.append(("tilelang", kwargs))
        return None, None, kwargs["v"], None, kwargs["initial_state"]

    def fake_vlk(**kwargs):
        calls.append(("vlk", kwargs))
        return kwargs["v"], kwargs["initial_state"]

    monkeypatch.setitem(
        sys.modules,
        "flash_qla.ops.gated_delta_rule.chunk",
        SimpleNamespace(chunk_gated_delta_rule_fwd_sm70_tilelang=fake_tilelang),
    )
    monkeypatch.setitem(
        sys.modules,
        "flash_qla.ops.gated_delta_rule.chunk.sm70",
        SimpleNamespace(chunk_gated_delta_rule_fwd_sm70_vlk_varlen=fake_vlk),
    )

    def fake_native(*args):
        calls.append(("native", args))
        args[13].fill_(1)
        args[14].fill_(2)

    def fake_wide(*args):
        calls.append(("wide", args))
        args[13].fill_(1)
        args[14].fill_(2)

    monkeypatch.setattr(
        torch.ops,
        "vllm_sm70_fn_prefill",
        SimpleNamespace(
            gdn_chunk_fwd_fused_sm70=fake_native,
            gdn_chunk_fwd_fused_wide_sm70=fake_wide,
        ),
        raising=False,
    )
    num_k_heads = 8 if case == "qwen4_wide_tp2" else 4
    q = torch.zeros(
        (1, tokens, 3 if case == "q_shape" else num_k_heads, 128), dtype=torch.float16
    )
    k = torch.zeros(
        (1, tokens, 3 if case == "k_shape" else num_k_heads, 128), dtype=torch.float16
    )
    v = torch.zeros((1, tokens, num_v_heads, 128), dtype=torch.float16)
    operand_heads = 12 if case == "v_shape" else num_v_heads
    g = torch.zeros(
        (1, tokens, operand_heads),
        dtype=torch.float16 if case == "gate_dtype" else torch.float32,
    )
    beta_dtype = (
        torch.bfloat16
        if case == "beta_dtype"
        else torch.float16
        if case == "beta_fp16"
        else torch.float32
    )
    beta = torch.zeros((1, tokens, operand_heads), dtype=beta_dtype)
    state = torch.zeros(
        (batch, operand_heads, 128, 128),
        dtype=torch.float16 if case == "state_dtype" else torch.float32,
    )
    cu = torch.arange(batch + 1, dtype=torch.int32) * (tokens // batch)
    offsets = torch.arange(batch + 1, dtype=torch.int32) * (chunks // batch)
    with set_current_vllm_config(VllmConfig()):
        op = qwen_gdn.ChunkGatedDeltaRule()
    op._sm70_gdn_prefill_roofline = case in ("qwen4_wide", "qwen4_wide_tp2")
    out, final_state = op(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=state,
        output_final_state=True,
        cu_seqlens=cu,
        chunk_indices=None if case == "no_chunk_indices" else indices,
        chunk_offsets=offsets,
        use_qk_l2norm_in_kernel=False,
    )
    assert len(calls) == 1 and calls[0][0] == expected
    if expected in ("native", "wide"):
        native_args = calls[0][1]
        assert (
            native_args[3].shape == native_args[4].shape == (1, tokens, num_v_heads, 64)
        )
        assert native_args[5].shape == (1, tokens, num_v_heads)
        assert torch.equal(native_args[10], indices)
        assert out.shape == v.shape and final_state.shape == state.shape
        assert torch.all(out == 1) and torch.all(final_state == 2)
    elif expected == "tilelang":
        assert calls[0][1]["chunk_offsets"] is offsets
        assert out is v and final_state is state
    else:
        assert out is v and final_state is state


def _assert_gdn_metadata_equal(
    actual: GDNAttentionMetadata,
    expected: GDNAttentionMetadata,
) -> None:
    scalar_fields = (
        "num_prefills",
        "num_prefill_tokens",
        "num_decodes",
        "num_decode_tokens",
        "num_spec_decodes",
        "num_spec_decode_tokens",
        "num_actual_tokens",
    )
    for field in scalar_fields:
        assert getattr(actual, field) == getattr(expected, field), field

    tensor_fields = (
        "has_initial_state",
        "spec_query_start_loc",
        "non_spec_query_start_loc",
        "spec_state_indices_tensor",
        "non_spec_state_indices_tensor",
        "spec_sequence_masks",
        "spec_token_indx",
        "non_spec_token_indx",
        "num_accepted_tokens",
        "spec_state_slot_selectors",
        "chunk_indices",
        "chunk_offsets",
        "batch_ptr",
        "token_chunk_offset_ptr",
    )
    for field in tensor_fields:
        actual_tensor = getattr(actual, field)
        expected_tensor = getattr(expected, field)
        assert (actual_tensor is None) == (expected_tensor is None), field
        if actual_tensor is not None:
            assert torch.equal(actual_tensor, expected_tensor), field


def _effective_spec_initial_state_slots(
    meta: GDNAttentionMetadata,
) -> list[int]:
    assert meta.spec_state_indices_tensor is not None
    assert meta.num_accepted_tokens is not None
    state_indices = meta.spec_state_indices_tensor
    selectors = (
        meta.spec_state_slot_selectors
        if meta.spec_state_slot_selectors is not None
        else meta.num_accepted_tokens
    )
    accepted_offsets = selectors.to(torch.long) - 1
    rows = torch.arange(state_indices.shape[0], dtype=torch.long, device=DEVICE)
    return state_indices[rows, accepted_offsets].tolist()


@pytest.mark.parametrize(
    "test_case", GDN_BUILD_TEST_CASES.values(), ids=GDN_BUILD_TEST_CASES.keys()
)
def test_gdn_build_classification(
    test_case: GDNBuildTestCase,
    local_gdn_model: str,
):
    """Test that GDN metadata builder classifies requests correctly."""
    builder = _create_gdn_builder(local_gdn_model, test_case.num_speculative_tokens)
    batch = BatchSpec(seq_lens=test_case.seq_lens, query_lens=test_case.query_lens)
    meta = _build(builder, batch, test_case.num_decode_draft_tokens)

    assert meta.num_decodes == test_case.expected_num_decodes
    assert meta.num_prefills == test_case.expected_num_prefills
    assert meta.num_prefill_tokens == test_case.expected_num_prefill_tokens
    assert meta.num_spec_decodes == test_case.expected_num_spec_decodes


@pytest.mark.parametrize("use_full_cuda_graph", [False, True])
@pytest.mark.parametrize(
    (
        "num_speculative_tokens",
        "query_len",
        "seq_len",
        "is_prefilling",
        "expected_prefills",
        "expected_initial_state",
    ),
    [
        pytest.param(7, 1, 1, True, 1, [False], id="fresh-singleton"),
        pytest.param(7, 1, 17, True, 1, [True], id="cached-singleton-extension"),
        pytest.param(7, 1, 17, False, 0, None, id="regular-decode"),
        pytest.param(7, 2, 2, True, 1, [False], id="two-token-prefill"),
        pytest.param(7, 17, 17, True, 1, [False], id="longer-prefill"),
        pytest.param(7, 1, 1, None, 0, None, id="legacy-metadata"),
        pytest.param(0, 1, 1, True, 0, None, id="non-speculative-unchanged"),
    ],
)
def test_singleton_prefill_state_initialization(
    local_gdn_model: str,
    use_full_cuda_graph: bool,
    num_speculative_tokens: int,
    query_len: int,
    seq_len: int,
    is_prefilling: bool | None,
    expected_prefills: int,
    expected_initial_state: list[bool] | None,
):
    builder = _create_gdn_builder(
        local_gdn_model,
        num_speculative_tokens=num_speculative_tokens,
        use_full_cuda_graph=use_full_cuda_graph,
        max_cudagraph_capture_size=8,
    )
    meta = _build(
        builder,
        BatchSpec(seq_lens=[seq_len], query_lens=[query_len]),
        num_decode_draft_tokens=[-1] if num_speculative_tokens else None,
        is_prefilling=None if is_prefilling is None else [is_prefilling],
    )

    assert meta.num_spec_decodes == 0
    assert meta.num_prefills == expected_prefills
    assert meta.num_decodes == 1 - expected_prefills
    assert meta.num_prefill_tokens == query_len * expected_prefills
    if expected_initial_state is None:
        assert meta.has_initial_state is None
    else:
        assert meta.has_initial_state is not None
        assert meta.has_initial_state.tolist() == expected_initial_state


@pytest.mark.parametrize("poison", [10.0, float("nan")], ids=["recycled", "nan"])
def test_singleton_prefill_masks_recycled_conv_state(local_gdn_model: str, poison):
    from vllm.model_executor.layers.mamba.ops.cpu.causal_conv1d import (
        causal_conv1d_torch,
    )

    builder = _create_gdn_builder(local_gdn_model, num_speculative_tokens=7)
    meta = _build(
        builder,
        BatchSpec(seq_lens=[1], query_lens=[1]),
        num_decode_draft_tokens=[-1],
        is_prefilling=[True],
    )
    assert meta.num_prefills == 1
    assert meta.has_initial_state is not None
    assert meta.non_spec_query_start_loc is not None
    assert meta.non_spec_state_indices_tensor is not None
    states = torch.full((1, 1, 3), poison, dtype=torch.float32, device=DEVICE)
    output = causal_conv1d_torch(
        x=torch.ones((1, 1), dtype=torch.float32, device=DEVICE),
        weight=torch.ones((1, 4), dtype=torch.float32, device=DEVICE),
        bias=None,
        conv_states=states,
        query_start_loc=meta.non_spec_query_start_loc,
        cache_indices=torch.zeros_like(meta.non_spec_state_indices_tensor),
        has_initial_state=meta.has_initial_state,
        activation=None,
    )
    torch.testing.assert_close(output, torch.ones_like(output), rtol=0, atol=0)
    torch.testing.assert_close(
        states,
        torch.tensor([[[0.0, 0.0, 1.0]]], device=DEVICE),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(
    "test_case",
    [
        case
        for case in GDN_BUILD_TEST_CASES.values()
        if case.num_decode_draft_tokens is not None
    ],
    ids=[
        name
        for name, case in GDN_BUILD_TEST_CASES.items()
        if case.num_decode_draft_tokens is not None
    ],
)
def test_common_gdn_metadata_matches_per_group_builder(
    test_case: GDNBuildTestCase,
    local_gdn_model: str,
):
    generic_builder = _create_gdn_builder(
        local_gdn_model, test_case.num_speculative_tokens
    )
    common_builder = _create_gdn_builder(
        local_gdn_model, test_case.num_speculative_tokens
    )
    batch = BatchSpec(
        seq_lens=test_case.seq_lens,
        query_lens=test_case.query_lens,
    )

    torch.manual_seed(0)
    expected = _build(
        generic_builder,
        batch,
        test_case.num_decode_draft_tokens,
    )
    torch.manual_seed(0)
    actual = _build(
        common_builder,
        batch,
        test_case.num_decode_draft_tokens,
        use_common_metadata=True,
    )

    _assert_gdn_metadata_equal(actual, expected)


def test_mixed_decode_stays_decode_fastpath(local_gdn_model):
    """A non-spec query_len=1 row should stay on the decode fastpath even
    when another row is doing speculative verification."""
    builder = _create_gdn_builder(local_gdn_model, num_speculative_tokens=2)
    batch = BatchSpec(seq_lens=[65, 20], query_lens=[1, 3])
    meta = _build(builder, batch, num_decode_draft_tokens=[-1, 2])

    assert meta.num_decodes == 1
    assert meta.num_prefills == 0
    assert meta.has_initial_state is None


def test_full_cuda_graph_decode_padding_uses_pad_slot(local_gdn_model):
    builder = _create_gdn_builder(local_gdn_model, use_full_cuda_graph=True)
    batch = BatchSpec(seq_lens=[10, 11, 0, 0], query_lens=[1, 1, 0, 0])
    common = create_common_attn_metadata(
        batch,
        BLOCK_SIZE,
        DEVICE,
        arange_block_indices=True,
    )
    block_table_tensor = common.block_table_tensor.clone()
    block_table_tensor[2:, :] = 0
    common = common.replace(
        block_table_tensor=block_table_tensor,
        num_actual_tokens=4,
    )

    meta = builder.build(common_prefix_len=0, common_attn_metadata=common)

    assert meta.num_decodes == 4
    assert meta.num_decode_tokens == 4
    assert meta.non_spec_state_indices_tensor is not None
    assert meta.non_spec_state_indices_tensor.tolist() == [
        0,
        1,
        PAD_SLOT_ID,
        PAD_SLOT_ID,
    ]
    assert meta.non_spec_query_start_loc is not None
    assert meta.non_spec_query_start_loc.tolist() == [0, 1, 2, 2, 2]


def test_full_cuda_graph_spec_replay_tail_uses_pad_slot(local_gdn_model):
    builder = _create_gdn_builder(
        local_gdn_model,
        num_speculative_tokens=2,
        use_full_cuda_graph=True,
    )
    batch = BatchSpec(seq_lens=[4097], query_lens=[3])
    common = create_common_attn_metadata(batch, BLOCK_SIZE, DEVICE)
    common = common.replace(
        block_table_tensor=torch.tensor(
            [[10, 11, 12, 13, 14]],
            dtype=torch.int32,
            device=DEVICE,
        ),
        num_actual_tokens=4,
    )

    meta = builder.build(
        common_prefix_len=0,
        common_attn_metadata=common,
        num_accepted_tokens=torch.tensor([3], dtype=torch.int32, device=DEVICE),
        num_decode_draft_tokens_cpu=torch.tensor([2], dtype=torch.int32, device="cpu"),
    )

    assert meta.num_spec_decodes == 1
    assert meta.spec_state_indices_tensor is not None
    assert meta.spec_state_indices_tensor.tolist() == [
        [10, 11, 12],
        [PAD_SLOT_ID] * 3,
        [PAD_SLOT_ID] * 3,
        [PAD_SLOT_ID] * 3,
    ]


def test_common_gdn_metadata_matches_full_graph_padding(local_gdn_model):
    generic_builder = _create_gdn_builder(
        local_gdn_model,
        num_speculative_tokens=2,
        use_full_cuda_graph=True,
    )
    common_builder = _create_gdn_builder(
        local_gdn_model,
        num_speculative_tokens=2,
        use_full_cuda_graph=True,
    )
    batch = BatchSpec(seq_lens=[4097], query_lens=[3])
    common = create_common_attn_metadata(batch, BLOCK_SIZE, DEVICE).replace(
        block_table_tensor=torch.tensor(
            [[10, 11, 12, 13, 14]],
            dtype=torch.int32,
            device=DEVICE,
        ),
        num_actual_tokens=4,
    )
    num_accepted_tokens = torch.tensor([3], dtype=torch.int32, device=DEVICE)
    num_decode_draft_tokens_cpu = torch.tensor([2], dtype=torch.int32, device="cpu")

    expected = generic_builder.build(
        common_prefix_len=0,
        common_attn_metadata=common,
        num_accepted_tokens=num_accepted_tokens,
        num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
    )
    common_metadata = compute_common_gdn_attn_metadata(
        num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
        query_start_loc=common.query_start_loc,
        query_start_loc_cpu=common.query_start_loc_cpu,
        num_spec_state_tokens=common_builder.num_spec_state_tokens,
        legacy_mixed_decode_routing=(
            qwen_gdn.envs.VLLM_SM70_MTP_LEGACY_GDN_MIXED_DECODE_ROUTING
        ),
    )
    assert common_metadata is not None
    actual = common_builder.build(
        common_prefix_len=0,
        common_attn_metadata=common,
        num_accepted_tokens=num_accepted_tokens,
        num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
        common_gdn_metadata=common_metadata,
    )

    _assert_gdn_metadata_equal(actual, expected)


@pytest.mark.parametrize("num_spec", [1, 2, 3, 4])
@pytest.mark.parametrize("mixed", [False, True])
def test_mtp_shared_gdn_metadata_matches_legacy(local_gdn_model, num_spec, mixed):
    """Shared native-MTP batch metadata matches per-group builds at any depth."""
    if mixed:
        seq_lens = [17, 32, 17]
        query_lens = [num_spec + 1, 1, num_spec + 1]
        drafts = [num_spec, -1, num_spec]
        graph_tokens = 16
    else:
        seq_lens, query_lens, drafts, graph_tokens = [17], [num_spec + 1], [num_spec], 8
    builders = [
        _create_gdn_builder(
            local_gdn_model,
            num_speculative_tokens=num_spec,
            use_full_cuda_graph=True,
            mamba_cache_mode="align",
            max_cudagraph_capture_size=16,
            speculative_method="mtp",
        )
        for _ in range(2)
    ]
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=seq_lens, query_lens=query_lens), BLOCK_SIZE, DEVICE
    ).replace(
        block_table_tensor=torch.arange(
            len(seq_lens) * 6, dtype=torch.int32, device=DEVICE
        ).reshape(len(seq_lens), 6),
        num_actual_tokens=graph_tokens,
    )
    draft_cpu = torch.tensor(drafts, dtype=torch.int32)
    accepted = torch.ones(len(drafts), dtype=torch.int32, device=DEVICE)
    expected = builders[0].build(
        common_prefix_len=0,
        common_attn_metadata=common,
        num_accepted_tokens=accepted,
        num_decode_draft_tokens_cpu=draft_cpu,
    )
    common_metadata = compute_common_gdn_attn_metadata(
        num_decode_draft_tokens_cpu=draft_cpu,
        query_start_loc=common.query_start_loc,
        query_start_loc_cpu=common.query_start_loc_cpu,
        num_spec_state_tokens=num_spec,
        legacy_mixed_decode_routing=(
            qwen_gdn.envs.VLLM_SM70_MTP_LEGACY_GDN_MIXED_DECODE_ROUTING
        ),
    )
    assert common_metadata is not None
    actual = builders[1].build(
        common_prefix_len=0,
        common_attn_metadata=common,
        num_accepted_tokens=accepted,
        num_decode_draft_tokens_cpu=draft_cpu,
        common_gdn_metadata=common_metadata,
    )
    _assert_gdn_metadata_equal(actual, expected)


def test_prepared_dflash2_metadata_belongs_to_exact_builder(local_gdn_model):
    builder = _create_gdn_builder(
        local_gdn_model,
        num_speculative_tokens=2,
        use_full_cuda_graph=True,
    )
    batch = BatchSpec(seq_lens=[4097], query_lens=[3])
    common = create_common_attn_metadata(batch, BLOCK_SIZE, DEVICE).replace(
        block_table_tensor=torch.tensor(
            [[10, 11, 12, 13]], dtype=torch.int32, device=DEVICE
        ),
        num_actual_tokens=4,
    )
    num_accepted_tokens = torch.tensor([2], dtype=torch.int32, device=DEVICE)
    num_decode_draft_tokens_cpu = torch.tensor([2], dtype=torch.int32, device="cpu")
    common_metadata = compute_common_gdn_attn_metadata(
        num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
        query_start_loc=common.query_start_loc,
        query_start_loc_cpu=common.query_start_loc_cpu,
        num_spec_state_tokens=builder.num_spec_state_tokens,
        legacy_mixed_decode_routing=False,
    )
    assert common_metadata is not None
    prepared = builder.build(
        common_prefix_len=0,
        common_attn_metadata=common,
        num_accepted_tokens=num_accepted_tokens,
        num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
        common_gdn_metadata=common_metadata,
    )

    actual = builder.build(
        common_prefix_len=0,
        common_attn_metadata=common,
        num_accepted_tokens=num_accepted_tokens,
        num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
        common_gdn_metadata=common_metadata,
        prepared_dflash2_metadata=prepared,
    )
    assert actual is prepared
    cached_contract = prepared._prepared_spec_metadata_tensors
    assert cached_contract is not None

    replayed = builder.build(
        common_prefix_len=0,
        common_attn_metadata=common,
        num_accepted_tokens=num_accepted_tokens,
        num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
        common_gdn_metadata=common_metadata,
        prepared_dflash2_metadata=prepared,
    )
    assert replayed is prepared
    assert prepared._prepared_spec_metadata_tensors is cached_contract

    other_builder = _create_gdn_builder(
        local_gdn_model,
        num_speculative_tokens=2,
        use_full_cuda_graph=True,
    )
    with pytest.raises(ValueError, match="does not belong"):
        other_builder.build(
            common_prefix_len=0,
            common_attn_metadata=common,
            num_accepted_tokens=num_accepted_tokens,
            num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
            common_gdn_metadata=common_metadata,
            prepared_dflash2_metadata=prepared,
        )


def test_dflash2_fused_gdn_group_metadata_replay(
    monkeypatch,
    local_gdn_model,
):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the fused GDN metadata kernel")
    device = torch.device("cuda")
    if torch.cuda.get_device_capability(device) != (7, 0):
        pytest.skip("the fused GDN metadata kernel is SM70-only")

    # The accepted DFlash2 verifier keeps the legacy spec-core operator off.
    # Fused metadata must therefore own its graph-stable buffers independently.
    monkeypatch.setenv("VLLM_SM70_QWEN_GDN_SPEC_CORE_OP", "0")
    monkeypatch.setenv("VLLM_SM70_DFLASH2_FUSED_GDN_METADATA", "1")
    monkeypatch.setenv("VLLM_SM70_DFLASH2_GDN_METADATA_SHADOW", "1")
    qwen_gdn.envs.disable_envs_cache()

    builders = [
        _create_gdn_builder(
            local_gdn_model,
            num_speculative_tokens=7,
            use_full_cuda_graph=True,
            max_cudagraph_capture_size=16,
            device=device,
        )
        for _ in range(2)
    ]
    width = builders[0].num_spec_state_tokens + 1
    assert width == 8
    query_start_loc = torch.tensor([0, 8, 16], dtype=torch.int32, device=device)
    query_start_loc_cpu = query_start_loc.cpu()
    common_metadata = compute_common_gdn_attn_metadata(
        num_decode_draft_tokens_cpu=torch.tensor([7, 7], dtype=torch.int32),
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc_cpu,
        num_spec_state_tokens=7,
        legacy_mixed_decode_routing=False,
    )
    assert common_metadata is not None

    block_tables = (
        torch.arange(10, 10 + 2 * width, dtype=torch.int32, device=device).view(
            2, width
        ),
        torch.arange(100, 100 + 2 * width, dtype=torch.int32, device=device).view(
            2, width
        ),
    )
    accepted = torch.tensor([3, 5], dtype=torch.int32, device=device)
    for builder in builders:
        builder.spec_state_indices_tensor.fill_(777)

    # Record the tile size: it must not follow the batch, or each new batch
    # size compiles a new variant during serving.
    kernel = gdn_attn._dflash2_gdn_group_metadata_kernel
    tile_sizes: list[int] = []

    class _RecordTile:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                tile_sizes.append(kwargs["BLOCK"])
                return kernel[grid](*args, **kwargs)

            return launch

    monkeypatch.setattr(gdn_attn, "_dflash2_gdn_group_metadata_kernel", _RecordTile())

    first_result = prepare_dflash2_gdn_group_metadata(
        builders_by_group=[(0, builders[0]), (1, builders[1])],
        block_tables=block_tables,
        common_gdn_metadata=common_metadata,
        num_accepted_tokens=accepted,
        num_actual_tokens=16,
        descriptor=None,
    )
    assert first_result is not None
    prepared, descriptor = first_result
    torch.accelerator.synchronize(device)

    for group_id, builder in enumerate(builders):
        state = prepared[id(builder)].spec_state_indices_tensor
        assert state is not None
        torch.testing.assert_close(state[:2], block_tables[group_id], rtol=0, atol=0)
        torch.testing.assert_close(
            state[2:], torch.full_like(state[2:], PAD_SLOT_ID), rtol=0, atol=0
        )
    first = prepared[id(builders[0])]
    assert first.spec_query_start_loc is not None
    assert first.spec_query_start_loc.tolist() == [0, 8, 16] + [16] * 14
    assert first.num_accepted_tokens is not None
    assert first.num_accepted_tokens.tolist() == [3, 5] + [1] * 14
    assert first.spec_state_slot_selectors is not None
    assert first.spec_state_slot_selectors.tolist() == [3, 5] + [1] * 14
    assert first.spec_sequence_masks is not None
    assert first.spec_sequence_masks.tolist() == [True, True] + [False] * 14

    # Poison every persistent output and replay with new source values. This
    # catches stale graph-tail data and accidental reuse of one group's table.
    for builder in builders:
        builder.spec_state_indices_tensor.fill_(888)
    common_buffers = builders[0]._ddtree_fast_common_buffers
    assert common_buffers is not None
    common_buffers.spec_sequence_masks.fill_(True)
    common_buffers.spec_query_start_loc.fill_(-1)
    common_buffers.num_accepted_tokens.fill_(-1)
    common_buffers.spec_state_slot_selectors.fill_(-1)
    block_tables[0].add_(1000)
    block_tables[1].add_(2000)
    accepted.copy_(torch.tensor([7, 2], dtype=torch.int32, device=device))

    second_result = prepare_dflash2_gdn_group_metadata(
        builders_by_group=[(0, builders[0]), (1, builders[1])],
        block_tables=block_tables,
        common_gdn_metadata=common_metadata,
        num_accepted_tokens=accepted,
        num_actual_tokens=16,
        descriptor=descriptor,
    )
    assert second_result is not None
    replayed, replay_descriptor = second_result
    assert replay_descriptor is descriptor
    assert replayed is prepared
    torch.accelerator.synchronize(device)
    for group_id, builder in enumerate(builders):
        state = replayed[id(builder)].spec_state_indices_tensor
        assert state is not None
        torch.testing.assert_close(state[:2], block_tables[group_id], rtol=0, atol=0)
        torch.testing.assert_close(
            state[2:], torch.full_like(state[2:], PAD_SLOT_ID), rtol=0, atol=0
        )
    assert replayed[id(builders[0])].num_accepted_tokens is not None
    assert replayed[id(builders[0])].num_accepted_tokens.tolist() == [7, 2] + [1] * 14

    # The pointer tables remain valid when the graph batch shape changes, but
    # the graph-buffer views do not. Ensure the cache key rebuilds their
    # lengths instead of returning the steady-state B2 metadata.
    single_common = compute_common_gdn_attn_metadata(
        num_decode_draft_tokens_cpu=torch.tensor([7], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 8], dtype=torch.int32, device=device),
        query_start_loc_cpu=torch.tensor([0, 8], dtype=torch.int32),
        num_spec_state_tokens=7,
        legacy_mixed_decode_routing=False,
    )
    assert single_common is not None
    single_result = prepare_dflash2_gdn_group_metadata(
        builders_by_group=[(0, builders[0]), (1, builders[1])],
        block_tables=(block_tables[0][:1], block_tables[1][:1]),
        common_gdn_metadata=single_common,
        num_accepted_tokens=accepted[:1],
        num_actual_tokens=8,
        descriptor=descriptor,
    )
    assert single_result is not None
    single_prepared, single_descriptor = single_result
    assert single_descriptor is descriptor
    assert single_prepared is not replayed
    torch.accelerator.synchronize(device)
    single = single_prepared[id(builders[0])]
    assert single.spec_state_indices_tensor is not None
    assert single.spec_state_indices_tensor.shape == (8, 8)
    assert single.spec_query_start_loc is not None
    assert single.spec_query_start_loc.tolist() == [0, 8] + [8] * 7
    assert single.num_accepted_tokens is not None
    assert single.num_accepted_tokens.tolist() == [7] + [1] * 7
    assert len(tile_sizes) == 3 and len(set(tile_sizes)) == 1


def test_dflash2_fused_gdn_group_metadata_align_replay(
    monkeypatch,
    local_gdn_model,
):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the fused GDN metadata kernel")
    device = torch.device("cuda")
    if torch.cuda.get_device_capability(device) != (7, 0):
        pytest.skip("the fused GDN metadata kernel is SM70-only")

    monkeypatch.setenv("VLLM_SM70_QWEN_GDN_SPEC_CORE_OP", "0")
    monkeypatch.setenv("VLLM_SM70_DFLASH2_FUSED_GDN_METADATA", "1")
    monkeypatch.setenv("VLLM_SM70_DFLASH2_GDN_METADATA_SHADOW", "1")
    qwen_gdn.envs.disable_envs_cache()

    builders = [
        _create_gdn_builder(
            local_gdn_model,
            num_speculative_tokens=7,
            use_full_cuda_graph=True,
            mamba_cache_mode="align",
            max_cudagraph_capture_size=16,
            device=device,
        )
        for _ in range(2)
    ]
    width = builders[0].num_spec_state_tokens + 1
    query_start_loc = torch.tensor([0, 8, 16], dtype=torch.int32, device=device)
    common_metadata = compute_common_gdn_attn_metadata(
        num_decode_draft_tokens_cpu=torch.tensor([7, 7], dtype=torch.int32),
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc.cpu(),
        num_spec_state_tokens=7,
        legacy_mixed_decode_routing=False,
    )
    assert common_metadata is not None

    table_columns = 32
    block_tables = (
        torch.arange(
            10,
            10 + 2 * table_columns,
            dtype=torch.int32,
            device=device,
        ).view(2, table_columns),
        torch.arange(
            100,
            100 + 2 * table_columns,
            dtype=torch.int32,
            device=device,
        ).view(2, table_columns),
    )
    # Batch rows deliberately map to non-adjacent persistent request slots.
    req_index_mapping = torch.tensor([2, 0], dtype=torch.int32, device=device)
    state_start_indices = torch.tensor([3, 12, 7, 18], dtype=torch.int32, device=device)
    accepted = torch.tensor([3, 5], dtype=torch.int32, device=device)

    # Align metadata is incomplete without both persistent-state inputs.
    assert (
        prepare_dflash2_gdn_group_metadata(
            builders_by_group=[(0, builders[0]), (1, builders[1])],
            block_tables=block_tables,
            common_gdn_metadata=common_metadata,
            num_accepted_tokens=accepted,
            num_actual_tokens=16,
            descriptor=None,
            state_start_indices=state_start_indices,
        )
        is None
    )

    first_result = prepare_dflash2_gdn_group_metadata(
        builders_by_group=[(0, builders[0]), (1, builders[1])],
        block_tables=block_tables,
        common_gdn_metadata=common_metadata,
        num_accepted_tokens=accepted,
        num_actual_tokens=16,
        descriptor=None,
        state_start_indices=state_start_indices,
        req_index_mapping=req_index_mapping,
    )
    assert first_result is not None
    prepared, descriptor = first_result
    torch.accelerator.synchronize(device)

    starts = [7, 3]
    for group_id, builder in enumerate(builders):
        state = prepared[id(builder)].spec_state_indices_tensor
        assert state is not None
        expected = torch.stack(
            [
                block_tables[group_id][row, start : start + width]
                for row, start in enumerate(starts)
            ]
        )
        torch.testing.assert_close(state[:2], expected, rtol=0, atol=0)
        torch.testing.assert_close(
            state[2:], torch.full_like(state[2:], PAD_SLOT_ID), rtol=0, atol=0
        )

    # Replay with the same persistent pointers but a different request mapping
    # and state columns. CUDA graph replay must observe the live values.
    for builder in builders:
        builder.spec_state_indices_tensor.fill_(888)
    # The model runner allocates this short mapping per batch. Its pointer is
    # intentionally allowed to change without rebuilding the group descriptor.
    req_index_mapping = torch.tensor([1, 3], dtype=torch.int32, device=device)
    state_start_indices.copy_(
        torch.tensor([2, 9, 5, 20], dtype=torch.int32, device=device)
    )
    second_result = prepare_dflash2_gdn_group_metadata(
        builders_by_group=[(0, builders[0]), (1, builders[1])],
        block_tables=block_tables,
        common_gdn_metadata=common_metadata,
        num_accepted_tokens=accepted,
        num_actual_tokens=16,
        descriptor=descriptor,
        state_start_indices=state_start_indices,
        req_index_mapping=req_index_mapping,
    )
    assert second_result is not None
    replayed, replay_descriptor = second_result
    assert replay_descriptor is descriptor
    assert replayed is prepared
    torch.accelerator.synchronize(device)

    starts = [9, 20]
    for group_id, builder in enumerate(builders):
        state = replayed[id(builder)].spec_state_indices_tensor
        assert state is not None
        expected = torch.stack(
            [
                block_tables[group_id][row, start : start + width]
                for row, start in enumerate(starts)
            ]
        )
        torch.testing.assert_close(state[:2], expected, rtol=0, atol=0)
        torch.testing.assert_close(
            state[2:], torch.full_like(state[2:], PAD_SLOT_ID), rtol=0, atol=0
        )


@pytest.mark.parametrize("cache_mode", ["none", "align"])
@pytest.mark.parametrize(
    ("num_spec", "query_len"),
    [(num_spec, q) for num_spec in (1, 2, 3, 4) for q in range(2, num_spec + 2)],
)
def test_mtp_fused_gdn_group_metadata_matches_legacy_replay(
    monkeypatch, local_gdn_model, cache_mode, num_spec, query_len
):
    """Fused native-MTP state rows match per-group builds at any depth."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the fused GDN metadata kernel")
    device = torch.device("cuda")
    if torch.cuda.get_device_capability(device) != (7, 0):
        pytest.skip("the fused GDN metadata kernel is SM70-only")

    monkeypatch.setenv("VLLM_SM70_QWEN_GDN_SPEC_CORE_OP", "0")
    monkeypatch.setenv("VLLM_SM70_DFLASH2_FUSED_GDN_METADATA", "0")
    monkeypatch.delenv("VLLM_SM70_MTP4_FUSED_GDN_METADATA", raising=False)
    monkeypatch.setenv("VLLM_SM70_DFLASH2_GDN_METADATA_SHADOW", "1")
    qwen_gdn.envs.disable_envs_cache()

    def make_builder():
        return _create_gdn_builder(
            local_gdn_model,
            num_speculative_tokens=num_spec,
            use_full_cuda_graph=True,
            mamba_cache_mode=cache_mode,
            max_cudagraph_capture_size=32,
            device=device,
            speculative_method="mtp",
        )

    legacy_builders = [make_builder() for _ in range(3)]
    fused_builders = [make_builder() for _ in range(3)]
    assert all(b._ddtree_fast_common_buffers is not None for b in fused_builders)
    seq_lens = torch.tensor([16, 17, 63], dtype=torch.int32, device=device)
    query_start_loc = torch.arange(
        0, 4 * query_len, query_len, dtype=torch.int32, device=device
    )
    query_start_loc_cpu = query_start_loc.cpu()
    draft_cpu = torch.full((3,), query_len - 1, dtype=torch.int32)
    accepted = torch.tensor(
        [1, min(3, query_len), query_len], dtype=torch.int32, device=device
    )
    common_metadata = compute_common_gdn_attn_metadata(
        num_decode_draft_tokens_cpu=draft_cpu,
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc_cpu,
        num_spec_state_tokens=num_spec,
        legacy_mixed_decode_routing=False,
    )
    assert common_metadata is not None
    tables = tuple(
        torch.arange(3 * 8, dtype=torch.int32, device=device).reshape(3, 8)
        + group_id * 100
        for group_id in range(3)
    )
    descriptor = None
    for new_seq_lens, new_accepted in (
        ([16, 17, 63], [1, min(3, query_len), query_len]),
        ([31, 32, 48], [query_len, 1, min(4, query_len)]),
    ):
        seq_lens.copy_(torch.tensor(new_seq_lens, dtype=torch.int32, device=device))
        accepted.copy_(torch.tensor(new_accepted, dtype=torch.int32, device=device))
        expected = []
        for builder, table in zip(legacy_builders, tables, strict=True):
            common = create_common_attn_metadata(
                BatchSpec(seq_lens=new_seq_lens, query_lens=[query_len] * 3),
                BLOCK_SIZE,
                device,
            ).replace(block_table_tensor=table, num_actual_tokens=16)
            expected.append(
                builder.build(
                    common_prefix_len=0,
                    common_attn_metadata=common,
                    num_accepted_tokens=accepted,
                    num_decode_draft_tokens_cpu=draft_cpu,
                )
            )
        result = prepare_dflash2_gdn_group_metadata(
            builders_by_group=list(enumerate(fused_builders)),
            block_tables=tables,
            common_gdn_metadata=common_metadata,
            num_accepted_tokens=accepted,
            num_actual_tokens=16,
            descriptor=descriptor,
            seq_lens=seq_lens if cache_mode == "align" else None,
            enable_mtp4=True,
        )
        assert result is not None
        actual_by_builder, new_descriptor = result
        if descriptor is not None:
            assert new_descriptor is descriptor
        descriptor = new_descriptor
        for builder, expected_metadata in zip(fused_builders, expected, strict=True):
            _assert_gdn_metadata_equal(
                actual_by_builder[id(builder)], expected_metadata
            )
        for table in tables:
            table.add_(1000)


def test_full_cuda_graph_capture_single_token_decode_is_not_spec(local_gdn_model):
    builder = _create_gdn_builder(
        local_gdn_model,
        num_speculative_tokens=4,
        use_full_cuda_graph=True,
        max_cudagraph_capture_size=8,
    )
    batch = BatchSpec(seq_lens=[4097], query_lens=[1])
    common = create_common_attn_metadata(batch, BLOCK_SIZE, DEVICE)

    meta = builder.build_for_cudagraph_capture(common)

    assert meta.num_decodes == 1
    assert meta.num_spec_decodes == 0


@pytest.mark.parametrize("query_len", range(1, 9))
@pytest.mark.parametrize("cache_mode", ["none", "align"])
def test_dflash_tail_capture_matches_runtime_metadata(
    local_gdn_model, query_len, cache_mode
):
    builders = [
        _create_gdn_builder(
            local_gdn_model,
            num_speculative_tokens=7,
            use_full_cuda_graph=True,
            mamba_cache_mode=cache_mode,
            max_cudagraph_capture_size=8,
        )
        for _ in range(2)
    ]
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[262143], query_lens=[query_len]), BLOCK_SIZE, DEVICE
    ).replace(
        block_table_tensor=torch.arange(
            10, 10 + 262144 // BLOCK_SIZE + 8, dtype=torch.int32
        ).reshape(1, -1)
    )
    drafts = torch.tensor([-1 if query_len == 1 else query_len - 1])
    runtime_kwargs = dict(
        common_prefix_len=0,
        common_attn_metadata=common,
        num_accepted_tokens=torch.tensor([query_len], dtype=torch.int32),
        num_decode_draft_tokens_cpu=drafts,
        common_gdn_metadata=compute_common_gdn_attn_metadata(
            num_decode_draft_tokens_cpu=drafts,
            query_start_loc=common.query_start_loc,
            query_start_loc_cpu=common.query_start_loc_cpu,
            num_spec_state_tokens=7,
            legacy_mixed_decode_routing=False,
        ),
    )
    runtime = builders[0].build(**runtime_kwargs)
    captured = builders[1].build_for_cudagraph_capture(common)
    # q4/q5 use the same state table as q8 in DFlash2.
    assert captured.max_query_len == runtime.max_query_len == query_len
    if query_len > 1:
        assert captured.spec_state_indices_tensor is not None
        assert captured.spec_state_indices_tensor.shape[-1] == 8
    # Capture deliberately poisons state indices. Runtime preparation must
    # refresh the same storage referenced by the captured graph.
    tensor = (
        captured.non_spec_state_indices_tensor
        if query_len == 1
        else captured.spec_state_indices_tensor
    )
    pointer = tensor.data_ptr()
    refreshed = builders[1].build(**runtime_kwargs)
    refreshed_tensor = (
        refreshed.non_spec_state_indices_tensor
        if query_len == 1
        else refreshed.spec_state_indices_tensor
    )
    assert refreshed_tensor.data_ptr() == pointer
    _assert_gdn_metadata_equal(captured, runtime)


def test_full_cuda_graph_capture_keeps_spec_state_selector(local_gdn_model):
    builder = _create_gdn_builder(
        local_gdn_model,
        num_speculative_tokens=4,
        use_full_cuda_graph=True,
        max_cudagraph_capture_size=8,
    )
    batch = BatchSpec(seq_lens=[4097], query_lens=[5])
    common = create_common_attn_metadata(batch, BLOCK_SIZE, DEVICE)
    common = common.replace(
        block_table_tensor=torch.tensor(
            [[10, 11, 12, 13, 14]], dtype=torch.int32, device=DEVICE
        )
    )

    meta = builder.build_for_cudagraph_capture(common)

    assert meta.num_spec_decodes == 1
    assert meta.num_accepted_tokens is not None
    assert meta.num_accepted_tokens[0].item() == 5
    assert meta.spec_state_slot_selectors is not None
    assert meta.spec_state_slot_selectors[0].item() == 5


def test_none_cache_non_spec_uses_legacy_slot0_by_default(local_gdn_model):
    builder = _create_gdn_builder(local_gdn_model, num_speculative_tokens=4)
    batch = BatchSpec(seq_lens=[4097], query_lens=[1])
    common = create_common_attn_metadata(batch, BLOCK_SIZE, DEVICE)
    common = common.replace(
        block_table_tensor=torch.tensor(
            [[10, 11, 12, 13, 14]], dtype=torch.int32, device=DEVICE
        )
    )

    meta = builder.build(
        common_prefix_len=0,
        common_attn_metadata=common,
        num_accepted_tokens=torch.tensor([3], dtype=torch.int32, device=DEVICE),
        num_decode_draft_tokens_cpu=torch.tensor([-1], dtype=torch.int32, device="cpu"),
    )

    assert meta.spec_state_indices_tensor is None
    assert meta.non_spec_state_indices_tensor is not None
    assert meta.non_spec_state_indices_tensor.tolist() == [10]


def test_none_cache_mixed_non_spec_uses_legacy_slot0_by_default(local_gdn_model):
    builder = _create_gdn_builder(local_gdn_model, num_speculative_tokens=4)
    batch = BatchSpec(seq_lens=[4097, 4097], query_lens=[1, 5])
    common = create_common_attn_metadata(batch, BLOCK_SIZE, DEVICE)
    common = common.replace(
        block_table_tensor=torch.tensor(
            [[10, 11, 12, 13, 14], [20, 21, 22, 23, 24]],
            dtype=torch.int32,
            device=DEVICE,
        )
    )

    meta = builder.build(
        common_prefix_len=0,
        common_attn_metadata=common,
        num_accepted_tokens=torch.tensor([4, 1], dtype=torch.int32, device=DEVICE),
        num_decode_draft_tokens_cpu=torch.tensor(
            [-1, 4], dtype=torch.int32, device="cpu"
        ),
    )

    assert meta.spec_state_indices_tensor is not None
    assert meta.spec_state_indices_tensor.tolist() == [[20, 21, 22, 23, 24]]
    assert meta.num_accepted_tokens is not None
    assert meta.num_accepted_tokens.tolist() == [1]
    assert meta.non_spec_state_indices_tensor is not None
    assert meta.non_spec_state_indices_tensor.tolist() == [10]


def test_none_cache_spec_combination_uses_accepted_state_slot(local_gdn_model):
    builder = _create_gdn_builder(local_gdn_model, num_speculative_tokens=4)
    batch = BatchSpec(seq_lens=[4097], query_lens=[5])
    common = create_common_attn_metadata(batch, BLOCK_SIZE, DEVICE)
    common = common.replace(
        block_table_tensor=torch.tensor(
            [[10, 11, 12, 13, 14]], dtype=torch.int32, device=DEVICE
        )
    )

    meta = builder.build(
        common_prefix_len=0,
        common_attn_metadata=common,
        num_accepted_tokens=torch.tensor([3], dtype=torch.int32, device=DEVICE),
        num_decode_draft_tokens_cpu=torch.tensor([4], dtype=torch.int32, device="cpu"),
    )

    assert meta.spec_state_indices_tensor is not None
    assert meta.spec_state_indices_tensor.tolist() == [[10, 11, 12, 13, 14]]
    assert meta.num_accepted_tokens is not None
    assert meta.num_accepted_tokens.tolist() == [3]
    assert meta.spec_state_slot_selectors is not None
    assert meta.spec_state_slot_selectors.tolist() == [3]
    assert _effective_spec_initial_state_slots(meta) == [12]


def test_spec_state_slot_selector_can_differ_from_accepted_count(local_gdn_model):
    builder = _create_gdn_builder(local_gdn_model, num_speculative_tokens=4)
    batch = BatchSpec(seq_lens=[4097], query_lens=[5])
    common = create_common_attn_metadata(batch, BLOCK_SIZE, DEVICE)
    common = common.replace(
        block_table_tensor=torch.tensor(
            [[10, 11, 12, 13, 14]], dtype=torch.int32, device=DEVICE
        )
    )

    meta = builder.build(
        common_prefix_len=0,
        common_attn_metadata=common,
        num_accepted_tokens=torch.tensor([2], dtype=torch.int32, device=DEVICE),
        spec_state_slot_selectors=torch.tensor([4], dtype=torch.int32, device=DEVICE),
        num_decode_draft_tokens_cpu=torch.tensor([4], dtype=torch.int32, device="cpu"),
    )

    assert meta.num_accepted_tokens is not None
    assert meta.num_accepted_tokens.tolist() == [2]
    assert meta.spec_state_slot_selectors is not None
    assert meta.spec_state_slot_selectors.tolist() == [4]
    assert _effective_spec_initial_state_slots(meta) == [13]


def test_align_cache_non_spec_uses_legacy_slot0_by_default(local_gdn_model):
    builder = _create_gdn_builder(
        local_gdn_model,
        num_speculative_tokens=4,
        mamba_cache_mode="align",
    )
    batch = BatchSpec(seq_lens=[33], query_lens=[1])
    common = create_common_attn_metadata(batch, BLOCK_SIZE, DEVICE)
    common = common.replace(
        block_table_tensor=torch.tensor(
            [[0, 0, 50, 51, 52, 53, 54]], dtype=torch.int32, device=DEVICE
        )
    )

    meta = builder.build(
        common_prefix_len=0,
        common_attn_metadata=common,
        num_accepted_tokens=torch.tensor([3], dtype=torch.int32, device=DEVICE),
        num_decode_draft_tokens_cpu=torch.tensor([-1], dtype=torch.int32, device="cpu"),
    )

    assert meta.spec_state_indices_tensor is None
    assert meta.non_spec_state_indices_tensor is not None
    assert meta.non_spec_state_indices_tensor.tolist() == [50]


def test_align_cache_spec_uses_current_state_ids_and_accepted_slot(
    local_gdn_model,
):
    builder = _create_gdn_builder(
        local_gdn_model,
        num_speculative_tokens=4,
        mamba_cache_mode="align",
    )
    batch = BatchSpec(seq_lens=[33], query_lens=[5])
    common = create_common_attn_metadata(batch, BLOCK_SIZE, DEVICE)
    common = common.replace(
        block_table_tensor=torch.tensor(
            [[0, 0, 10, 11, 12, 13, 14]], dtype=torch.int32, device=DEVICE
        )
    )

    meta = builder.build(
        common_prefix_len=0,
        common_attn_metadata=common,
        num_accepted_tokens=torch.tensor([4], dtype=torch.int32, device=DEVICE),
        num_decode_draft_tokens_cpu=torch.tensor([4], dtype=torch.int32, device="cpu"),
        current_state_block_ids=torch.tensor(
            [[30, 31, 32, 33, 34]], dtype=torch.int32, device=DEVICE
        ),
    )

    assert meta.spec_state_indices_tensor is not None
    assert meta.spec_state_indices_tensor.tolist() == [[30, 31, 32, 33, 34]]
    assert meta.num_accepted_tokens is not None
    assert meta.num_accepted_tokens.tolist() == [4]
    assert _effective_spec_initial_state_slots(meta) == [33]


@pytest.mark.parametrize(("method", "wide_q"), [("mtp", 5), ("dflash", 8)])
def test_dynamic_align_width_switch_keeps_previous_accepted_state(
    local_gdn_model, method, wide_q
):
    builder = _create_gdn_builder(
        local_gdn_model,
        num_speculative_tokens=wide_q - 1,
        mamba_cache_mode="align",
        use_full_cuda_graph=True,
        max_cudagraph_capture_size=8,
        speculative_method=method,
    )
    slots = list(range(30, 30 + wide_q))
    state_ids = torch.tensor([slots], dtype=torch.int32)
    block_table = torch.tensor([[0, 0, *slots]], dtype=torch.int32)
    spec_ptr = None
    for q, accepted in [(wide_q, 1), (4, wide_q), (1, 4), (wide_q, 1)]:
        common = create_common_attn_metadata(
            BatchSpec(seq_lens=[33], query_lens=[q]), BLOCK_SIZE, DEVICE
        ).replace(block_table_tensor=block_table)
        capture = builder.build_for_cudagraph_capture(common)
        meta = builder.build(
            common_prefix_len=0,
            common_attn_metadata=common,
            num_accepted_tokens=torch.tensor([accepted], dtype=torch.int32),
            num_decode_draft_tokens_cpu=torch.tensor([q - 1 if q > 1 else -1]),
            current_state_block_ids=state_ids,
        )
        if q == 1:
            assert capture.num_decodes == 1 and capture.num_spec_decodes == 0
            assert meta.num_decodes == 1 and meta.num_spec_decodes == 0
            assert meta.non_spec_state_indices_tensor.tolist() == [30]
            continue
        table = meta.spec_state_indices_tensor
        assert _effective_spec_initial_state_slots(meta)[0] == 29 + accepted
        assert table[0].tolist() == slots
        assert table.data_ptr() == capture.spec_state_indices_tensor.data_ptr()
        if spec_ptr is None:
            spec_ptr = table.data_ptr()
        assert table.data_ptr() == spec_ptr


def test_align_cache_mixed_non_spec_uses_legacy_current_state_slot0(
    local_gdn_model,
):
    builder = _create_gdn_builder(
        local_gdn_model,
        num_speculative_tokens=4,
        mamba_cache_mode="align",
    )
    batch = BatchSpec(seq_lens=[33, 33], query_lens=[1, 5])
    common = create_common_attn_metadata(batch, BLOCK_SIZE, DEVICE)
    common = common.replace(
        block_table_tensor=torch.tensor(
            [
                [0, 0, 10, 11, 12, 13, 14],
                [0, 0, 20, 21, 22, 23, 24],
            ],
            dtype=torch.int32,
            device=DEVICE,
        )
    )

    meta = builder.build(
        common_prefix_len=0,
        common_attn_metadata=common,
        num_accepted_tokens=torch.tensor([3, 2], dtype=torch.int32, device=DEVICE),
        num_decode_draft_tokens_cpu=torch.tensor(
            [-1, 4], dtype=torch.int32, device="cpu"
        ),
        current_state_block_ids=torch.tensor(
            [[30, 31, 32, 33, 34], [40, 41, 42, 43, 44]],
            dtype=torch.int32,
            device=DEVICE,
        ),
    )

    assert meta.spec_state_indices_tensor is not None
    assert meta.spec_state_indices_tensor.tolist() == [[40, 41, 42, 43, 44]]
    assert meta.num_accepted_tokens is not None
    assert meta.num_accepted_tokens.tolist() == [2]
    assert _effective_spec_initial_state_slots(meta) == [41]
    assert meta.non_spec_state_indices_tensor is not None
    assert meta.non_spec_state_indices_tensor.tolist() == [30]


@pytest.mark.parametrize(
    "mask_values",
    [[True], [True] * 5, [True, False, True], [False], [False] * 3],
)
@pytest.mark.parametrize("device_name", ["cpu", "cuda:0"])
def test_active_align_state_selection_matches_masked_copy(
    mask_values: list[bool], device_name: str
) -> None:
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    device = torch.device(device_name)
    count = len(mask_values)
    mask_cpu = torch.tensor(mask_values, dtype=torch.bool)
    mask = mask_cpu.to(device)
    block = torch.arange(count * 8, device=device, dtype=torch.int32).reshape(count, 8)
    accepted = torch.arange(1, count + 1, device=device, dtype=torch.int32)
    selectors = accepted.flip(0).contiguous()
    result = build_gdn_spec_decode_state_contract(
        block_table_tensor=block,
        seq_lens=torch.full((count,), 32, device=device, dtype=torch.int32),
        block_size=16,
        num_spec=4,
        spec_sequence_masks_cpu=mask_cpu,
        num_accepted_tokens=accepted,
        current_state_block_ids=None,
        is_mamba_cache_all=False,
        spec_state_slot_selectors=selectors,
    )
    expected = (
        block[mask, :5],
        select_gdn_state_block_ids(block[~mask], accepted[~mask], 4),
        accepted[mask],
        selectors[mask],
    )
    actual = (
        result.spec_state_indices_tensor,
        result.non_spec_state_indices_tensor,
        result.num_accepted_tokens,
        result.spec_state_slot_selectors,
    )
    for observed, reference in zip(actual, expected, strict=True):
        assert observed is not None
        assert torch.equal(observed, reference)
        assert observed.is_contiguous() == reference.is_contiguous()
    assert result.spec_state_indices_tensor is not None
    assert result.spec_state_indices_tensor.data_ptr() != block.data_ptr()
    assert result.num_accepted_tokens is not None
    assert result.num_accepted_tokens.data_ptr() != accepted.data_ptr()


def test_align_active_mtp_rollover_contract_near_block_boundary(
    local_gdn_model,
):
    builder = _create_gdn_builder(
        local_gdn_model,
        num_speculative_tokens=4,
        use_full_cuda_graph=True,
        mamba_cache_mode="align",
        max_cudagraph_capture_size=32,
    )
    accepted_counts = [1, 2, 3, 4, 5]
    batch = BatchSpec(
        # Small equivalent of positions around 2 * block_size. The production
        # failure was near 2 * 816; here block_size is 16, so the boundary is 32.
        seq_lens=[28, 31, 32, 33, 36],
        query_lens=[5, 5, 5, 5, 5],
    )
    common = create_common_attn_metadata(batch, BLOCK_SIZE, DEVICE)
    common = common.replace(
        block_table_tensor=torch.tensor(
            [
                [0, 0, 10, 11, 12, 13, 14],
                [0, 0, 20, 21, 22, 23, 24],
                [0, 0, 30, 31, 32, 33, 34],
                [0, 0, 40, 41, 42, 43, 44],
                [0, 0, 50, 51, 52, 53, 54],
            ],
            dtype=torch.int32,
            device=DEVICE,
        )
    )
    current_state_block_ids = torch.tensor(
        [
            [100, 101, 102, 103, 104],
            [110, 111, 112, 113, 114],
            [120, 121, 122, 123, 124],
            [130, 131, 132, 133, 134],
            [140, 141, 142, 143, 144],
        ],
        dtype=torch.int32,
        device=DEVICE,
    )
    spec_sequence_masks_cpu = torch.ones(5, dtype=torch.bool, device="cpu")
    num_accepted_tokens = torch.tensor(
        accepted_counts, dtype=torch.int32, device=DEVICE
    )

    expected_contract = build_gdn_spec_decode_state_contract(
        block_table_tensor=common.block_table_tensor,
        seq_lens=common.seq_lens,
        block_size=BLOCK_SIZE,
        num_spec=4,
        spec_sequence_masks_cpu=spec_sequence_masks_cpu,
        num_accepted_tokens=num_accepted_tokens,
        current_state_block_ids=current_state_block_ids,
        is_mamba_cache_all=False,
    )
    meta = builder.build(
        common_prefix_len=0,
        common_attn_metadata=common,
        num_accepted_tokens=num_accepted_tokens,
        num_decode_draft_tokens_cpu=torch.full(
            (5,), 4, dtype=torch.int32, device="cpu"
        ),
        current_state_block_ids=current_state_block_ids,
    )

    assert meta.num_spec_decodes == 5
    assert meta.num_spec_decode_tokens == 25
    assert meta.num_decodes == 0
    assert meta.num_prefills == 0
    assert meta.spec_state_indices_tensor is not None
    assert meta.num_accepted_tokens is not None
    assert meta.spec_sequence_masks is not None
    assert meta.spec_query_start_loc is not None
    assert meta.spec_state_indices_tensor[:5].tolist() == (
        expected_contract.spec_state_indices_tensor.tolist()
    )
    assert meta.num_accepted_tokens[:5].tolist() == (
        expected_contract.num_accepted_tokens.tolist()
    )
    assert _effective_spec_initial_state_slots(
        GDNAttentionMetadata(
            num_prefills=0,
            num_prefill_tokens=0,
            num_decodes=0,
            num_decode_tokens=0,
            num_spec_decodes=5,
            num_spec_decode_tokens=25,
            num_actual_tokens=25,
            spec_state_indices_tensor=meta.spec_state_indices_tensor[:5],
            num_accepted_tokens=meta.num_accepted_tokens[:5],
        )
    ) == [100, 111, 122, 133, 144]

    # FULL graph replay rows after live requests must not touch real state.
    assert meta.spec_state_indices_tensor[5:].tolist() == [[PAD_SLOT_ID] * 5] * 20
    assert meta.num_accepted_tokens[5:].tolist() == [1] * 20
    assert meta.spec_sequence_masks[:5].tolist() == [True] * 5
    assert meta.spec_sequence_masks[5:].tolist() == [False] * 20
    assert meta.spec_query_start_loc[:6].tolist() == [0, 5, 10, 15, 20, 25]
    assert meta.spec_query_start_loc[6:].tolist() == [25] * 20

    (
        non_spec_query_start_loc,
        non_spec_state_indices_tensor,
        spec_query_start_loc,
        spec_state_indices_tensor,
        spec_token_indx,
        non_spec_token_indx,
        spec_sequence_masks,
        accepted_tokens,
        spec_state_slot_selectors,
    ) = gdn_spec_metadata_tensors(meta, DEVICE)
    assert non_spec_query_start_loc.numel() == 0
    assert non_spec_state_indices_tensor.numel() == 0
    assert spec_query_start_loc.data_ptr() == meta.spec_query_start_loc.data_ptr()
    assert spec_state_indices_tensor.data_ptr() == (
        meta.spec_state_indices_tensor.data_ptr()
    )
    assert spec_token_indx.numel() == 25
    assert non_spec_token_indx.numel() == 0
    assert spec_sequence_masks.data_ptr() == meta.spec_sequence_masks.data_ptr()
    assert accepted_tokens.data_ptr() == meta.num_accepted_tokens.data_ptr()
    assert spec_state_slot_selectors.data_ptr() == (
        meta.spec_state_slot_selectors.data_ptr()
    )


def test_spec_core_placeholder_registry_includes_state_slot_selector(
    monkeypatch,
    local_gdn_model,
):
    monkeypatch.setenv("VLLM_SM70_QWEN_GDN_SPEC_CORE_OP", "1")

    _create_gdn_builder(
        local_gdn_model,
        num_speculative_tokens=4,
        use_full_cuda_graph=True,
    )
    tensors = get_registered_gdn_spec_metadata_tensors("layer.0", DEVICE)

    assert len(tensors) == 9
    assert tensors[7].numel() > 0
    assert tensors[8].numel() > 0


def test_gdn_state_contract_debug_assert_rejects_pad_accepted_slot(
    monkeypatch,
):
    monkeypatch.setenv("VLLM_SM70_GDN_STATE_CONTRACT_ASSERT", "1")

    with pytest.raises(AssertionError, match="accepted slot points"):
        build_gdn_spec_decode_state_contract(
            block_table_tensor=torch.tensor(
                [[10, 11, 12, 13, PAD_SLOT_ID]],
                dtype=torch.int32,
                device=DEVICE,
            ),
            seq_lens=torch.tensor([36], dtype=torch.int32, device=DEVICE),
            block_size=BLOCK_SIZE,
            num_spec=4,
            spec_sequence_masks_cpu=torch.tensor(
                [True], dtype=torch.bool, device="cpu"
            ),
            num_accepted_tokens=torch.tensor([5], dtype=torch.int32, device=DEVICE),
            current_state_block_ids=None,
            is_mamba_cache_all=False,
        )


def test_spec_commit_pure_decode_consumes_padded_graph_rows_without_metadata_patch(
    monkeypatch,
    local_gdn_model,
):
    builder = _create_gdn_builder(
        local_gdn_model,
        num_speculative_tokens=4,
        use_full_cuda_graph=True,
        mamba_cache_mode="align",
        max_cudagraph_capture_size=32,
    )
    vllm_config = builder.vllm_config

    live_meta = GDNAttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=2,
        num_spec_decode_tokens=10,
        num_actual_tokens=10,
        spec_query_start_loc=torch.tensor([0, 5, 10], dtype=torch.int32, device=DEVICE),
        spec_state_indices_tensor=torch.tensor(
            [[10, 11, 12, 13, 14], [20, 21, 22, 23, 24]],
            dtype=torch.int32,
            device=DEVICE,
        ),
        spec_sequence_masks=torch.tensor([True, True], device=DEVICE),
        spec_token_indx=torch.arange(10, dtype=torch.int32, device=DEVICE),
        non_spec_token_indx=torch.empty(0, dtype=torch.int32, device=DEVICE),
        num_accepted_tokens=torch.tensor([2, 3], dtype=torch.int32, device=DEVICE),
        spec_state_slot_selectors=torch.tensor(
            [4, 5], dtype=torch.int32, device=DEVICE
        ),
    )
    original_state_rows = live_meta.spec_state_indices_tensor
    original_query_start = live_meta.spec_query_start_loc
    original_num_spec_decodes = live_meta.num_spec_decodes

    padded_state_rows = torch.tensor(
        [
            [10, 11, 12, 13, 14],
            [20, 21, 22, 23, 24],
            [PAD_SLOT_ID] * 5,
            [PAD_SLOT_ID] * 5,
        ],
        dtype=torch.int32,
        device=DEVICE,
    )
    padded_query_start = torch.tensor(
        [0, 5, 10, 10, 10], dtype=torch.int32, device=DEVICE
    )
    padded_masks = torch.tensor([True, True, False, False], device=DEVICE)
    padded_accepted = torch.tensor([2, 3, 1, 1], dtype=torch.int32, device=DEVICE)
    padded_selectors = torch.tensor([4, 5, 1, 1], dtype=torch.int32, device=DEVICE)
    spec_token_indx = torch.arange(10, dtype=torch.int32, device=DEVICE)
    non_spec_token_indx = torch.empty(0, dtype=torch.int32, device=DEVICE)
    empty_i32 = torch.empty(0, dtype=torch.int32, device=DEVICE)

    seen: dict[str, object] = {}

    class FakeLayer:
        def __init__(self) -> None:
            self.conv1d = torch.nn.Identity()
            self.conv1d.weight = torch.empty((8, 1, 1), device=DEVICE)
            self.conv1d.bias = torch.empty(8, device=DEVICE)
            self.activation = "silu"
            self.A_log = torch.empty(1)
            self.dt_bias = torch.empty(1)

        def rearrange_mixed_qkv(
            self,
            mixed_qkv,
        ):
            seen["rearrange_shape"] = tuple(mixed_qkv.shape)
            q = mixed_qkv.reshape(1, mixed_qkv.shape[0], 1, mixed_qkv.shape[1])
            return q, q + 1, q + 2

        def _forward_core(self, **kwargs) -> None:
            raise AssertionError("pure spec_commit should not use metadata fallback")

    def fake_conv_update(
        x,
        conv_state,
        weight,
        bias,
        activation,
        *,
        conv_state_indices,
        num_accepted_tokens,
        query_start_loc,
        max_query_len,
        validate_data,
    ):
        del conv_state, weight, bias, activation, validate_data
        assert conv_state_indices.data_ptr() == padded_state_rows[:, 0].data_ptr()
        assert num_accepted_tokens is padded_selectors
        assert query_start_loc is padded_query_start
        assert max_query_len == padded_state_rows.shape[1]
        seen["conv"] = True
        return x + 1

    def fake_gating(a_log, a_tensor, b_tensor, dt_bias, *, beta_dtype=None):
        del a_log, dt_bias
        assert a_tensor is a
        assert b_tensor is b
        assert beta_dtype is torch.float32
        seen["gating"] = True
        return a_tensor + 2, b_tensor + 3

    def fake_recurrent(**kwargs):
        assert kwargs["cu_seqlens"] is padded_query_start
        assert kwargs["ssm_state_indices"] is padded_state_rows
        assert kwargs["num_accepted_tokens"] is padded_selectors
        assert kwargs["inplace_final_state"] is True
        seen["recurrent"] = True
        out = torch.full((1, mixed_qkv.shape[0], 1, 1), 7.0, device=DEVICE)
        return out, None

    monkeypatch.setattr(qwen_gdn, "causal_conv1d_update", fake_conv_update)
    monkeypatch.setattr(qwen_gdn, "fused_gdn_gating", fake_gating)
    monkeypatch.setattr(
        qwen_gdn,
        "fused_recurrent_gated_delta_rule",
        fake_recurrent,
    )

    vllm_config.compilation_config.static_forward_context = {"layer.0": FakeLayer()}
    mixed_qkv = torch.zeros((10, 8), dtype=torch.float32, device=DEVICE)
    b = torch.zeros((10, 1), dtype=torch.float32, device=DEVICE)
    a = torch.zeros((10, 1), dtype=torch.float32, device=DEVICE)
    core_attn_out = torch.empty((10, 1, 1), dtype=torch.float32, device=DEVICE)
    conv_state_cache = torch.empty((1, 1, 1), dtype=torch.float32, device=DEVICE)
    ssm_state_cache = torch.empty((1, 1, 1, 1), dtype=torch.float32, device=DEVICE)

    with set_forward_context({"layer.0": live_meta}, vllm_config):
        out = qwen_gdn_attention_core_spec_commit(
            mixed_qkv,
            b,
            a,
            core_attn_out,
            conv_state_cache,
            ssm_state_cache,
            empty_i32,
            empty_i32,
            padded_query_start,
            padded_state_rows,
            spec_token_indx,
            non_spec_token_indx,
            padded_masks,
            padded_accepted,
            padded_selectors,
            "layer.0",
        )

    assert seen == {
        "conv": True,
        "rearrange_shape": (10, 8),
        "gating": True,
        "recurrent": True,
    }
    assert out is core_attn_out
    assert torch.all(core_attn_out == 7)
    assert live_meta.num_spec_decodes == original_num_spec_decodes
    assert live_meta.spec_state_indices_tensor is original_state_rows
    assert live_meta.spec_query_start_loc is original_query_start
    assert live_meta.num_accepted_tokens is not padded_accepted


def test_sm70_qwen_gdn_full_forward_auto_is_mtp_engine_scoped(
    monkeypatch,
    local_gdn_model,
):
    monkeypatch.setenv("VLLM_SM70_FLASH_V100_0DOT3_COMPILE_GRAPH", "1")
    monkeypatch.delenv("VLLM_SM70_QWEN_GDN_FULL_FORWARD", raising=False)
    monkeypatch.delenv("VLLM_SM70_QWEN_GDN_DISABLE_FULL_FORWARD", raising=False)

    regular_builder = _create_gdn_builder(local_gdn_model)
    regular_meta = _build(
        regular_builder,
        BatchSpec(seq_lens=[40], query_lens=[1]),
    )
    assert not _sm70_qwen_gdn_full_forward_enabled(
        "layer.0",
        force_enabled=False,
        disabled=False,
        auto_enabled=False,
    )
    with set_forward_context({"layer.0": regular_meta}, regular_builder.vllm_config):
        assert _sm70_qwen_gdn_full_forward_enabled(
            "layer.0",
            force_enabled=False,
            disabled=False,
            auto_enabled=True,
        )
    with set_forward_context(
        {"layer.0": regular_meta},
        regular_builder.vllm_config,
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
        is_dummy_run=True,
    ):
        assert _sm70_qwen_gdn_full_forward_enabled(
            "layer.0",
            force_enabled=False,
            disabled=False,
            auto_enabled=True,
        )
    with set_forward_context(
        {"layer.0": regular_meta},
        regular_builder.vllm_config,
        cudagraph_runtime_mode=CUDAGraphMode.FULL,
        is_dummy_run=True,
    ):
        assert _sm70_qwen_gdn_full_forward_enabled(
            "layer.0",
            force_enabled=False,
            disabled=False,
            auto_enabled=True,
        )

    spec_builder = _create_gdn_builder(local_gdn_model, num_speculative_tokens=4)
    spec_meta = _build(
        spec_builder,
        BatchSpec(seq_lens=[40], query_lens=[5]),
        num_decode_draft_tokens=[4],
    )
    with set_forward_context({"layer.0": spec_meta}, spec_builder.vllm_config):
        assert _sm70_qwen_gdn_full_forward_enabled(
            "layer.0", force_enabled=False, disabled=False, auto_enabled=True
        )
        assert _sm70_qwen_gdn_spec_core_enabled("layer.0", auto_enabled=True)
        assert not _sm70_qwen_gdn_full_forward_enabled(
            "layer.0", force_enabled=False, disabled=False, auto_enabled=False
        )
        assert not _sm70_qwen_gdn_full_forward_enabled(
            "layer.0", force_enabled=False, disabled=True, auto_enabled=True
        )

    monkeypatch.setenv("VLLM_SM70_QWEN_GDN_FULL_FORWARD", "1")
    with set_forward_context({"layer.0": regular_meta}, regular_builder.vllm_config):
        assert _sm70_qwen_gdn_full_forward_enabled(
            "layer.0",
            force_enabled=True,
            disabled=False,
            auto_enabled=False,
        )


@pytest.mark.parametrize(
    ("method", "num_speculative_tokens", "expected"),
    [
        ("mtp", 2, False),
        ("mtp", 3, True),
        ("mtp", 4, True),
        ("ngram", 4, False),
    ],
)
def test_sm70_qwen_gdn_blocks_003_spec_core_only_for_deep_native_mtp(
    monkeypatch,
    method,
    num_speculative_tokens,
    expected,
):
    monkeypatch.setenv("VLLM_SM70_QWEN_GDN_003_SPEC_CORE_OP", "1")
    monkeypatch.delenv("VLLM_SM70_QWEN_GDN_003_SPEC_ALLOW_DEEP_MTP", raising=False)
    _clear_envs_cache()

    vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            method=method,
            num_speculative_tokens=num_speculative_tokens,
        )
    )

    assert (
        qwen_gdn._sm70_qwen_gdn_block_003_spec_for_deep_native_mtp(vllm_config)
        is expected
    )


def test_sm70_qwen_gdn_003_spec_core_deep_mtp_override_is_diagnostic(
    monkeypatch,
):
    monkeypatch.setenv("VLLM_SM70_QWEN_GDN_003_SPEC_CORE_OP", "1")
    monkeypatch.setenv("VLLM_SM70_QWEN_GDN_003_SPEC_ALLOW_DEEP_MTP", "1")
    _clear_envs_cache()

    vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            method="mtp",
            num_speculative_tokens=4,
        )
    )

    assert not qwen_gdn._sm70_qwen_gdn_block_003_spec_for_deep_native_mtp(vllm_config)


def test_sm70_qwen_gdn_003_spec_core_route_has_priority(
    monkeypatch,
    local_gdn_model,
):
    spec_builder = _create_gdn_builder(local_gdn_model, num_speculative_tokens=4)
    spec_meta = _build(
        spec_builder,
        BatchSpec(seq_lens=[40], query_lens=[5]),
        num_decode_draft_tokens=[4],
    )

    class FakeSelf:
        auto_sm70_qwen_gdn_003_spec_core = True
        auto_sm70_qwen_gdn_spec_core = True
        auto_sm70_qwen_gdn_full_forward = True

    calls: list[str] = []

    def fake_003(
        mixed_qkv,
        b,
        a,
        core_attn_out,
        conv_state_cache,
        ssm_state_cache,
        layer_name,
    ):
        calls.append(str(layer_name))
        assert conv_state_cache.numel() == 0
        assert ssm_state_cache.numel() == 0
        return core_attn_out

    def fail_fallback(*args, **kwargs):
        raise AssertionError("003 route must not fall through to fallback op")

    monkeypatch.setattr(
        torch.ops.vllm,
        "qwen_gdn_attention_core_003_spec",
        fake_003,
        raising=False,
    )
    monkeypatch.setattr(
        torch.ops.vllm,
        "qwen_gdn_attention_core_spec_commit",
        fail_fallback,
        raising=False,
    )
    monkeypatch.setattr(
        torch.ops.vllm,
        "qwen_gdn_attention_core_standard_spec",
        fail_fallback,
        raising=False,
    )

    mixed_qkv = torch.zeros(5, 8)
    b = torch.zeros(5, 2)
    a = torch.zeros(5, 2)
    core_attn_out = torch.zeros(5, 2, 4)
    empty_cache = torch.empty(0)

    with set_forward_context({"layer.0": spec_meta}, spec_builder.vllm_config):
        out = _qwen_gdn_run_recurrent_core(
            FakeSelf(),
            mixed_qkv=mixed_qkv,
            b=b,
            a=a,
            core_attn_out=core_attn_out,
            layer_name="layer.0",
            conv_state_cache=empty_cache,
            ssm_state_cache=empty_cache,
        )

    assert out is core_attn_out
    assert calls == ["layer.0"]


def test_ddtree_depth_batches_accepts_verifier_prefix_row() -> None:
    parent_ids = torch.tensor([[-1, -1, 1, 1]], dtype=torch.int32)
    num_tree_tokens = torch.tensor([3], dtype=torch.int32)
    spec_query_start_loc = torch.tensor([0, 4], dtype=torch.int32)

    prefix_rows, batches = qwen_gdn._ddtree_depth_batches(
        parent_ids=parent_ids,
        num_tree_tokens_cpu=num_tree_tokens,
        spec_query_start_loc=spec_query_start_loc,
        num_spec_decodes=1,
    )

    assert prefix_rows == [(0, 0)]
    assert batches[1] == [(1, 0, 0, 1)]
    assert batches[2] == [(2, 0, 1, 2), (3, 0, 1, 3)]


def test_ddtree_depth_batches_keeps_legacy_no_prefix_rows() -> None:
    parent_ids = torch.tensor([[-1, -1, 1, 1]], dtype=torch.int32)
    num_tree_tokens = torch.tensor([3], dtype=torch.int32)
    spec_query_start_loc = torch.tensor([0, 3], dtype=torch.int32)

    prefix_rows, batches = qwen_gdn._ddtree_depth_batches(
        parent_ids=parent_ids,
        num_tree_tokens_cpu=num_tree_tokens,
        spec_query_start_loc=spec_query_start_loc,
        num_spec_decodes=1,
    )

    assert prefix_rows == []
    assert batches[1] == [(0, 0, 0, 1)]
    assert batches[2] == [(1, 0, 1, 2), (2, 0, 1, 3)]


def test_sm70_qwen_gdn_spec_commit_route_is_compile_stable(
    monkeypatch,
    local_gdn_model,
):
    regular_builder = _create_gdn_builder(local_gdn_model)
    regular_meta = _build(
        regular_builder,
        BatchSpec(seq_lens=[40], query_lens=[1]),
    )

    class FakeSelf:
        auto_sm70_qwen_gdn_003_spec_core = False
        auto_sm70_qwen_gdn_spec_core = True
        auto_sm70_qwen_gdn_full_forward = False

    calls: list[str] = []

    def fake_spec_commit(
        mixed_qkv,
        b,
        a,
        core_attn_out,
        conv_state_cache,
        ssm_state_cache,
        non_spec_query_start_loc,
        non_spec_state_indices_tensor,
        spec_query_start_loc,
        spec_state_indices_tensor,
        spec_token_indx,
        non_spec_token_indx,
        spec_sequence_masks,
        num_accepted_tokens,
        spec_state_slot_selectors,
        layer_name,
    ):
        del (
            mixed_qkv,
            b,
            a,
            conv_state_cache,
            ssm_state_cache,
            non_spec_query_start_loc,
            non_spec_state_indices_tensor,
            spec_query_start_loc,
            spec_state_indices_tensor,
            spec_token_indx,
            non_spec_token_indx,
            spec_sequence_masks,
            num_accepted_tokens,
            spec_state_slot_selectors,
        )
        calls.append(str(layer_name))
        return core_attn_out

    def fail_fallback(*args, **kwargs):
        raise AssertionError("SPEC_CORE_OP route must stay on spec_commit")

    monkeypatch.setattr(
        torch.ops.vllm,
        "qwen_gdn_attention_core_spec_commit",
        fake_spec_commit,
        raising=False,
    )
    monkeypatch.setattr(
        torch.ops.vllm,
        "qwen_gdn_attention_core_standard",
        fail_fallback,
        raising=False,
    )

    mixed_qkv = torch.zeros(1, 8)
    b = torch.zeros(1, 2)
    a = torch.zeros(1, 2)
    core_attn_out = torch.zeros(1, 2, 4)
    empty_cache = torch.empty(0)

    with set_forward_context({"layer.0": regular_meta}, regular_builder.vllm_config):
        out = _qwen_gdn_run_recurrent_core(
            FakeSelf(),
            mixed_qkv=mixed_qkv,
            b=b,
            a=a,
            core_attn_out=core_attn_out,
            layer_name="layer.0",
            conv_state_cache=empty_cache,
            ssm_state_cache=empty_cache,
        )

    assert out is core_attn_out
    assert calls == ["layer.0"]


@pytest.mark.parametrize(
    "tokens,tp", [(t, 4) for t in (128, 1024, 1536, 4096, 8192)] + [(1024, 2)]
)
def test_sm70_native_gdn_prefill_wide_recurrence_cuda(tokens, tp):
    from vllm.platforms import current_platform

    if not (
        current_platform.is_cuda()
        and current_platform.is_device_capability(70)
        and qwen_gdn.flashnext_prefill_ops.has_sm70_flashnext_prefill_ops()
    ):
        pytest.skip("Requires the SM70 prefill extension")

    def operand(heads):
        return torch.randn(1, tokens, heads, 128, dtype=torch.float16, device="cuda")

    h, hv = 16 // tp, 32 // tp
    q = torch.nn.functional.normalize(operand(h).float(), dim=-1).half()
    k = torch.nn.functional.normalize(operand(h).float(), dim=-1).half()
    v = operand(hv)
    gate = -torch.rand(1, tokens, hv, device="cuda")
    beta = torch.rand_like(gate)
    state = torch.randn(2, hv, 128, 128, device="cuda") * 0.05
    op = torch.ops.vllm_sm70_fn_prefill.gdn_chunk_fwd_fused_sm70
    split = tokens // 2 - 1
    cu = torch.tensor([0, split, tokens], dtype=torch.int32, device="cuda")
    chunks = torch.tensor(
        [
            (req, tile)
            for req, length in enumerate((split, tokens - split))
            for tile in range((length + 63) // 64)
        ],
        dtype=torch.int32,
        device="cuda",
    )

    def setup(launch_op, q, k, v, gate, beta, state):
        a = torch.empty(1, tokens, v.shape[2], 64, device="cuda", dtype=torch.float16)
        p = torch.empty_like(a)
        g = torch.empty_like(gate)
        out = torch.empty_like(v)
        final = torch.empty_like(state)

        def launch():
            launch_op(
                q,
                k,
                v,
                a,
                p,
                g,
                gate,
                beta,
                state,
                cu,
                chunks,
                None,
                None,
                out,
                final,
                128**-0.5,
                True,
                True,
                False,
                True,
            )

        return launch, out, final

    operands = (q, k, v, gate, beta, state)
    if tp == 2:
        # The two K4/V8 groups are independent. Compare both output and state
        # to two launches of the existing TP4 instance with 16-column tiles.
        baseline = [
            setup(op, *(part.contiguous() for part in parts))
            for parts in zip(
                *(t.chunk(2, dim=2) for t in operands[:-1]),
                state.chunk(2, dim=1),
                strict=True,
            )
        ]
        target_op = op
    else:
        baseline = [setup(op, *operands)]
        target_op = torch.ops.vllm_sm70_fn_prefill.gdn_chunk_fwd_fused_wide_sm70
    wide = setup(target_op, *operands)
    for launch, _, _ in (wide, *baseline):
        launch()
    if tokens == 1024:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            wide[0]()
        wide[1].zero_()
        graph.replay()
    ref_out = torch.cat([out for _, out, _ in baseline], dim=2)
    ref_state = torch.cat([final for _, _, final in baseline], dim=1)
    torch.testing.assert_close(wide[1], ref_out, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(wide[2], ref_state, atol=2e-3, rtol=2e-3)
