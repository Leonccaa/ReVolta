# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU integration gates, not GPU arithmetic or endpoint performance evidence."""

from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.compilation.sm70_decode_graph import sm70_decode_graph_compilation
from vllm.config import set_current_vllm_config
from vllm.config.kernel import KernelConfig
from vllm.distributed import parallel_state
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.model_loader.reload import validate_weight_reload
from vllm.model_executor.model_loader.utils import process_weights_after_loading
from vllm.model_executor.model_loader.weight_utils import refresh_derived_weights
from vllm.models.qwen4_exp.nvidia import sm70_fp16_gemv as gemv
from vllm.models.qwen4_exp.nvidia import sm70_fp16_hc as hc
from vllm.models.qwen4_exp.nvidia import sm70_hc_prefill_peer as peer
from vllm.models.qwen4_exp.nvidia.hyperconnection import (
    GatedResidual,
    HyperConnectionConfig,
)
from vllm.models.qwen4_exp.nvidia.ops.hc import hc_gate_mix, hc_silu
from vllm.v1.worker.workspace import WorkspaceManager


@pytest.fixture(autouse=True)
def restore_precision_and_env_cache():
    backend = torch.backends.cuda.matmul
    names = (
        "allow_fp16_reduced_precision_reduction",
        "allow_bf16_reduced_precision_reduction",
        "allow_fp16_accumulation",
    )
    before = [getattr(backend, name) for name in names]
    envs.disable_envs_cache()
    yield
    for name, value in zip(names, before):
        setattr(backend, name, value)
    envs.disable_envs_cache()


@pytest.fixture
def config():
    return SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=("Qwen4ExpForCausalLM",),
            dtype=torch.float16,
            hf_text_config=SimpleNamespace(
                hidden_size=2560,
                num_hidden_layers=48,
                num_experts=512,
                num_experts_per_tok=10,
                moe_intermediate_size=640,
                hc_count=4,
                hc_lowrank=320,
                num_attention_heads=24,
                num_key_value_heads=2,
                indexer_head_dim=128,
                indexer_budget=2048,
                indexer_compress_ratio=4,
            ),
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=4, use_ubatching=False),
        speculative_config=None,
        kernel_config=KernelConfig(),
        is_speculative_draft=False,
    )


@pytest.mark.parametrize("rank", range(4))
def test_down_pack_preserves_bits_and_tp_ownership(rank):
    raw = torch.randint(-(2**15), 2**15, (336, 10240), dtype=torch.int16)
    packed = hc._pack_hc_batch_weight(raw.view(torch.float16), "down", rank)
    assert packed.shape == (3, 640, 2, 32, 8)
    restored = packed.permute(0, 3, 1, 2, 4).contiguous().view(96, 10240)
    assert torch.equal(restored[:88].view(torch.int16), raw[rank * 80 : rank * 80 + 88])
    assert not restored[88:].view(torch.int16).count_nonzero()
    if rank == 3:
        assert torch.equal(restored[80:84].view(torch.int16), raw[320:324])


@pytest.mark.parametrize("rank", range(4))
def test_up_pack_preserves_all_branch_bits(rank):
    raw = torch.randint(-(2**15), 2**15, (10240, 320), dtype=torch.int16)
    packed = hc._pack_hc_batch_weight(raw.view(torch.float16), "up", rank)
    assert packed.shape == (80, 20, 2, 4, 8, 8)
    restored = packed.permute(3, 0, 4, 1, 2, 5).contiguous().view(4, 640, 320)
    assert torch.equal(
        restored.view(torch.int16),
        raw.view(4, 2560, 320)[:, rank * 640 : (rank + 1) * 640],
    )


@pytest.mark.parametrize("dim,rank", [(2560, 320), (2048, 256)])
def test_replicated_pack_matches_mma_weight_indices(dim, rank):
    width = 4 * dim
    for source_rows in (rank, rank + 16):
        raw = torch.randint(-(2**15), 2**15, (source_rows, width), dtype=torch.int16)
        packed = hc._pack_hc_batch_weight(raw.view(torch.float16), "down", None)
        shape = (rank // 32 + 1, width // 16, 2, 32, 8)
        assert packed.shape == shape and packed.is_contiguous()
        tile, kg, half, col, element = torch.meshgrid(
            *(torch.arange(n) for n in shape), indexing="ij"
        )
        n = tile * 32 + col
        k = kg * 16 + half * 8 + element
        expected = raw[n.clamp(max=source_rows - 1), k].masked_fill(n >= source_rows, 0)
        assert torch.equal(packed.view(torch.int16), expected)

    raw = torch.randint(-(2**15), 2**15, (width, rank), dtype=torch.int16)
    packed = hc._pack_hc_batch_weight(raw.view(torch.float16), "up", None)
    up_shape = (dim // 8, rank // 16, 2, 4, 8, 8)
    assert packed.shape == up_shape and packed.is_contiguous()
    tile, kg, half, branch, col, element = torch.meshgrid(
        *(torch.arange(n) for n in up_shape), indexing="ij"
    )
    expected = raw[branch * dim + tile * 8 + col, kg * 16 + half * 8 + element]
    assert torch.equal(packed.view(torch.int16), expected)


@pytest.mark.parametrize(
    "shape,dtype,role,rank",
    [
        ((336, 10240), torch.float16, "down", -1),
        ((336, 10240), torch.float16, "down", 4),
        ((336, 10240), torch.float32, "down", 0),
        ((336, 10240), torch.float16, "up", 0),
        ((324, 10240), torch.float16, "down", 0),
        ((10240, 320), torch.float16, "other", 0),
    ],
)
def test_bad_packing_rejected(shape, dtype, role, rank):
    with pytest.raises(ValueError):
        hc._pack_hc_batch_weight(torch.empty(shape, dtype=dtype), role, rank)


def test_batch_contract_admits_mtp_and_rejects_ubatching(config, monkeypatch):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    assert gemv._batch_runtime_contract(config)
    config.speculative_config = SimpleNamespace(method="mtp", num_speculative_tokens=4)
    assert gemv._exact_runtime_contract(config)  # Existing M1/MTP contract.
    assert gemv._batch_runtime_contract(config)
    config.speculative_config = None
    config.parallel_config.use_ubatching = True
    assert not gemv._batch_runtime_contract(config)
    config.parallel_config.use_ubatching = False
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    assert not gemv._batch_runtime_contract(config)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    config.parallel_config.tensor_parallel_size = 2
    assert gemv._batch_runtime_contract(config)


def test_full_precision_also_applies_to_control(config, monkeypatch):
    monkeypatch.setenv("VLLM_SM70_QWEN38_FP16_GEMV", "0")
    monkeypatch.setenv("VLLM_SM70_QWEN38_BATCH_FASTPATH", "0")
    monkeypatch.setattr(gemv.current_platform, "is_device_capability", lambda _: True)
    backend = torch.backends.cuda.matmul
    backend.allow_fp16_reduced_precision_reduction = True
    backend.allow_bf16_reduced_precision_reduction = True
    backend.allow_fp16_accumulation = True
    gemv.enable_qwen38_sm70_fp16_gemv(torch.nn.Module(), torch.float16, config)
    assert not backend.allow_fp16_reduced_precision_reduction
    assert not backend.allow_bf16_reduced_precision_reduction
    assert not backend.allow_fp16_accumulation


@pytest.mark.parametrize("enabled", (False, True))
def test_nomtp_policy_does_not_overwrite_explicit_mtp_policy(
    config, monkeypatch, enabled
):
    config.speculative_config = SimpleNamespace(method="mtp", num_speculative_tokens=4)
    monkeypatch.setenv("VLLM_SM70_QWEN38_FP16_GEMV", "0")
    monkeypatch.setattr(gemv.current_platform, "is_device_capability", lambda _: True)
    backend = torch.backends.cuda.matmul
    for name in (
        "allow_fp16_reduced_precision_reduction",
        "allow_bf16_reduced_precision_reduction",
        "allow_fp16_accumulation",
    ):
        # Assigned directly: these properties live outside the instance
        # __dict__, which monkeypatch cannot undo. The autouse fixture
        # restores them.
        setattr(backend, name, enabled)
    gemv.enable_qwen38_sm70_fp16_gemv(torch.nn.Module(), torch.float16, config)
    assert backend.allow_fp16_reduced_precision_reduction == enabled
    assert backend.allow_bf16_reduced_precision_reduction == enabled
    assert backend.allow_fp16_accumulation == enabled


@pytest.mark.parametrize("chain_rows", [None, 32])
@pytest.mark.parametrize("tp", [1, 2, 4, 8])
@pytest.mark.parametrize("enabled", [False, True])
def test_hc_loader_tags_only_when_admitted(
    config, monkeypatch, enabled, tp, chain_rows
):
    # The Qwen3.8 batch chain carries four shard packs; other TP sizes keep
    # dense HC.
    config.parallel_config.tensor_parallel_size = tp
    if chain_rows is not None:
        config.kernel_config.sm70_hc_chain_max_rows = chain_rows
    limit = config.kernel_config.sm70_hc_chain_max_rows
    monkeypatch.setattr(hc, "_qwen38_chain_max_rows", hc._qwen38_chain_max_rows)
    monkeypatch.setenv("VLLM_SM70_QWEN38_FUSED_HC_FP16", "1")
    monkeypatch.setenv("VLLM_SM70_QWEN38_BATCH_FASTPATH", str(int(enabled)))
    enabled = enabled and tp == 4
    monkeypatch.setenv("VLLM_SM70_QWEN4_EXP_ONLINE_QPN8", "0")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    monkeypatch.setattr(hc.current_platform, "is_device_capability", lambda _: True)
    module = torch.nn.Module()
    module.use_combine, module.lora_rank = True, 320
    module.hc_count, module.hidden_size = 4, 2560
    for name in ("input_mix_weight_down_block_inject", "input_mix_weight_up"):
        layer = torch.nn.Module()
        layer.quant_method = UnquantizedLinearMethod()
        module.add_module(name, layer)
    workspace = WorkspaceManager(torch.device("cpu"))
    monkeypatch.setattr(hc, "current_workspace_manager", lambda: workspace)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    hc.enable_qwen38_sm70_fp16_fused_hc(module, torch.float16, config)
    assert module._sm70_qwen38_fp16_fused_hc
    # The batch HC workspace for the configured chain limit (48 rows by
    # default) is reserved at load time: 9600 bytes per row.
    assert hc._qwen38_chain_max_rows == limit
    reserved = workspace._workspace_size_bytes(workspace._current_workspaces[0])
    assert reserved == (9600 * limit if enabled else 0)
    for role, layer in zip(("down", "up"), module.children()):
        assert hasattr(layer, "_sm70_qwen38_hc_batch_role") == enabled
        if enabled:
            assert layer._sm70_qwen38_hc_batch_role == role
            assert isinstance(layer.quant_method, gemv.Qwen38SM70FP16LinearMethod)
        else:
            assert type(layer.quant_method) is UnquantizedLinearMethod


@pytest.mark.parametrize("rows", [1, 2, 3, 8, 16, 17])
@pytest.mark.parametrize("dim", [2560, 2048])
def test_cpu_rejected_and_fake_shapes(rows, dim, monkeypatch):
    monkeypatch.setenv("VLLM_SM70_QWEN38_BATCH_FASTPATH", "1")
    x = torch.empty(rows, 4 * dim, dtype=torch.float16)
    assert not hc._batch_runtime_ok(x, None, None)
    fake = hc._qwen38_sm70_fp16_fused_hc_fake(x, x, x, x, x)
    assert [tuple(t.shape) for t in fake] == [(rows, dim), (rows, 4)]


def test_qwen4_hc_loader_keeps_full_unpacked_weights(config, monkeypatch):
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(rank_in_group=1, world_size=4)
    )
    monkeypatch.setattr(hc.current_platform, "is_device_capability", lambda _: True)
    monkeypatch.setenv("VLLM_SM70_QWEN38_BATCH_FASTPATH", "1")
    monkeypatch.setenv("VLLM_SM70_QWEN38_FUSED_HC_FP16", "0")
    module = GatedResidual(
        HyperConnectionConfig(hidden_size=2048, hc_lowrank=256, params_dtype=torch.half)
    )
    hc.enable_qwen38_sm70_fp16_fused_hc(module, torch.float16, config)
    assert not getattr(module, "_sm70_qwen38_fp16_fused_hc", False)

    monkeypatch.setenv("VLLM_SM70_QWEN38_FUSED_HC_FP16", "1")
    hc.enable_qwen38_sm70_fp16_fused_hc(module, torch.float16, config)
    assert module._sm70_qwen38_fp16_fused_hc
    down = module.input_mix_weight_down_block_inject
    up = module.input_mix_weight_up
    assert module.pad_size == 12
    assert down.weight.shape == (272, 8192) and up.weight.shape == (8192, 256)
    for layer in (down, up):
        assert type(layer.quant_method) is UnquantizedLinearMethod
        assert not hasattr(layer, "_sm70_qwen38_hc_batch_role")


@pytest.fixture
def replicated_hc_runtime(monkeypatch):
    monkeypatch.setenv("VLLM_SM70_QWEN38_BATCH_FASTPATH", "1")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    monkeypatch.setattr(
        torch.backends.cuda,
        "matmul",
        SimpleNamespace(
            allow_fp16_reduced_precision_reduction=False, allow_fp16_accumulation=False
        ),
    )
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    ctx = SimpleNamespace(is_uniform_decode=True, additional_kwargs={})
    monkeypatch.setattr(hc, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(hc, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return ctx


@pytest.mark.parametrize("dim,rank", [(2560, 320), (2048, 256)])
@pytest.mark.parametrize("rows", [1, 2, 16, 17, 19, 20, 21, 24, 32, 48, 64, 65])
def test_replicated_hc_admission_and_fake(rows, dim, rank, replicated_hc_runtime):
    x = torch.empty((rows, 4 * dim), device="meta", dtype=torch.float16)
    down = x.new_empty((rank // 32 + 1, dim // 4, 2, 32, 8))
    up = x.new_empty((dim // 8, rank // 16, 2, 4, 8, 8))
    # Row capacity of the native operator: 64 for Qwen4, 20 for Flash-Next.
    expected = 2 <= rows <= (64 if dim == 2048 else 20)
    assert hc._replicated_runtime_ok(x, down, up, True) == expected
    assert not hc._replicated_runtime_ok(x, down, up, False)
    assert not hc._replicated_runtime_ok(x, down[:3], up, True)
    fake = torch.ops.vllm.qwen38_sm70_fp16_fused_hc(x, x, x, down, up, True)
    assert tuple(t.shape for t in fake) == ((rows, dim), (rows, 4))
    mixer = torch.ops.vllm.qwen38_sm70_fp16_fused_hc_no_combine(x, x, x, down, up)
    assert mixer.shape == (rows, dim)
    # Decode batches that are not uniform take the same route.
    replicated_hc_runtime.is_uniform_decode = False
    assert hc._replicated_runtime_ok(x, down, up, True) == expected
    # An eager batch with prefill rows keeps the prefill projection.
    replicated_hc_runtime.additional_kwargs["qsa_has_prefill"] = True
    assert not hc._replicated_runtime_ok(x, down, up, True)


@pytest.mark.skipif(
    torch.cuda.is_available(),
    reason="drives the dispatch with CPU tensors; on a CUDA host the custom "
    "operators register for CUDA only",
)
@pytest.mark.parametrize(
    "method,opt_in,rows",
    [
        ("mtp", False, 4),
        ("mtp", True, 4),
        ("dflash", True, 8),
        ("mtp", True, 17),
        ("mtp", True, 24),
        ("mtp", True, 32),
        ("dflash", True, 48),
        ("mtp", True, 64),
    ],
)
@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_qwen4_replicated_hc_loader_and_dispatch(
    config, monkeypatch, replicated_hc_runtime, method, opt_in, rows, tp
):
    # The replicated packs need no TP transport, so every TP size admits them;
    # without them HC stays dense.
    config.speculative_config = SimpleNamespace(method=method)
    config.parallel_config.tensor_parallel_size = tp
    group = SimpleNamespace(
        rank_in_group=tp - 1,
        world_size=tp,
        device_communicator=SimpleNamespace(ca_comm=None),
    )
    monkeypatch.setattr(parallel_state, "_TP", group)
    monkeypatch.setattr(hc.current_platform, "is_device_capability", lambda _: True)
    monkeypatch.setattr(hc.current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(hc, "use_sm70_decode_graph_semantics", lambda: True)
    monkeypatch.setenv("VLLM_SM70_QWEN38_FUSED_HC_FP16", "1")
    monkeypatch.setenv("VLLM_SM70_MTP_HC_BATCH", "1")
    monkeypatch.setenv("VLLM_SM70_QWEN38_HC_REPLICATED", str(int(opt_in)))
    monkeypatch.setenv("VLLM_SM70_QWEN38_HC_PREFER_REPLICATED", "0")
    monkeypatch.setenv("VLLM_SM70_QWEN4_EXP_ONLINE_QPN8", "0")
    monkeypatch.setattr(ops, "supports_sm70_qwen38_hc_batch", lambda: True)
    monkeypatch.setattr(ops, "supports_sm70_qwen38_hc_replicated", lambda: True)
    workspace = WorkspaceManager(torch.device("cpu"))
    monkeypatch.setattr(hc, "current_workspace_manager", lambda: workspace)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.ops.vllm, "qwen4_exp_hc_silu", lambda p, _: p)
    monkeypatch.setattr(
        torch.ops.vllm, "qwen4_exp_hc_gate_mix", lambda x, g, n: x[:, : x.shape[1] // n]
    )
    calls = []

    def run(x, down, up, partials, lora, block, injection):
        m = x.shape[0]
        calls.append((down, up))
        assert (partials.shape, partials.dtype) == ((16, m, 288), torch.float32)
        assert lora.shape == (m, 256)
        if m > 16:
            assert partials.untyped_storage().data_ptr() == (
                lora.untyped_storage().data_ptr()
            )
        block.fill_(1)
        injection.fill_(2)

    monkeypatch.setattr(ops, "sm70_qwen38_hc_replicated", run)
    config_hc = HyperConnectionConfig(
        hidden_size=2048, hc_lowrank=256, params_dtype=torch.half
    )
    for combined in (True, False):
        module = GatedResidual(config_hc, use_combine=combined)
        hc.enable_qwen38_sm70_fp16_fused_hc(module, torch.float16, config)
        down = (
            module.input_mix_weight_down_block_inject
            if combined
            else module.input_mix_weight_down
        )
        up = module.input_mix_weight_up
        for layer in (down, up):
            assert hasattr(layer, "_sm70_qwen38_hc_batch_role") == opt_in
            layer.quant_method.process_weights_after_loading(layer)
            assert layer.weight.untyped_storage().nbytes() > 0
        workspace.lock()
        x = torch.zeros(rows, 8192, dtype=torch.float16)
        block, injection = module._project(x)
        assert block.shape == (rows, 2048)
        assert (injection is not None) == combined
        if opt_in:
            assert calls[-1][0] is down._sm70_qwen38_hc_batch_packed
            assert calls[-1][1] is up._sm70_qwen38_hc_batch_packed
            assert torch.all(block == 1)
            if combined:
                assert torch.all(injection == 2)
    assert len(calls) == 2 * int(opt_in)


@pytest.mark.skipif(
    not (
        torch.cuda.is_available() and hc.current_platform.is_device_capability((7, 0))
    ),
    reason="CUDA SM70 required",
)
@torch.inference_mode()
@pytest.mark.parametrize("rows", [1, 2, 5, 8, 10, 16, 20, 40])
def test_qwen4_tp2_replicated_hc_matches_dense(config, monkeypatch, rows):
    # TP2 per-rank HC weights equal TP4's (fully replicated), so one GPU runs
    # the TP2 loader and dispatch; 5, 10, 20 and 40 are MTP4 verify batches.
    # One row (MTP follow-up drafts) is not a batch: the combined HC and the
    # final mixer take the single-row Triton kernels, as at TP4.
    config.speculative_config = SimpleNamespace(method="mtp")
    config.parallel_config.tensor_parallel_size = 2
    group = SimpleNamespace(
        rank_in_group=1,
        world_size=2,
        device_communicator=SimpleNamespace(ca_comm=None),
    )
    monkeypatch.setattr(parallel_state, "_TP", group)
    monkeypatch.setattr(hc, "use_sm70_decode_graph_semantics", lambda: True)
    ctx = SimpleNamespace(is_uniform_decode=True, additional_kwargs={})
    monkeypatch.setattr(hc, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(hc, "get_forward_context", lambda: ctx)
    for name, value in (
        ("VLLM_SM70_QWEN38_FUSED_HC_FP16", "1"),
        ("VLLM_SM70_QWEN38_BATCH_FASTPATH", "1"),
        ("VLLM_SM70_QWEN38_HC_PREFER_REPLICATED", "1"),
        ("VLLM_SM70_MTP_HC_BATCH", "1"),
        ("VLLM_SM70_QWEN4_EXP_ONLINE_QPN8", "0"),
        ("VLLM_BATCH_INVARIANT", "0"),
    ):
        monkeypatch.setenv(name, value)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    workspace = WorkspaceManager(torch.device("cuda"))
    monkeypatch.setattr(hc, "current_workspace_manager", lambda: workspace)
    calls = []
    native = ops.sm70_qwen38_hc_replicated

    def spy(*args):
        calls.append(args[0].shape[0])
        native(*args)

    monkeypatch.setattr(ops, "sm70_qwen38_hc_replicated", spy)
    torch.manual_seed(20261205 + rows)
    # The magnitudes of the single-row test, so a broken projection shows.
    x = (torch.randn(rows, 8192, device="cuda") * 0.5).half()
    config_hc = HyperConnectionConfig(
        hidden_size=2048, hc_lowrank=256, params_dtype=torch.half
    )
    # At one row only the final mixer (no combine) changes route at TP2.
    for combined in (False,) if rows == 1 else (True, False):
        module = GatedResidual(config_hc, use_combine=combined).cuda()
        down = (
            module.input_mix_weight_down_block_inject
            if combined
            else module.input_mix_weight_down
        )
        up = module.input_mix_weight_up
        down.weight.copy_(torch.randn_like(down.weight).mul_(0.02))
        down.weight[260:] = 0
        up.weight.copy_(torch.randn_like(up.weight).mul_(0.02))
        hc.enable_qwen38_sm70_fp16_fused_hc(module, torch.float16, config)
        for layer in (down, up):
            assert layer._sm70_qwen38_hc_batch_concurrent
            layer.quant_method.process_weights_after_loading(layer)
        # Replicated packs, not the TP4 shard packs.
        assert down._sm70_qwen38_hc_batch_packed.shape == (9, 512, 2, 32, 8)
        assert up._sm70_qwen38_hc_batch_packed.shape == (256, 16, 2, 4, 8, 8)
        before = len(calls)
        actual = module._project(x)
        assert calls[before:] == ([] if rows == 1 else [rows])
        if rows == 1:
            dense_lora = hc_silu(F.linear(x, down.weight), 4)
            expected = (hc_gate_mix(x, F.linear(dense_lora, up.weight), 4), None)
        elif combined:
            expected = hc._qwen38_sm70_fp16_fused_hc(x, down.weight, up.weight)
        else:
            expected = (
                hc._qwen38_sm70_fp16_fused_hc_no_combine(
                    x, down.weight, up.weight, None, None
                ),
                None,
            )
        assert len(calls) == before + (0 if rows == 1 else 1)
        for output, reference in zip(actual, expected):
            if reference is None:
                assert output is None
                continue
            torch.testing.assert_close(output, reference, rtol=0.003, atol=0.003)
        if rows > 1:
            # The comparison catches a broken up projection.
            up._sm70_qwen38_hc_batch_packed.zero_()
            broken = module._project(x)[0]
            assert not torch.allclose(broken, expected[0], rtol=0.003, atol=0.003)


def test_qwen4_hc_matches_dense(monkeypatch):
    if hc.current_platform.is_cuda() and hc.current_platform.is_device_capability(
        (7, 0)
    ):
        device = "cuda"
    elif hc.triton.knobs.runtime.interpret:
        device = "cpu"
    else:
        pytest.skip("Requires SM70 or the Triton interpreter")
    generator = torch.Generator(device=device).manual_seed(7)

    def randn(shape, scale):
        return torch.randn(
            shape, generator=generator, device=device, dtype=torch.float16
        ).mul_(scale)

    x = randn((1, 8192), 0.5)
    down = randn((272, 8192), 0.02)
    up = randn((8192, 256), 0.02)
    projected = F.linear(x, down)
    lora = hc_silu(projected[:, :256], 4)
    reference = hc_gate_mix(x, F.linear(lora, up), 4), projected[:, 256:260]

    if device == "cpu":
        dense = torch.ops.vllm.qwen38_sm70_fp16_fused_hc(x, down, up)
        for output, expected in zip(dense, reference):
            assert output.is_contiguous()
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
        monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    actual = torch.ops.vllm.qwen38_sm70_fp16_fused_hc(x, down, up)
    for output, expected in zip(actual, reference):
        torch.testing.assert_close(output, expected, rtol=2e-3, atol=2e-4)


def test_packed_hc_survives_fake_export():
    class HC(torch.nn.Module):
        def forward(self, x, down, up, packed_down, packed_up):
            return torch.ops.vllm.qwen38_sm70_fp16_fused_hc(
                x, down, up, packed_down, packed_up
            )

    args = tuple(
        torch.empty(shape, device="meta", dtype=torch.float16)
        for shape in (
            (2, 10240),
            (336, 10240),
            (10240, 320),
            (3, 640, 2, 32, 8),
            (80, 20, 2, 4, 8, 8),
        )
    )
    exported = torch.export.export(HC(), args)
    calls = [
        node
        for node in exported.graph.nodes
        if node.target == torch.ops.vllm.qwen38_sm70_fp16_fused_hc.default
    ]
    assert len(calls) == 1 and len(calls[0].args) == 5


def test_hc_fusion_never_bypasses_adapter_or_quantized_forward(monkeypatch):
    monkeypatch.setattr(hc, "use_sm70_decode_graph_semantics", lambda: True)
    calls = []

    def record(*args):
        calls.append(args)
        return args[0], args[0]

    monkeypatch.setattr(
        torch.ops.vllm,
        "qwen38_sm70_fp16_fused_hc",
        record,
    )

    def plain(shape):
        layer = object.__new__(LinearBase)
        torch.nn.Module.__init__(layer)
        layer.weight = torch.nn.Parameter(
            torch.empty(shape, dtype=torch.float16, device="meta")
        )
        layer.quant_method = UnquantizedLinearMethod()
        return layer

    down, up = plain((336, 10240)), plain((10240, 320))
    x = torch.empty(1, 10240, dtype=torch.float16, device="meta")
    assert hc.maybe_apply_qwen38_sm70_fp16_fused_hc(down, up, x, True) is not None
    assert len(calls) == 1
    wrapped = torch.nn.Module()
    wrapped.weight, wrapped.quant_method = down.weight, down.quant_method
    wrapped.base_layer = down
    assert hc.maybe_apply_qwen38_sm70_fp16_fused_hc(wrapped, up, x, True) is None
    down.quant_method = object()
    assert hc.maybe_apply_qwen38_sm70_fp16_fused_hc(down, up, x, True) is None
    assert len(calls) == 1


@pytest.mark.parametrize("rows", [2, 16, 17, 24, 32, 40, 41, 48])
def test_admitted_hc_selects_fused_native_output(monkeypatch, rows):
    from vllm.distributed import parallel_state

    calls = []
    communicator = SimpleNamespace(
        can_sm70_qwen38_hc_batch=lambda x: True,
        sm70_qwen38_hc_batch=lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    monkeypatch.setattr(hc, "_batch_runtime_ok", lambda *args: True)
    monkeypatch.setattr(
        parallel_state,
        "get_tp_group",
        lambda: SimpleNamespace(
            device_communicator=SimpleNamespace(ca_comm=communicator)
        ),
    )
    workspace = WorkspaceManager(torch.device("cpu"))
    monkeypatch.setattr(hc, "current_workspace_manager", lambda: workspace)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    x = torch.empty(rows, 10240, dtype=torch.float16)
    block, injection = hc._qwen38_sm70_fp16_fused_hc(
        x, x, x, x, x, concurrent_batch=True
    )
    assert calls[0][1] == {
        "round_down_partials": False,
        "cooperative": False,
        "full_unroll": False,
        "fused_chain": True,
    }
    partials, lora, local = calls[0][0][3:6]
    assert (partials.shape, partials.dtype) == ((20, rows, 96), torch.float32)
    assert lora.shape == (rows, 320) and local.shape == (rows, 640)
    # Rows above 16 take the load-time workspace, not a fresh allocation.
    shared = {t.untyped_storage().data_ptr() for t in (partials, lora, local)}
    assert (len(shared) == 1) == (rows > 16)
    assert calls[0][0][6] is block and calls[0][0][7] is injection
    assert block.shape == (rows, 2560) and injection.shape == (rows, 4)


@pytest.mark.parametrize("rows", [1, 2, 16, 17, 24, 32, 40, 41, 48, 49, 64, 65])
@pytest.mark.parametrize("max_rows", [None, 32, 64])
def test_flash_next_batch_hc_rows(rows, max_rows, replicated_hc_runtime, monkeypatch):
    if max_rows is not None:
        monkeypatch.setattr(hc, "_qwen38_chain_max_rows", max_rows)
    limit = max_rows or KernelConfig().sm70_hc_chain_max_rows
    x = torch.empty((rows, 10240), device="meta", dtype=torch.float16)
    down = x.new_empty((3, 640, 2, 32, 8))
    up = x.new_empty((80, 20, 2, 4, 8, 8))
    assert hc._batch_runtime_ok(x, down, up, True) == (2 <= rows <= limit)
    # Decode batches that are not uniform take the same route.
    replicated_hc_runtime.is_uniform_decode = False
    assert hc._batch_runtime_ok(x, down, up, True) == (2 <= rows <= limit)
    # An eager batch with prefill rows keeps the prefill projection.
    replicated_hc_runtime.additional_kwargs["qsa_has_prefill"] = True
    assert not hc._batch_runtime_ok(x, down, up, True)
    # The chain packs are not replicated packs.
    assert not hc._replicated_runtime_ok(x, down, up, True)


@pytest.mark.parametrize("rows", [1, 2, 16, 17, 32, 41, 64, 65])
def test_flash_next_batch_hc_communicator_rows(monkeypatch, rows):
    from vllm.distributed.device_communicators import custom_all_reduce as car

    ca = car.CustomAllreduce.__new__(car.CustomAllreduce)
    ca.disabled = False
    ca.world_size = 4
    ca.fully_connected = True
    ca.sm70_tp4_push_buffer_ptrs = [0, 0, 0, 0]
    ca._ptr = 0
    monkeypatch.setattr(car.ops, "supports_sm70_qwen38_hc_batch", lambda: True)
    x = torch.empty((rows, 10240), device="meta", dtype=torch.float16)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    assert ca.can_sm70_qwen38_hc_batch(x) == (2 <= rows <= 64)


@pytest.mark.parametrize(
    "role,shape",
    [
        ("mlp.gate", (512, 2560)),
        ("linear_attn.out_proj", (2560, 1536)),
    ],
)
@pytest.mark.parametrize("policy", ("normal", "disabled", "mtp", "ubatch", "invariant"))
def test_dense_loader_permission_respects_batch_contract(
    config, monkeypatch, role, shape, policy
):
    class Dense(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.empty(shape, device="meta"))
            self.prefix = "model.layers.0." + role
            self.quant_method = UnquantizedLinearMethod()

    monkeypatch.setattr(gemv, "LinearBase", Dense)
    monkeypatch.setattr(gemv.current_platform, "is_device_capability", lambda _: True)
    monkeypatch.setenv("VLLM_SM70_QWEN38_FP16_GEMV", "1")
    monkeypatch.setenv("VLLM_SM70_QWEN4_EXP_ONLINE_QPN8", "0")
    monkeypatch.setenv(
        "VLLM_SM70_QWEN38_BATCH_FASTPATH", str(int(policy != "disabled"))
    )
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", str(int(policy == "invariant")))
    if policy == "mtp":
        config.speculative_config = SimpleNamespace(
            method="mtp", num_speculative_tokens=4
        )
    if policy == "ubatch":
        config.parallel_config.use_ubatching = True
    layer = Dense()
    gemv.enable_qwen38_sm70_fp16_gemv(layer, torch.float16, config)
    assert layer._sm70_qwen38_dense_batch == (policy in ("normal", "mtp"))


def test_mtp_dense_batch_honors_explicit_fp16_accumulation(monkeypatch):
    monkeypatch.setenv("VLLM_SM70_QWEN38_BATCH_FASTPATH", "1")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    monkeypatch.setattr(gemv.current_platform, "is_device_capability", lambda _: True)
    x = SimpleNamespace(
        shape=(5, 1536),
        ndim=2,
        dtype=torch.float16,
        is_cuda=True,
        device="cuda:0",
        stride=lambda: (1536, 1),
        data_ptr=lambda: 16,
    )
    weight = SimpleNamespace(
        shape=(2560, 1536),
        ndim=2,
        dtype=torch.float16,
        is_cuda=True,
        device="cuda:0",
        stride=lambda: (1536, 1),
        data_ptr=lambda: 16,
    )
    # Assigned directly; the autouse fixture restores them.
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    assert gemv._can_use_dense_batch(x, weight, "model.layers.0.linear_attn.out_proj")
    torch.backends.cuda.matmul.allow_fp16_accumulation = True
    assert not gemv._can_use_dense_batch(
        x, weight, "model.layers.0.linear_attn.out_proj"
    )


def test_qwen4_final_mixer_single_row_matches_dense(monkeypatch):
    if hc.current_platform.is_cuda() and hc.current_platform.is_device_capability(
        (7, 0)
    ):
        device = "cuda"
    elif hc.triton.knobs.runtime.interpret:
        device = "cpu"
        monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    else:
        pytest.skip("Requires SM70 or the Triton interpreter")
    generator = torch.Generator(device=device).manual_seed(11)

    def randn(shape, scale):
        return torch.randn(
            shape, generator=generator, device=device, dtype=torch.float16
        ).mul_(scale)

    x = randn((1, 8192), 0.5)
    down = randn((256, 8192), 0.02)
    up = randn((8192, 256), 0.02)
    reference = hc_gate_mix(x, F.linear(hc_silu(F.linear(x, down), 4), up), 4)
    packed_down = x.new_empty((9, 512, 2, 32, 8))
    packed_up = x.new_empty((256, 16, 2, 4, 8, 8))
    actual = torch.ops.vllm.qwen38_sm70_fp16_fused_hc_no_combine(
        x, down, up, packed_down, packed_up
    )
    assert actual.shape == (1, 2048)
    torch.testing.assert_close(actual, reference, rtol=2e-3, atol=2e-4)


@pytest.mark.parametrize("hc_ll", [False, True])
def test_hc_ll_blocks_replicated_packs(monkeypatch, hc_ll):
    group = SimpleNamespace(
        rank_in_group=0, world_size=4, device_communicator=SimpleNamespace(ca_comm=None)
    )
    monkeypatch.setattr(parallel_state, "_TP", group)
    monkeypatch.setattr(hc, "get_tp_hc_ll", lambda: object() if hc_ll else None)
    monkeypatch.setattr(ops, "supports_sm70_qwen38_hc_replicated", lambda: True)
    monkeypatch.setenv("VLLM_SM70_QWEN38_HC_PREFER_REPLICATED", "1")
    monkeypatch.setattr(
        torch.backends.cuda,
        "matmul",
        SimpleNamespace(allow_fp16_reduced_precision_reduction=False),
    )
    # An admitted HC LL owns the shard packs of both HC widths.
    assert hc._use_replicated_hc_batch() is not hc_ll


@pytest.fixture
def qwen4_single_copy(config, monkeypatch):
    config.speculative_config = SimpleNamespace(method="mtp", num_speculative_tokens=4)
    config.parallel_config.tensor_parallel_size = 2
    config.kernel_config.sm70_hc_down_fixed_order = True
    config.kernel_config.sm70_hc_single_copy = True
    monkeypatch.setattr(
        parallel_state,
        "_TP",
        SimpleNamespace(
            rank_in_group=1,
            world_size=2,
            device_communicator=SimpleNamespace(ca_comm=None),
        ),
    )
    for name, value in (
        ("VLLM_SM70_QWEN38_FUSED_HC_FP16", "1"),
        ("VLLM_SM70_QWEN38_BATCH_FASTPATH", "1"),
        ("VLLM_SM70_QWEN38_HC_PREFER_REPLICATED", "1"),
        ("VLLM_SM70_QWEN38_HC_REPLICATED", "0"),
        ("VLLM_SM70_MTP_HC_BATCH", "1"),
        ("VLLM_SM70_QWEN38_DUAL_COMPILE", "1"),
        ("VLLM_SM70_QWEN4_EXP_ONLINE_QPN8", "0"),
        ("VLLM_BATCH_INVARIANT", "0"),
    ):
        monkeypatch.setenv(name, value)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    ctx = SimpleNamespace(is_uniform_decode=True, additional_kwargs={})
    monkeypatch.setattr(hc, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(hc, "get_forward_context", lambda: ctx)
    return config, ctx


def _build_hc_for_single_copy(config, device, combined, *, dim=2048):
    with set_current_vllm_config(config), torch.device(device):
        module = GatedResidual(
            HyperConnectionConfig(
                hidden_size=dim, hc_lowrank=dim // 8, params_dtype=torch.half
            ),
            use_combine=combined,
            prefix="test.hc",
        )
    layers = (
        module.input_mix_weight_down_block_inject
        if combined
        else module.input_mix_weight_down,
        module.input_mix_weight_up,
    )
    hc.enable_qwen38_sm70_fp16_fused_hc(module, torch.float16, config)
    return module, layers


def _load_hc_for_single_copy(module, layers, device, weights):
    for layer, weight in zip(layers, weights):
        layer.weight.weight_loader(layer.weight, weight)
    process_weights_after_loading(
        module, SimpleNamespace(quantization=None), torch.device(device)
    )


def _assert_projection_bits(actual, expected):
    for output, reference in zip(actual, expected):
        if reference is None:
            assert output is None
        else:
            assert torch.equal(output.view(torch.int16), reference.view(torch.int16))


@pytest.fixture
def cpu_hc_single_copy(monkeypatch):
    if torch.cuda.is_available():
        pytest.skip("CPU custom operators required")
    monkeypatch.setattr(hc.current_platform, "is_device_capability", lambda _: True)
    monkeypatch.setattr(hc.current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(ops, "supports_sm70_qwen38_hc_batch", lambda: True)
    monkeypatch.setattr(ops, "supports_sm70_qwen38_hc_replicated", lambda: True)
    workspace = WorkspaceManager(torch.device("cpu"))
    monkeypatch.setattr(hc, "current_workspace_manager", lambda: workspace)
    return workspace


@torch.inference_mode()
@pytest.mark.parametrize("combined", [True, False])
def test_qwen4_hc_single_copy_fallbacks(
    qwen4_single_copy, cpu_hc_single_copy, monkeypatch, combined
):
    config, ctx = qwen4_single_copy
    # Batches with prefill rows take the fallback projections at any size.
    ctx.is_uniform_decode = False
    ctx.additional_kwargs["qsa_has_prefill"] = True
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    module, layers = _build_hc_for_single_copy(config, "cpu", combined)
    with monkeypatch.context() as mp:
        mp.setattr(config.kernel_config, "sm70_hc_single_copy", False)
        reference, reference_layers = _build_hc_for_single_copy(config, "cpu", combined)
    weights = {
        layer.weight.shape: torch.randn_like(layer.weight).mul_(0.02)
        for layer in layers
    }
    _load_hc_for_single_copy(reference, reference_layers, "cpu", weights.values())
    _load_hc_for_single_copy(module, layers, "cpu", weights.values())
    x = torch.randn((65, 8192), dtype=torch.float16)
    one = x[:1]
    mixed = x[:64]

    # Execute the allgather dispatch with a local implementation of its native
    # projection and collective. Check the actual up weight at the consumer.
    def up_mix(out, x, lora, weight):
        assert torch.equal(
            weight.view(torch.int16), weights[weight.shape].view(torch.int16)
        )
        out.copy_(hc_gate_mix(x, F.linear(lora, weight), 4))

    def split(lora, injection, projected):
        lora.copy_(hc_silu(projected[:, :256], 4))
        injection.copy_(projected[:, 256:260])

    monkeypatch.setattr(
        torch.ops,
        "vllm_sm70_fn_prefill",
        SimpleNamespace(hc_up_gate_mix_h2048=up_mix, hc_split_silu_h256=split),
    )
    monkeypatch.setattr(peer, "sp_all_gather", lambda block: block.repeat(4, 1))

    def projections(module, layers):
        down, up = layers
        module.prepare_sm70_hc_prefill_projection()
        assert module._sm70_hc_prefill_gathers == combined
        results = [module._project(x), module._project(x, hc_sp=True)]
        if combined:
            fixed = hc.maybe_apply_sm70_hc_prefill_down(down, x)
            assert fixed is not None
            results.append(fixed)
            down._sm70_hc_down_fixed_order = False
            results += [module._project(x), module._project(x, hc_sp=True)]
            down._sm70_hc_down_fixed_order = True
        with sm70_decode_graph_compilation():
            results += [module._project(one), module._project(mixed)]
            # Exercise the ordinary GEMV method even when the pair is fused.
            results += [(down(one), None), (up(one[:, :256].contiguous()), None)]
        return results

    cpu_hc_single_copy.lock()
    for layer in layers:
        assert layer.weight.untyped_storage().nbytes() == 0
        packed = layer._sm70_qwen38_hc_batch_packed
        weight = hc.restore_qwen4_hc_weight(packed, layer.weight.shape[0])
        assert weight.is_contiguous()
        assert torch.equal(
            weight.view(torch.int16), weights[weight.shape].view(torch.int16)
        )
    for actual, expected in zip(
        projections(module, layers), projections(reference, reference_layers)
    ):
        _assert_projection_bits(actual, expected)
    with pytest.raises(NotImplementedError, match="single-copy SM70 Qwen4 HC"):
        validate_weight_reload(module)
    with pytest.raises(NotImplementedError, match="single-copy SM70 Qwen4 HC"):
        refresh_derived_weights(module)


@torch.inference_mode()
@pytest.mark.parametrize(
    "disabled", ["QWEN38_HC_PREFER_REPLICATED", "QWEN38_BATCH_FASTPATH", "MTP_HC_BATCH"]
)
def test_qwen4_hc_single_copy_disabled(
    qwen4_single_copy, cpu_hc_single_copy, monkeypatch, disabled
):
    config, _ = qwen4_single_copy
    monkeypatch.setenv(f"VLLM_SM70_{disabled}", "0")
    x = torch.randn((65, 8192), dtype=torch.float16)
    for combined in (True, False):
        module, layers = _build_hc_for_single_copy(config, "cpu", combined)
        weights = [layer.weight for layer in layers]
        for weight in weights:
            weight.normal_(std=0.02)
        with sm70_decode_graph_compilation():
            decode = module._project(x[:1])
            batch = module._project(x[:64])
        prefill = module._project(x)
        process_weights_after_loading(
            module, SimpleNamespace(quantization=None), torch.device("cpu")
        )
        for layer, weight in zip(layers, weights):
            assert layer.weight is weight
            assert not hasattr(weight, "_vllm_keep_on_cpu")
            assert weight.untyped_storage().nbytes() == weight.numel() * 2
            assert not hasattr(layer, "_sm70_qwen38_hc_batch_packed")
        _assert_projection_bits(module._project(x), prefill)
        with sm70_decode_graph_compilation():
            _assert_projection_bits(module._project(x[:1]), decode)
            _assert_projection_bits(module._project(x[:64]), batch)
    assert cpu_hc_single_copy._current_workspaces == [None]


@torch.inference_mode()
@pytest.mark.parametrize("single_copy", [True, False])
def test_qwen4_hc_single_copy_target_only(
    qwen4_single_copy, cpu_hc_single_copy, monkeypatch, single_copy
):
    config, _ = qwen4_single_copy
    config.kernel_config.sm70_hc_single_copy = single_copy
    target, target_layers = _build_hc_for_single_copy(config, "cpu", True)
    with monkeypatch.context() as mp:
        mp.setattr(config, "is_speculative_draft", True)
        draft, draft_layers = _build_hc_for_single_copy(config, "cpu", True)
    for module, layers in ((target, target_layers), (draft, draft_layers)):
        _load_hc_for_single_copy(
            module, layers, "cpu", [torch.randn_like(layer.weight) for layer in layers]
        )
    released = [layer.weight.untyped_storage().nbytes() == 0 for layer in target_layers]
    assert all(released) if single_copy else not any(released)
    assert all(layer.weight.untyped_storage().nbytes() > 0 for layer in draft_layers)
    assert all(hasattr(layer, "_sm70_qwen38_hc_batch_packed") for layer in draft_layers)


@torch.inference_mode()
@pytest.mark.parametrize("single_copy", [True, False])
def test_qwen4_piecewise_decode_takes_batch_hc(
    qwen4_single_copy, cpu_hc_single_copy, monkeypatch, single_copy
):
    # With the fixed-order down, the target's PIECEWISE graphs replay decode
    # rows only (batches with prefill rows run without a graph), so they take
    # the replicated batch kernels within their row capacity.
    config, ctx = qwen4_single_copy
    config.kernel_config.sm70_hc_single_copy = single_copy
    calls = []

    def run(x, down, up, partials, lora, block, injection):
        calls.append(x.shape[0])
        block.fill_(1)
        injection.fill_(2)

    weights = None
    modules = {}
    for name, draft, fixed_order in (
        ("target", False, True),
        ("draft", True, True),
        ("no_fixed_order", False, None),
    ):
        with monkeypatch.context() as mp:
            mp.setattr(config, "is_speculative_draft", draft)
            mp.setattr(config.kernel_config, "sm70_hc_down_fixed_order", fixed_order)
            module, layers = _build_hc_for_single_copy(config, "cpu", True)
        if weights is None:
            weights = [torch.randn_like(layer.weight).mul_(0.02) for layer in layers]
        _load_hc_for_single_copy(module, layers, "cpu", weights)
        modules[name] = module
    down = modules["target"].input_mix_weight_down_block_inject
    assert down._sm70_hc_piecewise_batch
    for name in ("draft", "no_fixed_order"):
        down = modules[name].input_mix_weight_down_block_inject
        assert not down._sm70_hc_piecewise_batch
    x = torch.randn((65, 8192), dtype=torch.float16)

    def project(name, rows, prefill, capturing=False):
        ctx.is_uniform_decode = False
        ctx.additional_kwargs["qsa_has_prefill"] = prefill
        with monkeypatch.context() as mp:
            mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
            mp.setattr(ops, "sm70_qwen38_hc_replicated", run)
            return modules[name]._project(x[:rows])

    for rows in (2, 64):
        block, injection = project("target", rows, False)
        assert torch.all(block == 1) and torch.all(injection == 2)
    # A PIECEWISE capture sees no live prefill phase.
    project("target", 5, True, capturing=True)
    assert calls == [2, 64, 5]
    # A drafter and a target without the fixed-order down keep the prefill
    # projection. So do a batch with prefill rows, one row, and more rows than
    # the kernel takes, with the same bits as the drafter's projection.
    project("draft", 2, False)
    project("no_fixed_order", 2, False)
    for rows, prefill in ((2, True), (1, False), (65, False)):
        _assert_projection_bits(
            project("target", rows, prefill), project("draft", rows, prefill)
        )
    assert calls == [2, 64, 5]


@torch.inference_mode()
def test_qwen4_hc_single_copy_load_device(qwen4_single_copy, cpu_hc_single_copy):
    # Meta stands in for a distinct destination in the CPU suite. The CUDA
    # tests exercise the actual transfer and GPU allocations.
    config, _ = qwen4_single_copy
    module, layers = _build_hc_for_single_copy(config, "meta", True)
    for layer in layers:
        assert layer.weight.device.type == "cpu"
        assert layer.weight._vllm_keep_on_cpu
    _load_hc_for_single_copy(
        module, layers, "meta", [torch.randn_like(layer.weight) for layer in layers]
    )
    for layer, rows in zip(layers, (272, 8192)):
        assert layer.weight.device.type == "meta"
        assert layer.weight.shape == (rows, 0)
        assert layer.weight.dtype == torch.float16
        assert layer._sm70_hc_weight_released
        pack = layer._sm70_qwen38_hc_batch_packed
        assert pack.device == layer.weight.device
        assert pack.dtype == layer.weight.dtype
        assert pack.numel() == (288 if rows == 272 else 256) * 8192


@torch.inference_mode()
@pytest.mark.parametrize("dim", [2048, 2560])
def test_hc_single_copy_leaves_other_packs(
    qwen4_single_copy, cpu_hc_single_copy, monkeypatch, dim
):
    config, _ = qwen4_single_copy
    config.parallel_config.tensor_parallel_size = 4
    if dim == 2048:
        monkeypatch.setattr(hc, "get_tp_hc_ll", lambda: object())
    module, layers = _build_hc_for_single_copy(config, "cpu", True, dim=dim)
    weights = [layer.weight for layer in layers]
    _load_hc_for_single_copy(
        module, layers, "cpu", [torch.randn_like(weight) for weight in weights]
    )
    validate_weight_reload(module)
    for layer, weight in zip(layers, weights):
        assert layer.weight is weight
        assert not hasattr(weight, "_vllm_keep_on_cpu")
        assert hasattr(layer, "_sm70_qwen38_hc_batch_packed")


@pytest.mark.skipif(
    not (
        torch.cuda.is_available() and hc.current_platform.is_device_capability((7, 0))
    ),
    reason="CUDA SM70 required",
)
@torch.inference_mode()
@pytest.mark.parametrize("combined", [True, False])
def test_qwen4_tp2_hc_single_copy_bitwise(qwen4_single_copy, monkeypatch, combined):
    config, ctx = qwen4_single_copy
    workspace = WorkspaceManager(torch.device("cuda"))
    monkeypatch.setattr(hc, "current_workspace_manager", lambda: workspace)
    module, layers = _build_hc_for_single_copy(config, "cuda", combined)
    with monkeypatch.context() as mp:
        mp.setattr(config.kernel_config, "sm70_hc_single_copy", False)
        reference, reference_layers = _build_hc_for_single_copy(
            config, "cuda", combined
        )
    weights = [torch.randn_like(layer.weight).mul_(0.02) for layer in layers]
    _load_hc_for_single_copy(reference, reference_layers, "cuda", weights)
    _load_hc_for_single_copy(module, layers, "cuda", weights)
    x = torch.randn((2893, 8192), dtype=torch.float16, device="cuda").mul_(0.5)

    def project(module, rows, decode):
        ctx.is_uniform_decode = decode
        ctx.additional_kwargs["qsa_has_prefill"] = not decode
        with sm70_decode_graph_compilation(decode):
            return module._project(x[:rows])

    cases = [(m, True) for m in range(1, 65)] + [(m, False) for m in (65, 1024, 2893)]
    expected = [project(reference, *case) for case in cases]
    workspace.lock()
    assert all(layer.weight.untyped_storage().nbytes() == 0 for layer in layers)
    for case, result in zip(cases, expected):
        _assert_projection_bits(project(module, *case), result)

    # Capture both consumers of the shared workspace: M=1 unpacks, M=64
    # uses the packed weights directly and borrows scratch for its partials.
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        one = project(module, 1, True)
        batch = project(module, 64, True)
    graph.replay()
    _assert_projection_bits(one, expected[0])
    _assert_projection_bits(batch, expected[63])


@pytest.mark.skipif(
    not (
        torch.cuda.is_available() and hc.current_platform.is_device_capability((7, 0))
    ),
    reason="CUDA SM70 required",
)
@torch.inference_mode()
def test_qwen4_tp2_hc_single_copy_memory_reserved(qwen4_single_copy, monkeypatch):
    config, _ = qwen4_single_copy
    workspace = WorkspaceManager(torch.device("cuda"))
    monkeypatch.setattr(hc, "current_workspace_manager", lambda: workspace)
    # The existing shared scratch is outside this measurement of HC storage.
    hc._qwen4_hc_weight_workspace()
    torch.accelerator.empty_cache()
    baseline = torch.accelerator.memory_reserved()
    mixers = [_build_hc_for_single_copy(config, "cuda", True) for _ in range(8)]
    pack_bytes = 0
    for module, layers in mixers:
        for layer in layers:
            assert layer.weight.device.type == "cpu"
            assert layer.weight._vllm_keep_on_cpu
        weights = [torch.randn_like(layer.weight) for layer in layers]
        _load_hc_for_single_copy(module, layers, "cuda", weights)
        for layer in layers:
            pack = layer._sm70_qwen38_hc_batch_packed
            assert pack.is_cuda and layer.weight.is_cuda
            assert layer.weight.untyped_storage().nbytes() == 0
            pack_bytes += pack.nbytes
    torch.accelerator.synchronize()
    # Allow one native allocator segment for rounding and the small HC norms.
    assert torch.accelerator.memory_reserved() - baseline <= pack_bytes + 20 * 1024**2
