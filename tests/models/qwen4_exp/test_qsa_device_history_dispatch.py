# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
import os
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import vllm.distributed
from vllm.config import KernelConfig, VllmConfig
from vllm.forward_context import set_forward_context
from vllm.models.qwen4_exp.nvidia import qsa as qsa_owner
from vllm.models.qwen4_exp.nvidia.ops import qsa, qsa_dcp
from vllm.models.qwen4_exp.nvidia.ops.qsa_device_history import (
    load_qsa_device_history,
    qsa_device_history_workspace,
)
from vllm.models.qwen4_exp.nvidia.ops.sm70_qsa_tuning import sm70_qsa_tuning
from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAFlashAttentionImpl
from vllm.triton_utils import triton
from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata
from vllm.v1.attention.kv_cache_view import (
    KVCacheView,
    bind_attention_cache,
    bind_planar_kv_cache,
)
from vllm.v1.attention.kv_codecs import FP8_E4M3, resolve_kv_codec
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.workspace import (
    init_workspace_manager,
    lock_workspace,
    reset_workspace_manager,
)

pytestmark = pytest.mark.skip_global_cleanup
TOPK, RATIO, WIDTH, PAGE = 2048, 4, 2051, 832
K_SCALE, V_SCALE = 0.731, 0.413
BLOCKS = 6


def make_inputs(rows, q_len, rank, device, page=PAGE, interleave=1):
    rng = torch.Generator().manual_seed(603)
    q = torch.randn((rows, 12, 256), generator=rng).half().to(device)
    order = torch.randperm(BLOCKS - 1, generator=rng, dtype=torch.int32) + 1
    # The fourth page is deliberately invalid in both directions. The
    # fifth valid page exercises a real lookup after the invalid entries.
    table = torch.stack([order.roll(req) for req in range(rows // q_len)])
    table = torch.cat(
        (
            table[:, :3],
            torch.full_like(table[:, :1], -1),
            torch.full_like(table[:, :1], BLOCKS),
            table[:, 3:],
        ),
        dim=1,
    )
    requests = torch.arange(rows, dtype=torch.int32) // q_len
    requests[-2:] = torch.tensor([-1, table.shape[0]], dtype=torch.int32)
    selection = torch.full((rows, WIDTH), -1, dtype=torch.int32)
    for row in range(rows - 3):
        groups = torch.randperm(3 * 2 * page // RATIO, generator=rng)[: TOPK // RATIO]
        ids = (groups[:, None] * RATIO + torch.arange(RATIO)).flatten()
        selection[row, : ids.numel()] = ids.to(torch.int32)
    # Page edge, a negative page entry, an invalid physical page, a later
    # valid page and an out-of-table ID.
    selection[0, :12] = torch.tensor(
        [
            2 * page - 2,
            2 * page - 1,
            2 * page,
            2 * page + 1,
            6 * page,
            6 * page + 1,
            8 * page,
            8 * page + 1,
            10 * page,
            10 * page + 1,
            14 * page,
            14 * page + 1,
        ]
    )
    selection[1].fill_(-1)
    selection[1, :interleave] = torch.arange(interleave)
    selection[-2:, 0] = 0  # Check request masking with a non-PAD selected ID.

    # Same padded/packed view constructor as MRv2. Use the second member so
    # both planes have a nonzero storage offset and share the raw allocation.
    # One kernel page per storage block: page_size_bytes covers `page` tokens.
    raw = torch.empty(BLOCKS * 2 * page * 512, dtype=torch.uint8, device=device)
    cache = bind_attention_cache(
        raw,
        shape=(BLOCKS, 2, page, 1, 256),
        dtype=torch.uint8,
        page_size_bytes=page * 512,
        scheduler_block_size=page,
        kernel_block_size=page,
        member_index=1,
        member_count=2,
    )
    kv_rng = torch.Generator().manual_seed(764 + rank)
    codes = torch.randn(cache.shape, generator=kv_rng).to(torch.float8_e4m3fn)
    cache.copy_(codes.view(torch.uint8).to(device))
    return q, cache, selection.to(device), table.to(device), requests.to(device)


def reference(q, cache, selection, table, requests, *, rank, interleave=1):
    k, v = (plane.view(torch.float8_e4m3fn).float() for plane in cache.unbind(1))
    out = torch.zeros_like(q, dtype=torch.float32)
    lse = torch.full_like(q[:, :, 0], -torch.inf, dtype=torch.float32)
    page = cache.shape[2]
    for row, (ids, req) in enumerate(zip(selection.cpu(), requests.tolist())):
        if not 0 <= req < table.shape[0]:
            continue
        ids = ids[(ids >= 0) & ((ids // interleave) % 2 == rank)]
        local = ids // (2 * interleave) * interleave + ids % interleave
        local = local[local // page < table.shape[1]].long().to(q.device)
        physical = table[req, local // page].long()
        valid = (physical >= 0) & (physical < cache.shape[0])
        if not valid.any():
            continue
        physical, off = physical[valid], local[valid] % page
        logits = q[row].float() @ k[physical, off, 0].T * (K_SCALE / 16)
        out[row] = logits.softmax(-1) @ v[physical, off, 0] * V_SCALE
        lse[row] = torch.logsumexp(logits, dim=-1) / math.log(2)
    return out, lse


def assert_close(actual, expected):
    out, lse = actual
    ref_out, ref_lse = expected
    torch.testing.assert_close(out, ref_out, rtol=3e-3, atol=2e-3)
    torch.testing.assert_close(lse, ref_lse, rtol=1e-4, atol=2e-3)
    empty = torch.isneginf(ref_lse)
    assert torch.equal(out[empty], torch.zeros_like(out[empty]))
    assert not torch.signbit(out[empty]).any()


def merge_ranks(results):
    out, lse = (torch.stack(tensors) for tensors in zip(*results))
    merged_lse = torch.logsumexp(lse * math.log(2), dim=0) / math.log(2)
    weights = torch.where(torch.isfinite(lse), torch.exp2(lse - merged_lse), 0.0)
    return (out * weights[..., None]).sum(dim=0), merged_lse


def _rank_forward(inputs, rank, monkeypatch, interleave):
    q, cache, selection, table, requests = inputs
    query = q[:, :6]
    gate = torch.zeros_like(query)
    output = torch.empty_like(query)
    layer = SimpleNamespace(
        sm70_qsa_tuning=sm70_qsa_tuning(None),
        qsa_dcp_sharded=True,
        topk_indices_buffer=selection,
        dcp_local_indices_buffer=torch.empty_like(selection),
        dcp_partial_output_buffer=torch.empty_like(q, dtype=torch.float32),
        dcp_partial_lse_buffer=torch.empty_like(q[:, :, 0], dtype=torch.float32),
        cp_kv_cache_interleave_size=interleave,
        indexer=SimpleNamespace(token_topk=TOPK, compress_ratio=RATIO),
        _k_scale_float=K_SCALE,
        _v_scale_float=V_SCALE,
        sm70_qsa_paged_h12=False,
    )
    impl = Qwen4ExpQSAFlashAttentionImpl.__new__(Qwen4ExpQSAFlashAttentionImpl)
    impl.kv_cache_dtype, impl.head_size = "fp8_e4m3", 256
    impl.alibi_slopes = impl.sinks = None
    impl.sliding_window = (-1, -1)
    impl.dcp_world_size, impl.dcp_rank = 2, rank
    impl.dcp_combine = lambda out, lse, group, is_lse_base_on_e: out[:, :6]
    group = SimpleNamespace(
        all_gather=lambda query, dim: q,
        device_communicator=SimpleNamespace(sm70_dcp2=None),
    )
    monkeypatch.setattr(vllm.distributed, "get_dcp_group", lambda: group)
    metadata = SimpleNamespace(num_actual_tokens=q.shape[0], block_table=table)
    cfg = VllmConfig()

    def run(enabled, uniform=True):
        layer.sm70_qsa_device_history = enabled
        with set_forward_context({}, cfg, is_uniform_decode=uniform):
            impl.forward_qsa(
                layer, query, query, query, cache, metadata, output, requests, gate
            )
        return layer.dcp_partial_output_buffer, layer.dcp_partial_lse_buffer

    return run


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1", reason="CPU interpreter")
@pytest.mark.parametrize(
    ("query_len", "reqs", "phase", "enabled", "hits"),
    [
        (8, 1, "decode", True, True),
        (8, 2, "decode", True, True),
        (4, 4, "decode", True, True),
        (8, 3, "decode", True, False),
        (5, 8, "decode", True, False),
        (5, 4, "decode", True, True),
        (5, 1, "decode", True, True),
        (8, 1, "prefill", True, False),
        (8, 2, "mixed", True, False),
        (8, 1, "decode", False, False),
    ],
)
def test_mrv2_phase_and_native_dispatch(
    query_len, reqs, phase, enabled, hits, monkeypatch
):
    assert not KernelConfig().sm70_qsa_device_history
    device = torch.device("cpu")
    rows = query_len * reqs
    runner = GPUModelRunner.__new__(GPUModelRunner)
    req_ids = list(range(reqs))
    computed = np.full(reqs, 1000)
    if phase != "decode":
        computed[0] -= query_len
    runner.req_states = SimpleNamespace(
        req_id_to_index=dict(zip(req_ids, req_ids)),
        num_computed_prefill_tokens=computed,
        prefill_len=SimpleNamespace(np=np.full(reqs, 1000)),
    )
    step = SimpleNamespace(
        num_scheduled_tokens=dict.fromkeys(req_ids, query_len),
        total_num_scheduled_tokens=rows,
    )
    uniform = runner._get_uniform_decode_token_count(step, False) is not None
    inputs = make_inputs(rows, query_len, rank=1, device=device)
    q, cache, selection, table, requests = inputs
    expected_view = KVCacheView.bind(cache, FP8_E4M3, 256)
    dispatches = []

    def localize(indices, out, *, dcp_world_size, dcp_rank, interleave_size, **kwargs):
        width = indices.shape[1]
        qsa_dcp._localize_indices[(rows,)](
            indices,
            out,
            indices.stride(0),
            out.stride(0),
            WIDTH=width,
            WORLD=dcp_world_size,
            RANK=dcp_rank,
            INTERLEAVE=interleave_size,
            BLOCK=triton.next_power_of_2(width),
        )
        return out

    def check_selection(name, query, k, v, local, block_table, token_to_req):
        dispatches.append(name)
        assert query.data_ptr() == q.data_ptr() and block_table is table
        assert token_to_req.data_ptr() == requests.data_ptr()
        for loaded, expected in ((k, expected_view.key), (v, expected_view.value)):
            assert loaded.data_ptr() == expected.data_ptr()
            assert loaded.stride(0) == 2 * PAGE * 512
        assert local.shape == (rows, 1026)
        for src, got in zip(selection, local):
            owned = src[(src >= 0) & (src % 2 == 1)]
            assert torch.equal(got[: owned.numel()], owned // 2)
            assert (got[owned.numel() :] == -1).all()

    def native(query, k, v, local, table, reqs, ks, vs, out, lse, partial, state):
        check_selection("native", query, k, v, local, table, reqs)
        assert (ks, vs) == (K_SCALE, V_SCALE)
        assert partial.shape == (rows * 6 * 17, 256)
        assert state.shape == (rows * 6 * 17, 2)
        out.zero_()
        lse.fill_(-torch.inf)

    def fallback(query, k, v, local, table, reqs, out, **kwargs):
        check_selection("triton", query, k, v, local, table, reqs)
        assert (kwargs["k_scale"], kwargs["v_scale"]) == (K_SCALE, V_SCALE)
        out.zero_()
        kwargs["lse"].fill_(-torch.inf)

    monkeypatch.setattr(qsa_dcp, "qsa_localize_dcp_indices", localize)
    monkeypatch.setattr(qsa, "_qsa_output_gate", lambda *_, **__: None)
    monkeypatch.setattr(qsa, "qsa_sparse_paged_attention", fallback)
    monkeypatch.setattr(
        torch.ops.vllm_sm70_qsa_device, "run_paged_dcp", native, raising=False
    )
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    init_workspace_manager(device)
    try:
        qsa_device_history_workspace(20, 1026)
        lock_workspace()
        _rank_forward(inputs, 1, monkeypatch, 1)(enabled, uniform)
    finally:
        reset_workspace_manager()
    assert dispatches == (["native"] if hits else ["triton"])


@pytest.mark.parametrize(("tp", "heads"), [(4, 4), (2, 8)])
def test_history_admission(monkeypatch, tp, heads):
    monkeypatch.setattr(
        qsa_owner.current_platform, "is_device_capability", lambda cap: cap == 70
    )
    config = SimpleNamespace(
        kernel_config=KernelConfig(),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp, decode_context_parallel_size=1
        ),
        model_config=SimpleNamespace(dtype=torch.float16),
        is_speculative_draft=False,
        use_v2_model_runner=True,
    )
    admit = qsa_owner._sm70_qsa_history_admitted
    geometry = (heads, 1, 256)
    assert not admit(config, "int8", geometry)
    config.kernel_config.sm70_qsa_device_history = True
    assert admit(config, "int8", geometry)
    assert admit(config, "float16", geometry)
    assert not admit(config, "int8", (12 - heads, 1, 256))
    assert not admit(config, "int8", (6, 1, 256))
    config.use_v2_model_runner = False
    config.is_speculative_draft = True
    assert admit(config, "int8", geometry)
    config.parallel_config.decode_context_parallel_size = 2
    assert not admit(config, "int8", geometry)
    config.parallel_config.decode_context_parallel_size = 1
    config.kernel_config.long_context_kv = SimpleNamespace(
        enabled=True, main_kv_placement="gpu"
    )
    assert not admit(config, "int8", geometry)
    config.kernel_config.long_context_kv.main_kv_placement = "host"
    assert admit(config, "int8", geometry) == (tp == 4)


@pytest.mark.parametrize(
    ("rows", "heads", "host"),
    [(rows, 4, host) for rows in (16, 32, 64) for host in (False, True)]
    + [(64, 8, False)],
)
def test_history_reserves_configured_capture_width(monkeypatch, rows, heads, host):
    reserve = Mock()
    monkeypatch.setattr(qsa_owner, "qsa_gpu_history_workspace", reserve)
    layer = SimpleNamespace(
        sm70_qsa_tuning=sm70_qsa_tuning(None),
        qsa_dcp_sharded=False,
        indexer=SimpleNamespace(output_width=WIDTH),
        sm70_qsa_device_history=not host,
        sm70_qsa_host_history=host,
        host_history=object() if host else None,
        _qsa_gpu_history_reserve_rows=rows,
        num_heads=heads,
        sm70_qsa_paged_int8_h6=False,
        qsa_draft_native_scales=None,
    )
    qsa_owner.Qwen4ExpQSAAttention.reserve_capture_workspace(layer)
    reserve.assert_called_once_with(rows, WIDTH, heads)
    # A host-admitted layer without host history (e.g. a GPU-placed draft)
    # takes no H4 workspace.
    if host:
        reserve.reset_mock()
        layer.host_history = None
        qsa_owner.Qwen4ExpQSAAttention.reserve_capture_workspace(layer)
        reserve.assert_not_called()


@pytest.mark.parametrize(
    ("rows", "heads", "dtype", "enabled", "prefill", "hits"),
    [
        *(
            (rows, 4, dtype, True, False, True)
            for rows in (1, 4, 5, 8, 10, 12, 15, 16, 17, 24, 32, 48, 64)
            for dtype in ("int8", "float16")
        ),
        (4, 4, "int8", False, False, False),
        (4, 4, "float16", True, True, False),
        (1, 8, "int8", True, False, True),
        (64, 8, "float16", True, False, True),
        (4, 8, "int8", True, True, False),
    ],
)
def test_gpu_history_dispatch(rows, heads, dtype, enabled, prefill, hits, monkeypatch):
    codec = resolve_kv_codec(dtype)
    assert codec is not None
    if dtype == "int8":
        page_bytes = 32 * 2 * (256 + 4)
        carrier = bind_planar_kv_cache(
            torch.empty(4 * page_bytes, dtype=torch.uint8),
            num_blocks=2,
            scheduler_block_size=32,
            kernel_block_size=32,
            num_heads=1,
            head_size=256,
            page_size_bytes=page_bytes,
            member_index=1,
            member_count=2,
        )
    else:
        carrier = torch.empty(4, 2, 32, 1, 256, dtype=torch.float16)[::2]
    view = KVCacheView.bind(carrier, codec, 256)
    q = torch.empty(rows + 1, heads, 512, dtype=torch.float16)[..., :256]
    gate = torch.zeros(rows + 1, heads * 256, dtype=torch.float16)
    out = torch.full((rows + 1, heads, 256), 7, dtype=torch.float16)
    indices = torch.full((rows + 1, WIDTH), -1, dtype=torch.int32)
    # Full logical pages may arrive out of order, before the retained tail.
    indices[:, :11] = torch.tensor(
        [32, 33, 34, 35, 0, 1, 2, 3, 36, 37, 38], dtype=torch.int32
    )
    table = torch.tensor([[1, 0]], dtype=torch.int32)
    requests = torch.zeros(rows + 1, dtype=torch.int32)
    positions = torch.full((rows + 1,), 38, dtype=torch.int64)
    lengths = torch.tensor([39], dtype=torch.int32)
    layer = SimpleNamespace(
        sm70_qsa_tuning=sm70_qsa_tuning(None),
        topk_indices_buffer=indices,
        sm70_qsa_device_history=enabled,
        sm70_qsa_prefill_page4=False,
        qsa_draft_native_scales=None,
        sm70_qsa_paged_int8_h6=False,
        _k_scale_float=1.0,
        _v_scale_float=1.0,
    )
    impl = SimpleNamespace(
        head_size=256,
        kv_cache_dtype=dtype,
        alibi_slopes=None,
        sinks=None,
        sliding_window=(-1, -1),
    )
    calls = []

    def native(query, k, v, *args):
        if dtype == "int8":
            ks, vs = args[:2]
            args = args[2:]
            assert ks.data_ptr() == view.key_scale.data_ptr()
            assert vs.data_ptr() == view.value_scale.data_ptr()
        selected, blocks, reqs, pos, lens, output, g, partial, state = args
        assert query.shape == (rows, heads, 256) and query.stride() == q.stride()
        assert k.data_ptr() == view.key.data_ptr()
        assert k.stride(0) == view.key.stride(0)
        assert v.data_ptr() == view.value.data_ptr()
        assert v.stride(0) == view.value.stride(0)
        assert torch.equal(selected, indices[:rows])
        assert blocks is table and lens is lengths
        assert reqs.data_ptr() == requests.data_ptr()
        assert pos.data_ptr() == positions.data_ptr()
        assert g.shape == query.shape and g.data_ptr() == gate.data_ptr()
        assert partial.shape == (rows * heads * 33, 256)
        assert partial.data_ptr() == reserved_partial.data_ptr()
        assert state.shape == (rows * heads * 33, 2)
        assert torch.all(output == 7)
        output.fill_(2)
        calls.append("native")

    def fallback(query, k, v, selection, table, requests, output, **kwargs):
        assert not output.count_nonzero()
        output.fill_(2)
        calls.append("page4")

    monkeypatch.setattr(
        torch.ops.vllm_sm70_qsa_device,
        "run_gpu_kv_int8" if dtype == "int8" else "run_gpu_kv_fp16",
        native,
        raising=False,
    )
    monkeypatch.setattr(qsa, "qsa_sparse_paged_attention", fallback)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    init_workspace_manager(torch.device("cpu"))
    try:
        reserved_partial, _ = qsa.qsa_gpu_history_workspace(64, WIDTH, heads)
        lock_workspace()
        with set_forward_context(None, VllmConfig(), is_uniform_decode=rows > 16):
            ctx = qsa_owner.get_forward_context()
            ctx.additional_kwargs["qsa_has_prefill"] = prefill
            ctx.additional_kwargs["sm70_qsa_draft_decode"] = rows == 1
            ctx.additional_kwargs["qsa_reuses_mtp_selection"] = rows == 1
            Qwen4ExpQSAFlashAttentionImpl.forward_qsa(
                impl,
                layer,
                q,
                q,
                q,
                carrier,
                SimpleNamespace(
                    num_actual_tokens=rows, max_query_len=rows, block_table=table
                ),
                out,
                requests,
                gate,
                positions,
                lengths,
            )
    finally:
        reset_workspace_manager()
    assert calls == (["native"] if hits else ["page4"])
    assert torch.all(out[:rows] == 2) and not out[rows:].count_nonzero()


@pytest.mark.parametrize(
    ("history", "skip_topk", "calls_indexer"),
    [(True, True, False), (True, False, True), (False, True, True)],
)
def test_h4_mtp_retained_selection_keeps_main_kv_write(
    history, skip_topk, calls_indexer
):
    indexer = Mock(side_effect=lambda hidden, pos, out, **kw: out)
    indexer.skip_topk = skip_topk
    indexer.output_width = WIDTH
    indexer.raw_key_cache.prefix = "raw"
    q = torch.empty(1, 4, 256, dtype=torch.float16)
    key = torch.empty(1, 1, 256, dtype=torch.float16)
    value = torch.empty_like(key)
    positions = torch.tensor([39], dtype=torch.int64)
    slot_mapping = torch.tensor([39], dtype=torch.int64)
    selection = torch.full((1, WIDTH), -1, dtype=torch.int32)
    selection[0, :3] = torch.tensor([36, 37, 38], dtype=torch.int32)
    owner = SimpleNamespace(
        sm70_qsa_tuning=sm70_qsa_tuning(None),
        layer_name="qsa",
        indexer=indexer,
        kv_cache=torch.empty(1),
        _qsa_kv_scales_finalized=True,
        topk_indices_buffer=selection,
        sm70_qsa_device_history=history,
        qsa_dcp_sharded=False,
        _write_main_kv=Mock(),
        impl=SimpleNamespace(forward_qsa=Mock()),
    )
    metadata = {
        "qsa": SimpleNamespace(num_actual_tokens=1, slot_mapping=slot_mapping),
        "raw": SimpleNamespace(
            num_actual_tokens=1,
            token_to_req=torch.zeros(1, dtype=torch.int32),
            logical_positions=positions,
            seq_lens=torch.tensor([40], dtype=torch.int32),
        ),
    }
    saved = selection.clone()
    with set_forward_context(metadata, VllmConfig()):
        qsa_owner.Qwen4ExpQSAAttention._run_qsa(
            owner, torch.empty(1, 2048), positions, q, key, value, torch.empty_like(q)
        )
    assert indexer.call_count == int(calls_indexer)
    assert torch.equal(selection, saved)
    owner._write_main_kv.assert_called_once_with(key, value, slot_mapping)
    owner.impl.forward_qsa.assert_called_once()


@pytest.mark.parametrize(
    ("rows", "uniform", "fused"),
    [
        (4, False, True),
        (17, True, True),
        (24, True, True),
        (32, True, True),
        (48, True, True),
        (64, True, True),
        (32, False, False),
    ],
)
def test_h4_mtp_prepare_writes_every_row_before_last_row_selection(
    rows, uniform, fused
):
    positions = torch.arange(rows)
    slots = positions + 32
    selected_rows = torch.tensor([rows - 1])
    selection = torch.full((rows, WIDTH), -1, dtype=torch.int32)
    qkv = torch.zeros(rows, 2560, dtype=torch.float16)
    cache = torch.empty(2, 2, 32, 1, 256, dtype=torch.float16)
    norm = SimpleNamespace(weight=torch.ones(256), variance_epsilon=1e-6)

    def indexer(hidden, pos, out, *, row_indices, main_prepare=None):
        assert row_indices is selected_rows
        if fused:
            assert main_prepare.slots is slots
            assert main_prepare.qkv.data_ptr() == qkv.data_ptr()
            assert main_prepare.cache.key.data_ptr() == cache.data_ptr()
            main_prepare.q.copy_(positions[:, None, None])
            main_prepare.gate.copy_(positions[:, None, None] + 1)
        else:
            assert main_prepare is None
        return out

    q = positions[:, None].expand(-1, 1024).half()
    k = torch.empty(rows, 256, dtype=qkv.dtype)
    v = torch.empty_like(k)
    gate = q + 1
    indexer = Mock(side_effect=indexer)
    indexer.skip_topk = False
    indexer.output_width = WIDTH
    indexer.raw_key_cache.prefix = "raw"
    owner = SimpleNamespace(
        sm70_qsa_tuning=sm70_qsa_tuning(None),
        layer_name="qsa",
        indexer=indexer,
        kv_cache=cache,
        kv_cache_dtype="float16",
        _qsa_kv_scales_finalized=True,
        topk_indices_buffer=selection,
        sm70_qsa_device_history=True,
        qsa_dcp_sharded=False,
        num_heads=4,
        num_kv_heads=1,
        head_dim=256,
        q_norm=norm,
        k_norm=norm,
        _project_qkv_gate=Mock(return_value=(q, k, v, gate)),
        _write_main_kv=Mock(),
        impl=SimpleNamespace(forward_qsa=Mock()),
    )
    lengths = torch.tensor([rows], dtype=torch.int32)
    metadata = {
        "qsa": FlashAttentionMetadata(
            num_actual_tokens=rows,
            max_query_len=rows,
            query_start_loc=torch.tensor([0, rows], dtype=torch.int32),
            max_seq_len=rows,
            seq_lens=lengths,
            block_table=torch.tensor([[1]], dtype=torch.int32),
            slot_mapping=slots,
            use_cascade=False,
            common_prefix_len=0,
            cu_prefix_query_lens=None,
            prefix_kv_lens=None,
            suffix_kv_lens=None,
        ),
        "raw": SimpleNamespace(
            num_actual_tokens=rows,
            token_to_req=torch.zeros(rows, dtype=torch.int32),
            logical_positions=positions,
            seq_lens=lengths,
        ),
    }
    with set_forward_context(metadata, VllmConfig(), is_uniform_decode=uniform):
        qsa_owner.Qwen4ExpQSAAttention._run_qsa(
            owner,
            torch.empty(rows, 2048),
            positions,
            qkv,
            qkv,
            qkv,
            qkv.new_empty((1, 4, 256)),
            row_indices=selected_rows,
        )
    if fused:
        owner._project_qkv_gate.assert_not_called()
        owner._write_main_kv.assert_not_called()
    else:
        owner._project_qkv_gate.assert_called_once_with(qkv, positions)
        written_k, written_v, written_slots = owner._write_main_kv.call_args.args
        assert written_k.data_ptr() == k.data_ptr()
        assert written_v.data_ptr() == v.data_ptr()
        assert written_slots is slots
    args, kwargs = owner.impl.forward_qsa.call_args
    assert args[1].shape == (1, 4, 256) and torch.all(args[1] == rows - 1)
    assert torch.all(kwargs["output_gate"] == rows)


def _require_cuda_reader():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("native QSA history requires SM70")
    load_qsa_device_history()


@pytest.mark.parametrize(
    ("rows", "heads"), [(17, 4), (24, 4), (32, 4), (48, 4), (64, 4), (17, 8)]
)
@pytest.mark.parametrize("dtype", ("int8", "float16"))
def test_wide_gpu_history_matches_attention(rows, heads, dtype):
    _require_cuda_reader()
    torch.manual_seed(727)
    device = "cuda"
    q = torch.randn(rows, heads, 256, dtype=torch.float16, device=device)
    shape = (1, 32, 1, 256)
    if dtype == "int8":
        k = torch.randint(-8, 9, shape, dtype=torch.int8, device=device)
        v = torch.randint_like(k, -8, 9)
        scales = torch.full((1, 32, 1), 0.1, device=device)
        kw = {"k_scale_cache": scales, "v_scale_cache": scales}
        keys, values = k[0, :16, 0].float() * 0.1, v[0, :16, 0].float() * 0.1
    else:
        k = torch.randn(shape, dtype=torch.float16, device=device)
        v = torch.randn_like(k)
        kw = {}
        keys, values = k[0, :16, 0].float(), v[0, :16, 0].float()
    selected = torch.arange(16, dtype=torch.int32, device=device).repeat(rows, 1)
    gate = None
    if heads == 8:
        # Two nonempty splits followed by the padding of a decode selection.
        padded = selected.new_full((rows, WIDTH), -1)
        padded[:, :8] = selected[:, :8]
        padded[:, 64:72] = selected[:, 8:]
        selected = padded
        gate = torch.randn_like(q)
    table = torch.zeros((1, 1), dtype=torch.int32, device=device)
    requests = torch.zeros(rows, dtype=torch.int32, device=device)
    positions = torch.full((rows,), 15, dtype=torch.int64, device=device)
    lengths = torch.tensor([16], dtype=torch.int32, device=device)
    out = torch.empty_like(q)
    init_workspace_manager(torch.device(device))
    try:
        qsa.qsa_gpu_history(
            q, k, v, selected, table, requests, positions, lengths, out, gate, **kw
        )
        expected = (q.float() @ keys.T / 16).softmax(-1) @ values
        if gate is not None:
            expected = expected.half().float() * gate.float().sigmoid()
        torch.testing.assert_close(out.float(), expected, atol=2e-3, rtol=2e-3)
    finally:
        reset_workspace_manager()


@pytest.mark.parametrize("rows", (4, 17, 24, 32, 48, 64))
def test_h4_int8_empty_splits_do_not_reuse_previous_kv(rows):
    _require_cuda_reader()
    torch.manual_seed(726)
    device = torch.device("cuda")
    pages, page_size = math.ceil(WIDTH / 32), 32
    query = torch.randn(rows, 4, 256, dtype=torch.float16, device=device)
    gate = torch.randn_like(query)
    cache_shape = (pages, page_size, 1, 256)
    key = torch.randint(-127, 128, cache_shape, dtype=torch.int8, device=device)
    value = torch.randint_like(key, -127, 128)
    scales = torch.full(cache_shape[:-1], 0.01, device=device)
    table = torch.arange(pages, dtype=torch.int32, device=device)[None]
    requests = torch.zeros(rows, dtype=torch.int32, device=device)
    positions = torch.full((rows,), WIDTH - 1, dtype=torch.int64, device=device)
    lengths = torch.tensor([WIDTH], dtype=torch.int32, device=device)
    selection = torch.arange(WIDTH, dtype=torch.int32, device=device)
    selection = selection.expand(rows, -1).contiguous()
    actual, expected = torch.empty_like(query), torch.empty_like(query)

    def read(indices, out):
        qsa.qsa_gpu_history(
            query,
            key,
            value,
            indices,
            table,
            requests,
            positions,
            lengths,
            out,
            gate,
            k_scale_cache=scales,
            v_scale_cache=scales,
        )

    init_workspace_manager(device)
    try:
        read(selection, actual)
        positions.fill_(64)
        lengths.fill_(65)
        selection[:, 65:] = -1
        read(selection, actual)
        read(selection[:, :65].contiguous(), expected)
        assert torch.equal(actual, expected)
    finally:
        reset_workspace_manager()


@pytest.mark.parametrize(
    ("rows", "q_len", "page", "interleave"),
    [(8, 8, PAGE, 1), (16, 4, PAGE, 1), (40, 5, PAGE, 1), (20, 5, 64, 4)],
)
def test_sm70_device_history_dcp_ranks(rows, q_len, page, interleave, monkeypatch):
    _require_cuda_reader()
    device = torch.device("cuda")
    init_workspace_manager(device)
    qsa_device_history_workspace(20, WIDTH)
    lock_workspace()
    results, refs = [], []
    try:
        for rank in range(2):
            inputs = make_inputs(rows, q_len, rank, device, page, interleave)
            selection = inputs[2].clone()
            run = _rank_forward(inputs, rank, monkeypatch, interleave)
            expected = reference(*inputs, rank=rank, interleave=interleave)
            baseline = tuple(t.clone() for t in run(False))
            assert_close(baseline, expected)
            candidate = run(True)
            assert_close(candidate, expected)
            if rows > 20:
                assert all(torch.equal(a, b) for a, b in zip(baseline, candidate))
            assert torch.equal(inputs[2], selection)
            results.append(candidate)
            refs.append(expected)
        assert_close(merge_ranks(results), merge_ranks(refs))
    finally:
        reset_workspace_manager()


def test_sm70_device_history_graph_replay(monkeypatch):
    _require_cuda_reader()
    device = torch.device("cuda")
    init_workspace_manager(device)
    qsa_device_history_workspace(20, 1026)
    lock_workspace()
    try:
        inputs = make_inputs(8, 8, 0, device)
        run = _rank_forward(inputs, 0, monkeypatch, 1)
        run(True)  # Compile the surrounding Triton kernels before capture.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = run(True)
        for _ in range(2):
            inputs[0].mul_(0.5)
            inputs[2][0].fill_(-1)
            graph.replay()
            assert_close(result, reference(*inputs, rank=0))
    finally:
        reset_workspace_manager()
