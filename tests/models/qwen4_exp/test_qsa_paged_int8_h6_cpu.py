# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
import sys
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm import distributed
from vllm.compilation.sm70_decode_graph import sm70_decode_graph_compilation
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.models.qwen4_exp.nvidia import qsa
from vllm.models.qwen4_exp.nvidia.host_kv import history
from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops
from vllm.models.qwen4_exp.nvidia.ops import qsa_dcp, qsa_int8
from vllm.models.qwen4_exp.nvidia.ops.qsa_device_history import try_qsa_paged_h6
from vllm.models.qwen4_exp.nvidia.ops.sm70_qsa_tuning import sm70_qsa_tuning
from vllm.v1.attention.kv_cache_view import KVCacheView
from vllm.v1.attention.kv_codecs import FP16
from vllm.v1.worker import workspace

from .test_qsa_paged_fp16_h12_cpu import (
    _forward_config,
    _h12_config,
    _planar_cache,
    h12_late_scale,
)

pytestmark = pytest.mark.skip_global_cleanup


def test_int8_h6_admission(monkeypatch):
    monkeypatch.setattr(
        qsa, "current_platform", SimpleNamespace(is_device_capability=(70).__eq__)
    )

    def admitted(dtype="int8", sharded=False, geometry=(6, 1, 256), **kwargs):
        config = _h12_config(None, fp16=True, **{"int8": True, "draft": True, **kwargs})
        return qsa._sm70_qsa_paged_int8_h6_admitted(config, dtype, sharded, geometry)

    assert admitted()
    assert not admitted(int8=False)
    assert not admitted(draft=False)
    assert not admitted(sharded=True)
    assert not admitted(dtype="float16")
    assert not admitted(dtype="fp8_e4m3")
    assert not admitted(geometry=(12, 1, 256))
    monkeypatch.setattr(
        qsa, "current_platform", SimpleNamespace(is_device_capability=(75).__eq__)
    )
    assert not admitted()


@pytest.mark.parametrize(
    "enabled,phase,marker,rows,width,native",
    [
        (True, True, True, 64, 67, True),
        (True, True, True, 1, 1, True),
        (True, True, True, 1, 4096, True),
        (True, True, True, 65, 67, False),
        (True, True, True, 1, 4097, False),
        (False, True, True, 64, 67, False),
        (True, False, True, 64, 67, False),
        (True, True, False, 64, 67, False),
    ],
)
def test_int8_h6_dispatch(monkeypatch, enabled, phase, marker, rows, width, native):
    manager = workspace.WorkspaceManager(torch.device("cpu"))
    monkeypatch.setattr(workspace, "_manager", manager)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    _, carrier, view = _planar_cache()
    planes = (view.key, view.value, view.key_scale, view.value_scale)
    rng = torch.Generator().manual_seed(603)
    for plane in planes[:2]:
        plane.copy_(torch.randint(-127, 128, plane.shape, generator=rng))
    for plane in planes[2:]:
        plane.copy_(torch.rand(plane.shape, generator=rng) * 0.025 + 0.001)
    # Use a strided selection and an out-of-order page table.
    selection = torch.full((rows, width + 3), -1, dtype=torch.int32)[:, :width]
    table = torch.tensor([[2, 0, 1], [1, 2, 0]], dtype=torch.int32)
    requests = torch.arange(rows, dtype=torch.int32) % 2
    positions = torch.full((rows,), 840, dtype=torch.int64)
    lengths = torch.tensor([853, 833], dtype=torch.int32)
    if width == 67:
        selection[0, :64] = torch.arange(811, 875)
        selection[0, 64:] = torch.tensor([11, 77, -1])
        selection[1, :2] = torch.tensor([11, 833])
        # Row 0 has future IDs. Row 1 has an ID at its sequence length
        # and an empty second split. All later rows are entirely empty.
    layer = SimpleNamespace(
        sm70_qsa_tuning=sm70_qsa_tuning(None),
        topk_indices_buffer=selection,
        qsa_dcp_sharded=False,
        sm70_qsa_device_history=False,
        sm70_qsa_prefill_page4=False,
        qsa_draft_native_scales=None,
        sm70_qsa_paged_int8_h6=enabled,
        sm70_qsa_host_history=False,
        indexer=SimpleNamespace(output_width=width),
        _k_scale_float=1.0,
        _v_scale_float=1.0,
    )
    qsa.Qwen4ExpQSAAttention.reserve_capture_workspace(layer)
    manager.lock()
    impl = object.__new__(qsa.Qwen4ExpQSAFlashAttentionImpl)
    impl.head_size, impl.kv_cache_dtype = 256, "int8"
    impl.alibi_slopes, impl.sinks, impl.sliding_window = None, None, (-1, -1)
    query = (torch.randn(rows, 6, 256, generator=rng) * 0.125).half()
    gate = torch.randn(rows, 6 * 256, generator=rng).half()
    output = torch.empty_like(query)
    calls = []

    def fallback(*args, **kwargs):
        calls.append("fallback")

    def h6(q, k, v, sk, sv, ids, blocks, reqs, pos, lens, out, g, partial, state):
        calls.append("h6")
        for actual, expected in zip((k, v, sk, sv), planes):
            assert actual.data_ptr() == expected.data_ptr()
            assert actual.stride() == expected.stride()
        assert (ids.data_ptr(), ids.stride(0)) == (selection.data_ptr(), width + 3)
        assert blocks is table and lens is lengths
        assert reqs.data_ptr() == requests.data_ptr()
        assert pos.data_ptr() == positions.data_ptr()
        assert g.shape == query.shape and g.data_ptr() == gate.data_ptr()
        assert partial.shape == (rows * 6 * math.ceil(width / 64), 256)
        assert state.shape == (partial.shape[0], 2)
        if width == 67:
            logical = ids.long().clamp_min(0)
            page = blocks[reqs.long()[:, None], logical // k.size(1)].long()
            offset = logical % k.size(1)
            codes_k, codes_v, scales_k, scales_v = (
                plane[page, offset, 0].float() for plane in (k, v, sk, sv)
            )
            valid = (ids >= 0) & (ids <= pos[:, None]) & (ids < lens[reqs.long(), None])
            result, lse = h12_late_scale(q, codes_k, codes_v, scales_k, scales_v, valid)
            assert lse[:2].isfinite().all() and lse[2:].isneginf().all()
            out.copy_(result.half().float() * g.float().sigmoid())

    monkeypatch.setattr(qsa_ops, "qsa_sparse_paged_attention", fallback)
    monkeypatch.setattr(
        torch.ops.vllm_sm70_qsa_indexer, "paged_int8_h6", h6, raising=False
    )
    with (
        set_forward_context(None, _forward_config()),
        sm70_decode_graph_compilation(phase),
    ):
        get_forward_context().additional_kwargs["sm70_qsa_draft_decode"] = marker
        impl.forward_qsa(
            layer,
            query,
            None,
            None,
            carrier,
            SimpleNamespace(
                num_actual_tokens=rows, max_query_len=rows, block_table=table
            ),
            output,
            requests,
            output_gate=gate,
            query_positions=positions,
            sequence_lengths=lengths,
        )
    assert calls == (["h6"] if native else ["fallback"])
    if native and width == 67:
        for row, tokens in [(0, [*range(811, 841), 11, 77]), (1, [11])]:
            logical = torch.tensor(tokens)
            page = table[requests[row], logical // view.key.size(1)].long()
            offset = logical % view.key.size(1)
            k, v, sk, sv = (p[page, offset, 0].float() for p in planes)
            weights = (query[row].float() @ (k * sk[:, None]).T / 16).softmax(-1)
            attention = weights @ (v * sv[:, None])
            expected = (
                attention.half().float()
                * gate[row].view_as(attention).float().sigmoid()
            ).half()
            torch.testing.assert_close(output[row], expected, rtol=0, atol=0.001)
        assert not output[2:].count_nonzero()


@pytest.mark.parametrize(
    "enabled,draft,dtype,host,dcp,heads",
    list(
        product(
            (False, True),
            (False, True),
            ("float16", "int8"),
            (False, True),
            (1, 2),
            (6, 4),
        )
    ),
)
def test_dcp1_h6_dispatch_matrix(monkeypatch, enabled, draft, dtype, host, dcp, heads):
    monkeypatch.setattr(qsa.current_platform, "is_device_capability", (70).__eq__)
    config = _h12_config(
        "host" if host else None, int8=dcp == 2, fp16=True, draft=draft, dcp=dcp
    )
    config.parallel_config.tensor_parallel_size = 4
    config.kernel_config.sm70_qsa_device_history = True
    config.kernel_config.sm70_qsa_paged_h6_dcp1 = enabled
    sharded = dcp == 2 and (not draft or host)
    geometry = heads, 1, 256
    h6 = qsa._sm70_qsa_paged_h6_dcp1_admitted(config, dtype, sharded, geometry)
    assert h6 == (enabled and dcp == 1 and heads == 6)
    old_int8 = qsa._sm70_qsa_paged_int8_h6_admitted(config, dtype, sharded, geometry)
    old_fp16 = dcp == 2 and draft and not host and dtype == "float16" and heads == 6
    h4 = qsa._sm70_qsa_history_admitted(config, dtype, geometry)
    h12 = qsa._sm70_qsa_paged_h12_admitted(config, dtype, sharded, 4, geometry)
    rows, width = 4, 2051
    query = torch.zeros(rows, heads, 256, dtype=torch.float16)
    output = torch.empty_like(query)
    selection = torch.zeros(rows, width, dtype=torch.int32)
    requests = torch.zeros(rows, dtype=torch.int32)
    positions = torch.arange(rows, dtype=torch.int64)
    lengths = torch.tensor([rows], dtype=torch.int32)
    table = torch.tensor([[0]], dtype=torch.int32)
    metadata = SimpleNamespace(
        num_actual_tokens=rows, max_query_len=rows, block_table=table
    )
    if dtype == "int8":
        _, carrier, view = _planar_cache()
    else:
        carrier = torch.zeros(1, 2, 4, 1, 256, dtype=torch.float16)
        view = KVCacheView.bind(carrier, FP16, 256)
    layer = SimpleNamespace(
        sm70_qsa_tuning=sm70_qsa_tuning(None),
        qsa_dcp_sharded=sharded,
        qsa_draft_native_scales=torch.ones(2) if old_fp16 else None,
        sm70_qsa_paged_int8_h6=old_int8,
        sm70_qsa_paged_h6_dcp1=h6,
        sm70_qsa_device_history=h4 and not host,
        sm70_qsa_host_history=h4 and host,
        sm70_qsa_prefill_page4=False,
        sm70_qsa_paged_h12=h12,
        cp_kv_cache_interleave_size=1,
        indexer=SimpleNamespace(token_topk=2048, compress_ratio=4),
        dcp_local_indices_buffer=torch.empty_like(selection),
        dcp_partial_output_buffer=torch.empty(rows, heads * dcp, 256),
        dcp_partial_lse_buffer=torch.empty(rows, heads * dcp),
        topk_indices_buffer=selection,
        _k_scale_float=1.0,
        _v_scale_float=1.0,
    )
    group = SimpleNamespace(all_gather=lambda q, dim: torch.cat((q, q), dim=dim))
    monkeypatch.setattr(distributed, "get_dcp_group", lambda: group)
    monkeypatch.setattr(qsa, "get_sm70_dcp2_for_batch", lambda *args: None)
    monkeypatch.setattr(
        qsa_dcp, "qsa_localize_dcp_indices", lambda src, dst, **kwargs: dst.copy_(src)
    )
    monkeypatch.setattr(
        qsa_ops,
        "qsa_dcp_sparse_paged_attention_sm70_grouped_page4",
        lambda *args, **kwargs: 0,
    )
    impl = object.__new__(qsa.Qwen4ExpQSAFlashAttentionImpl)
    impl.head_size, impl.kv_cache_dtype = 256, dtype
    impl.dcp_world_size, impl.dcp_rank = dcp, 0
    impl.alibi_slopes, impl.sinks, impl.sliding_window = None, None, (-1, -1)
    impl._dcp_combine_gate = Mock()
    hot = SimpleNamespace(
        key_cache=view.key,
        value_cache=view.value,
        hot_cache=view,
        kernel_block_tokens=4,
        store=SimpleNamespace(
            hot_block_table=table,
            shape=SimpleNamespace(decode_rows=rows, planar_scales=dtype == "int8"),
        ),
    )
    monkeypatch.setattr(
        history,
        "for_each_pass",
        lambda host, ids, req, table, lengths, attend, **kwargs: attend(0, rows, ids),
    )
    readers = {
        "H4": Mock(),
        "H8/H12": Mock(),
        "device H6": Mock(return_value=True),
        "paged H6": Mock(return_value=True),
        "INT8 page4": Mock(),
        "Triton": Mock(),
    }
    monkeypatch.setattr(qsa, "qsa_gpu_history", readers["H4"])
    monkeypatch.setattr(qsa, "qsa_paged_h12", readers["H8/H12"])
    monkeypatch.setattr(qsa, "try_qsa_paged_fp16_h6", readers["device H6"])
    monkeypatch.setattr(qsa, "try_qsa_paged_h6", readers["paged H6"])
    monkeypatch.setattr(qsa_int8, "native_decode", readers["INT8 page4"])
    monkeypatch.setattr(qsa_int8, "triton_attention", readers["Triton"])
    monkeypatch.setattr(qsa_ops, "_qsa_output_gate", Mock())
    monkeypatch.setattr(
        qsa_ops,
        "qsa_sparse_paged_attention",
        qsa_ops.qsa_sparse_paged_attention if dtype == "int8" else readers["Triton"],
    )
    with (
        set_forward_context(None, _forward_config(), is_uniform_decode=True),
        sm70_decode_graph_compilation(draft),
    ):
        get_forward_context().additional_kwargs["sm70_qsa_draft_decode"] = draft
        if host:
            impl.forward_qsa_host(
                layer,
                hot,
                query,
                metadata,
                output,
                requests,
                lengths,
                output_gate=query,
            )
        else:
            impl.forward_qsa(
                layer,
                query,
                None,
                None,
                carrier,
                metadata,
                output,
                requests,
                output_gate=query,
                query_positions=positions,
                sequence_lengths=lengths,
            )
    if h4:
        expected = "H4"
    elif h12:
        expected = "H8/H12"
    elif old_fp16:
        expected = "device H6"
    elif old_int8 or (h6 and (host or dtype == "float16")):
        expected = "paged H6"
    elif dtype == "int8" and not host and not sharded:
        expected = "INT8 page4"
    else:
        expected = "Triton"
    assert {name for name, reader in readers.items() if reader.called} == {expected}


@pytest.mark.parametrize("rows", (65, 96, 128))
@pytest.mark.parametrize("dtype", (torch.int8, torch.float16))
def test_paged_h6_splits_rows(monkeypatch, rows, dtype):
    width = 67
    query = torch.arange(rows, dtype=torch.float16)[:, None, None].repeat(1, 6, 256)
    indices = torch.arange(rows, dtype=torch.int32)[:, None].repeat(1, width)
    requests = torch.arange(rows, dtype=torch.int32) % 4
    positions = torch.arange(rows, dtype=torch.int64) % 11
    lengths = torch.tensor([11, 17, 19, 23], dtype=torch.int32)
    table = torch.zeros(4, 1, dtype=torch.int32)
    gate = torch.linspace(-1, 1, rows).half()[:, None].repeat(1, 6 * 256)
    output = torch.empty_like(query, memory_format=torch.contiguous_format)
    cache = torch.empty(1, 4, 1, 256, dtype=dtype)
    scales = torch.ones(1, 4, 1)
    manager = workspace.WorkspaceManager(torch.device("cpu"))
    monkeypatch.setattr(workspace, "_manager", manager)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    layer = SimpleNamespace(
        sm70_qsa_tuning=sm70_qsa_tuning(None),
        qsa_dcp_sharded=False,
        sm70_qsa_device_history=False,
        sm70_qsa_host_history=False,
        sm70_qsa_paged_int8_h6=False,
        sm70_qsa_paged_h6_dcp1=True,
        qsa_draft_native_scales=None,
        indexer=SimpleNamespace(output_width=width),
    )
    qsa.Qwen4ExpQSAAttention.reserve_capture_workspace(layer)
    manager.lock()
    scratch = Mock(wraps=qsa.qsa_device_history_workspace)
    monkeypatch.setattr(
        qsa.try_qsa_paged_h6.__module__ + ".qsa_device_history_workspace", scratch
    )
    launches = []
    workspaces = []

    def reference(q, ids, req, pos, g):
        return (
            (q + (ids[:, 0] + pos + lengths[req.long()])[:, None, None]) * g.sigmoid()
        ).half()

    def kernel(q, k, v, *args):
        if dtype == torch.int8:
            assert args[0] is args[1] is scales
            args = args[2:]
        ids, blocks, req, pos, lens, out, g, partial, state = args
        assert blocks is table and lens is lengths
        launches.append(len(q))
        workspaces.append((partial.data_ptr(), state.data_ptr()))
        out.copy_(reference(q, ids, req, pos, g))

    op = "paged_int8_h6" if dtype == torch.int8 else "paged_fp16_h6"
    monkeypatch.setattr(torch.ops.vllm_sm70_qsa_indexer, op, kernel, raising=False)
    kwargs = (
        {"k_scale_cache": scales, "v_scale_cache": scales}
        if dtype == torch.int8
        else {}
    )
    assert try_qsa_paged_h6(
        query,
        cache,
        cache,
        indices,
        table,
        requests,
        positions,
        lengths,
        output,
        gate,
        **kwargs,
    )
    assert launches == [64, rows - 64]
    scratch.assert_called_once_with(64, width)
    assert workspaces[0] == workspaces[1]
    torch.testing.assert_close(
        output,
        reference(query, indices, requests, positions, gate.view_as(query)),
        rtol=0,
        atol=0,
    )


def test_int8_rows_wrapper(monkeypatch):
    rows = qsa_ops._SM70_QSA_DCP_GROUPED_PAGE4_MIN_ROWS + 1
    _, _, view = _planar_cache()
    indices = torch.full((rows, 2051), -1, dtype=torch.int32)
    table = torch.tensor([[1, 0]], dtype=torch.int32)
    requests = torch.zeros(rows, dtype=torch.int32)

    def native(q, k, v, sk, sv, ids, blocks, reqs, out, lse):
        assert q.shape == out.shape == (rows, 8, 256)
        assert lse.shape == (rows, 8)
        assert out.dtype == lse.dtype == torch.float32
        assert ids.shape == (rows, 1026) and ids.data_ptr() == indices.data_ptr()
        assert blocks is table and reqs is requests
        assert k is view.key and v is view.value
        assert sk is view.key_scale and sv is view.value_scale

    h8 = Mock(side_effect=native)
    wrong = Mock(side_effect=AssertionError("selected a six-head reader"))
    monkeypatch.setitem(sys.modules, "vllm._sm70_qsa_device_C", SimpleNamespace())
    monkeypatch.setattr(qsa_int8.current_platform, "is_device_capability", (70).__eq__)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    ops = torch.ops.vllm_sm70_qsa_device
    monkeypatch.setattr(ops, "rows_int8_planar_h8", h8, raising=False)
    monkeypatch.setattr(ops, "rows_int8_planar", wrong, raising=False)
    monkeypatch.setattr(qsa_int8, "native_grouped", wrong)

    def run(heads):
        q = torch.empty(rows, heads, 256, dtype=torch.float16)
        return qsa_int8.dcp_grouped(
            q,
            view.key,
            view.value,
            indices,
            table,
            requests,
            torch.empty(q.shape),
            torch.empty(q.shape[:2]),
            view.key_scale,
            view.value_scale,
            local_width=1026,
        )

    with set_forward_context(None, _forward_config()):
        assert run(8) == 0  # A batch without prefill does not use the rows reader.
        get_forward_context().additional_kwargs["qsa_has_prefill"] = True
        assert run(8) == rows
    assert h8.call_count == 1
    wrong.assert_not_called()
