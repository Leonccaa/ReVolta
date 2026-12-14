# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.models.qwen4_exp.nvidia.ops.qsa import (
    _qsa_prefill_page4_int8_shape_supported,
)
from vllm.v1.attention.kv_cache_view import KVCacheView
from vllm.v1.attention.kv_codecs import INT8


def test_hot_page_layout_requires_matching_scale_strides():
    q = torch.zeros((16, 4, 256), dtype=torch.float16)
    carrier = torch.empty((4, 2, 4, 1, 260), dtype=torch.int8)
    view = KVCacheView.bind(carrier, INT8, 256)
    args = (
        q,
        view.key,
        view.value,
        torch.zeros((16, 2051), dtype=torch.int32),
        torch.zeros((1, 8), dtype=torch.int32),
        torch.zeros(16, dtype=torch.int32),
        torch.arange(16, dtype=torch.int64),
        torch.tensor([16], dtype=torch.int32),
        torch.empty_like(q),
        view.key_scale,
        view.value_scale,
    )
    assert _qsa_prefill_page4_int8_shape_supported(*args)
    bad = list(args)
    bad[-1] = torch.empty((4, 4, 1), dtype=torch.float32)
    assert not _qsa_prefill_page4_int8_shape_supported(*bad)


@pytest.mark.parametrize(
    "case",
    [
        "whole",
        "short",
        "split",
        "dummy",
        "multi",
        "lane",
        "lane_replay",
        "disabled",
        "missing_bound",
        "beyond",
    ],
)
def test_hot_q16_dispatch(monkeypatch, case):
    from types import SimpleNamespace as NS

    from vllm.models.qwen4_exp.nvidia import qsa
    from vllm.models.qwen4_exp.nvidia.host_kv import history
    from vllm.models.qwen4_exp.nvidia.ops import qsa as ops

    n = 17 if case != "short" else 7
    q = torch.ones((n, 4, 256), dtype=torch.float16)
    out = torch.empty_like(q)
    sel = torch.zeros((n, 2051), dtype=torch.int32)
    table = torch.tensor([[1, -1, 0, 2, 3]], dtype=torch.int32)
    k = torch.empty((4, 4, 1, 256), dtype=torch.int8)
    v = torch.empty_like(k)
    sk = torch.ones((4, 4, 1))
    sv = sk * 2
    shape = NS(planar_scales=True, decode_rows=1, prefill_gather="union")
    host = NS(
        key_cache=k,
        value_cache=v,
        hot_cache=NS(scale_kwargs=dict(k_scale_cache=sk, v_scale_cache=sv)),
        store=NS(shape=shape, hot_block_table=None),
    )
    layer = NS(
        topk_indices_buffer=sel,
        _k_scale_float=1.0,
        _v_scale_float=1.0,
        sm70_qsa_lane_page4=case == "lane",
        sm70_qsa_prefill_page4=case != "disabled",
    )
    impl = NS(
        sliding_window=(-1, -1), alibi_slopes=None, sinks=None, kv_cache_dtype="int8"
    )
    meta = NS(num_actual_tokens=n, max_query_len=n, block_table=table.clone())
    side = NS(
        is_dummy_batch=case == "dummy",
        max_seq_len=None
        if case == "missing_bound"
        else 32769
        if case == "beyond"
        else n,
    )
    calls = []

    def fill(h, ids, req, block, lengths, outputs, union, rows):
        union(table, req if case != "split" else req.clone(), outputs)

    def baseline(q, k0, v0, ids, ht, req, o, **kwargs):
        assert kwargs["query_positions"].tolist() == list(range(n - len(q), n))
        assert ht is table and k0 is k and v0 is v
        calls.append(("old", len(q)))
        o.fill_(2)

    def plan(ids, ht, req, pos, lens, *args):
        assert ht.data_ptr() == table.data_ptr() and args[-4] == 4

    def read(o, qq, k0, v0, a, b, *args):
        assert k0 is k and v0 is v and sk is a and sv is b
        calls.append(("new", len(qq)))
        o.fill_(1)

    monkeypatch.setattr(qsa, "in_lane", lambda: case.startswith("lane"))
    monkeypatch.setattr(history, "run_union_windows", fill)
    monkeypatch.setattr(ops, "qsa_sparse_paged_attention", baseline)
    monkeypatch.setattr(
        ops, "qsa_prefill_page4_workspace", lambda *args: (None, None, None)
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        torch.ops,
        "vllm_sm70_fn_prefill",
        NS(qsa_sparse_page4_plan_sm70=plan, qsa_sparse_page4_fwd_d256_int8_sm70=read),
        raising=False,
    )
    qsa.Qwen4ExpQSAFlashAttentionImpl.forward_qsa_host(
        impl,
        layer,
        host,
        q,
        meta,
        out,
        torch.zeros(n, dtype=torch.int32),
        torch.full((2 if case == "multi" else 1,), n, dtype=torch.int32),
        query_positions=torch.arange(n),
        page4_metadata=side,
    )
    if case in ("whole", "lane"):
        assert calls == [("new", 16), ("old", 1)]
        assert torch.all(out[:16] == 1) and torch.all(out[16:] == 2)
    else:
        assert calls == [("old", n)]
        assert torch.all(out == 2)
