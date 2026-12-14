# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.models.qwen4_exp.nvidia import qsa as owner
from vllm.models.qwen4_exp.nvidia.ops import qsa
from vllm.v1.attention.kv_cache_view import KVCacheView
from vllm.v1.attention.kv_codecs import INT8
from vllm.v1.worker import workspace

_SCHEMA = (
    "qsa_sparse_page4_fwd_d256_int8_sm70(Tensor(a!) out, Tensor q, Tensor k, "
    "Tensor v, Tensor sk, Tensor sv, Tensor pages, Tensor masks, "
    "Tensor lengths, float scale) -> ()"
)


class FakeReader:
    def __init__(self, fn, schema=_SCHEMA):
        self.default = NS(_schema=torch._C.parse_schema(schema))
        self.fn = fn

    def __call__(self, *args):
        self.fn(*args)


@pytest.mark.parametrize(
    "change",
    [
        "ok",
        "off",
        "unresolved",
        "v1",
        "small",
        "draft",
        "dcp",
        "host",
        "tp",
        "hidden",
        "heads",
        "dtype",
        "kv",
        "arch",
        "extension",
        "op",
    ],
)
def test_int8_initial_admission(monkeypatch, change):
    cfg = NS(
        kernel_config=NS(
            sm70_qsa_prefill_page4=None if change == "unresolved" else change != "off",
            long_context_kv=NS(enabled=change == "host"),
        ),
        use_v2_model_runner=change != "v1",
        scheduler_config=NS(max_num_batched_tokens=15 if change == "small" else 16),
        is_speculative_draft=change == "draft",
        parallel_config=NS(decode_context_parallel_size=2 if change == "dcp" else 1),
        model_config=NS(dtype=torch.bfloat16 if change == "dtype" else torch.float16),
    )
    monkeypatch.setattr(
        owner.current_platform, "is_device_capability", lambda c: change != "arch"
    )
    monkeypatch.setattr(
        owner, "has_sm70_flashnext_prefill_ops", lambda: change != "extension"
    )
    monkeypatch.setattr(owner, "has_qsa_prefill_page4_int8_op", lambda: change != "op")
    admit = owner._sm70_qsa_prefill_page4_admitted(
        cfg,
        "fp8_e4m3" if change == "kv" else "int8",
        2 if change == "tp" else 4,
        2560 if change == "hidden" else 2048,
        (6, 1, 256) if change == "heads" else (4, 1, 256),
    )
    assert admit is (change == "ok")
    if change == "op":
        # No INT8 extension does not disable the existing FP16 path.
        assert owner._sm70_qsa_prefill_page4_admitted(
            cfg, "float16", 4, 2048, (4, 1, 256)
        )


@pytest.mark.parametrize("block_size", [16, 32, 400])
@pytest.mark.parametrize(
    "mode",
    [
        "normal",
        "full",
        "off",
        "no_prefill",
        "dummy",
        "multi",
        "lane",
        "capture",
        "over",
        "no_bound",
        "no_small_bound",
        "no_op",
        "bad_abi",
        "short",
    ],
)
def test_int8_main_route(monkeypatch, block_size, mode):
    rows = 15 if mode == "short" else 32 if mode == "full" else 33
    q = torch.zeros((rows, 4, 256), dtype=torch.float16)
    output = torch.empty_like(q)
    # A padded physical page, with separately addressed K/V and scale planes.
    page_bytes = 2 * block_size * (256 + 4) + 64
    raw = torch.empty(2 * page_bytes, dtype=torch.int8)
    cache = raw.as_strided(
        (2, 2, block_size, 1, 260), (page_bytes, block_size * 260, 260, 260, 1)
    )
    view = KVCacheView.bind(cache, INT8, 256)
    view.key_scale.fill_(0.25)
    view.value_scale.fill_(0.75)
    ids = torch.full((rows, 2051), -1, dtype=torch.int32)
    slots = 2 if mode == "multi" else 1
    table = torch.zeros((slots, 2), dtype=torch.int32)
    requests = torch.zeros(rows, dtype=torch.int32)
    if mode == "multi":
        requests[rows // 2 :] = 1
    positions = torch.arange(rows, dtype=torch.int64)
    lengths = torch.full((slots,), rows, dtype=torch.int32)
    layer = NS(
        topk_indices_buffer=ids,
        qsa_draft_native_scales=None,
        sm70_qsa_paged_int8_h6=False,
        sm70_qsa_prefill_page4=mode != "off",
        _k_scale_float=1.0,
        _v_scale_float=1.0,
    )
    impl = NS(
        alibi_slopes=None,
        sinks=None,
        sliding_window=(-1, -1),
        kv_cache_dtype="int8",
        head_size=256,
    )
    metadata = NS(
        num_actual_tokens=rows,
        max_query_len=rows,
        max_seq_len=rows if mode == "no_small_bound" else 131072,
        block_table=table,
    )
    calls = []

    def plan(sel, bt, req, pos, lens, pages, masks, glens, block, blocks, group, small):
        assert sel.shape == (32, 2051)
        assert (block, blocks, group, small) == (block_size, 2, 16, True)
        assert pages.shape == masks.shape == (2, (rows + 3) // 4)
        calls.append("plan")

    def reader(out, query, k, v, sk, sv, pages, masks, glens, scale):
        assert out.shape == query.shape == (32, 4, 256)
        for actual, expected in zip(
            (k, v, sk, sv), (view.key, view.value, view.key_scale, view.value_scale)
        ):
            assert actual.data_ptr() == expected.data_ptr()
            assert actual.stride() == expected.stride()
        assert sk[0, 0, 0] == 0.25 and sv[0, 0, 0] == 0.75
        assert scale == 256**-0.5
        out.fill_(2)
        calls.append("int8")

    def baseline(query, k, v, sel, bt, req, out, **kwargs):
        assert kwargs["k_scale_cache"].data_ptr() == view.key_scale.data_ptr()
        assert kwargs["v_scale_cache"].data_ptr() == view.value_scale.data_ptr()
        assert kwargs["query_positions"].shape[0] == query.shape[0]
        out.fill_(3)
        calls.append("fallback")

    op = FakeReader(
        reader,
        _SCHEMA.replace("float scale", "int scale") if mode == "bad_abi" else _SCHEMA,
    )
    native = NS(qsa_sparse_page4_plan_sm70=plan)
    if mode != "no_op":
        native.qsa_sparse_page4_fwd_d256_int8_sm70 = op
    monkeypatch.setattr(torch.ops, "vllm_sm70_fn_prefill", native, raising=False)
    monkeypatch.setattr(
        owner,
        "get_forward_context",
        lambda: NS(additional_kwargs={"qsa_has_prefill": mode != "no_prefill"}),
    )
    monkeypatch.setattr(owner, "in_lane", lambda: mode == "lane")
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: mode == "capture"
    )
    monkeypatch.setattr(
        workspace, "_manager", workspace.WorkspaceManager(torch.device("cpu"))
    )
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(qsa, "qsa_sparse_paged_attention", baseline)
    monkeypatch.setattr(qsa, "_qsa_output_gate", lambda out, gate: out.mul_(0.5))
    bound = (
        32769
        if mode == "over"
        else None
        if mode in ("no_bound", "no_small_bound")
        else rows
    )
    owner.Qwen4ExpQSAFlashAttentionImpl.forward_qsa(
        impl,
        layer,
        q,
        q,
        q,
        cache,
        metadata,
        output,
        requests,
        None if mode == "full" else torch.zeros_like(q),
        positions,
        lengths,
        page4_metadata=NS(max_seq_len=bound, is_dummy_batch=mode == "dummy"),
    )
    if block_size == 400:
        assert calls == ["fallback"] and torch.all(output == 3)
    elif mode in ("normal", "no_small_bound"):
        assert calls == ["plan", "int8", "fallback"]
        assert torch.all(output[:32] == 1) and torch.all(output[32:] == 3)
    elif mode == "full":
        assert calls == ["plan", "int8"] and torch.all(output == 2)
    else:
        assert calls == ["fallback"] and torch.all(output == 3)


@pytest.mark.parametrize(
    "bad", ["missing", "dtype", "shape", "stride", "payload", "heads", "multi"]
)
def test_int8_layout_rejected(bad):
    q = torch.zeros((16, 4, 256), dtype=torch.float16)
    carrier = torch.empty((2, 2, 32, 1, 260), dtype=torch.int8)
    view = KVCacheView.bind(carrier, INT8, 256)
    k, v, sk, sv = view.key, view.value, view.key_scale, view.value_scale
    indices = torch.zeros((16, 2051), dtype=torch.int32)
    table = torch.zeros((1, 2), dtype=torch.int32)
    req = torch.zeros(16, dtype=torch.int32)
    positions = torch.arange(16, dtype=torch.int64)
    lengths = torch.ones(1, dtype=torch.int32)
    out = torch.empty_like(q)
    assert qsa._qsa_prefill_page4_int8_shape_supported(
        q, k, v, indices, table, req, positions, lengths, out, sk, sv
    )
    if bad == "missing":
        sk = None
    elif bad == "dtype":
        sk = sk.half()
    elif bad == "shape":
        sk = sk[:, :-1]
    elif bad == "stride":
        sv = torch.empty((2, 32, 1), dtype=torch.float32)
    elif bad == "payload":
        v = v.transpose(1, 3)
    elif bad == "heads":
        q = torch.empty((16, 8, 256), dtype=torch.float16)
    else:
        table = torch.zeros((2, 2), dtype=torch.int32)
        lengths = torch.ones(2, dtype=torch.int32)
    assert not qsa._qsa_prefill_page4_int8_shape_supported(
        q, k, v, indices, table, req, positions, lengths, out, sk, sv
    )


def test_real_torch_op_schema_detection(monkeypatch):
    lib = torch.library.Library("qsa_int8_q16_cpu_test", "DEF")
    lib.define(_SCHEMA)
    op = torch.ops.qsa_int8_q16_cpu_test.qsa_sparse_page4_fwd_d256_int8_sm70
    monkeypatch.setattr(
        torch.ops,
        "vllm_sm70_fn_prefill",
        NS(qsa_sparse_page4_fwd_d256_int8_sm70=op),
        raising=False,
    )
    assert qsa.has_qsa_prefill_page4_int8_op()


def test_unknown_schema_rejected(monkeypatch):
    for schema in (
        _SCHEMA.replace("Tensor(a!) out", "Tensor out"),
        _SCHEMA.replace("Tensor sk, Tensor sv", "Tensor sv, Tensor sk"),
        _SCHEMA.replace("-> ()", "-> Tensor"),
    ):
        monkeypatch.setattr(
            torch.ops,
            "vllm_sm70_fn_prefill",
            NS(qsa_sparse_page4_fwd_d256_int8_sm70=FakeReader(lambda *a: None, schema)),
            raising=False,
        )
        assert not qsa.has_qsa_prefill_page4_int8_op()
