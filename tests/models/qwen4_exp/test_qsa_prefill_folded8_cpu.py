# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the 1Cat TP4 QSA prefill row partition."""

import os
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from vllm.config import KernelConfig
from vllm.models.qwen4_exp.nvidia import indexer_qsa
from vllm.models.qwen4_exp.nvidia.ops import qsa

pytestmark = pytest.mark.skip_global_cleanup


def test_model_quantization_and_parallel_gate(monkeypatch):
    import vllm.distributed.parallel_state as parallel_state

    group = NS(world_size=4, rank_in_group=0)
    get_group = Mock(return_value=group)
    monkeypatch.setattr(parallel_state, "get_tp_group", get_group)
    monkeypatch.setattr(indexer_qsa, "ReplicatedLinear", lambda *a, **kw: nn.Identity())
    monkeypatch.setattr(indexer_qsa, "GemmaRMSNorm", lambda *a, **kw: nn.Identity())
    monkeypatch.setattr(indexer_qsa, "QSAKeyStateCache", NS)
    monkeypatch.setattr(indexer_qsa, "QSACompressedKeyCache", NS)
    monkeypatch.setattr(indexer_qsa, "qsa_index_dcp_sharded", lambda *a: False)
    parallel = NS(
        tensor_parallel_size=4,
        pipeline_parallel_size=1,
        decode_context_parallel_size=2,
        prefill_context_parallel_size=1,
    )
    cfg = NS(
        cache_config=NS(),
        model_config=NS(dtype=torch.float16, uses_mrope=False),
        kernel_config=KernelConfig(),
        parallel_config=parallel,
    )
    model = NS(
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        hidden_size=2560,
    )
    rotary = NS(rotary_dim=64, is_neox_style=True)
    for name, layers, expected in [
        ("awq", {}, False),
        ("modelopt_fp4", {}, True),
        (
            "modelopt_mixed",
            {"model.layers.0.mlp.experts": {"quant_algo": "NVFP4"}},
            True,
        ),
        (
            "modelopt_mixed",
            {"model.layers.0.mlp.experts": {"quant_algo": "FP8"}},
            False,
        ),
        ("modelopt_mixed", {"visual.proj": {"quant_algo": "NVFP4"}}, False),
    ]:
        quant = NS(get_name=lambda name=name: name, quantized_layers=layers)
        for wrapped in (False, True):
            obj = indexer_qsa.QSAIndexer(
                vllm_config=cfg,
                config=model,
                layer_id=0,
                rotary_emb=rotary,
                quant_config=NS(fallback=quant) if wrapped else quant,
            )
            assert (obj.prefill_tp_group is group) == expected
            assert obj.compressed_key_cache.dtype == torch.int8
            assert obj.raw_key_cache.dtype == torch.float16
    cfg.kernel_config.qsa_index_int8 = False
    parallel.prefill_context_parallel_size = 2
    obj = indexer_qsa.QSAIndexer(
        vllm_config=cfg,
        config=model,
        layer_id=0,
        rotary_emb=rotary,
        quant_config=NS(get_name=lambda: "modelopt_fp4"),
    )
    assert obj.prefill_tp_group is None
    assert obj.compressed_key_cache.dtype == obj.raw_key_cache.dtype == torch.float16


def test_indexer_forward_passes_tp_group(monkeypatch):
    group = NS(world_size=4, rank_in_group=0)
    rows = 4
    raw = NS(
        num_actual_tokens=rows,
        slot_mapping=None,
        block_table=None,
        query_start_loc=None,
        logical_positions=None,
    )
    compressed = NS(
        slot_mapping=None,
        k_work_metadata=None,
        block_table=None,
        token_to_req=None,
        logical_positions=None,
        seq_lens=None,
        query_start_loc_cpu=None,
        max_seq_len=None,
        seq_lens_cpu_upper_bound=None,
        index_dcp_world_size=1,
        index_dcp_rank=0,
        prefill_ranges=(),
    )
    indexer = _packed_indexer(monkeypatch, raw, compressed, group)
    select = Mock(return_value=torch.empty(0))
    monkeypatch.setattr(qsa, "qsa_select_paged_tokens", select)
    monkeypatch.setattr(
        indexer_qsa, "get_forward_context", lambda: NS(is_uniform_decode=False)
    )
    indexer_qsa.QSAIndexer.forward(indexer, torch.empty(rows, 640), torch.arange(rows))
    assert select.call_args.kwargs["tp_group"] is group


def _packed_indexer(monkeypatch, raw, compressed, group=None):
    monkeypatch.setattr(indexer_qsa, "qsa_pre_indexer", lambda *a, **kw: None)
    return NS(
        _metadata=lambda: (raw, compressed),
        index_qk_proj=NS(_sm70_qsa_input_packed=True, output_size=640),
        index_n_heads=4,
        index_kv_heads=1,
        index_head_dim=128,
        use_fused_pre_indexer=True,
        skip_topk=False,
        compress_ratio=4,
        token_topk=2048,
        rotary_emb=NS(cos_sin_cache=None),
        q_layernorm=NS(weight=None, variance_epsilon=1e-6),
        k_layernorm=NS(weight=None),
        raw_key_cache=NS(kv_cache=None, rope_position_cache=None),
        compressed_key_cache=NS(kv_cache=None),
        shared_key_scoring=False,
        fused_topk=False,
        prefill_tp_group=group,
    )


def test_indexer_projects_only_owned_q_rows_on_peer_prefill(monkeypatch):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.models.qwen4_exp.nvidia import sm70_hc_prefill_peer

    rows, rank = 4096, 1
    positions = torch.arange(rows)
    rope_positions = torch.stack((positions, positions + 1, positions + 3))
    table = torch.arange(16, dtype=torch.int32).view(1, 16)
    raw = NS(
        num_actual_tokens=rows,
        slot_mapping=None,
        block_table=table,
        query_start_loc=None,
        logical_positions=positions,
    )
    compressed = NS(
        slot_mapping=None,
        k_work_metadata=None,
        block_table=table,
        token_to_req=torch.zeros(rows, dtype=torch.int32),
        logical_positions=positions,
        seq_lens=torch.tensor([rows]),
        query_start_loc_cpu=torch.tensor([0, rows]),
        max_seq_len=rows,
        seq_lens_cpu_upper_bound=None,
        index_dcp_world_size=1,
        index_dcp_rank=0,
        prefill_ranges=((0, rows),),
    )
    group = NS(world_size=4, rank_in_group=rank)
    indexer = _packed_indexer(monkeypatch, raw, compressed, group)
    indexer.prefix = "model.layers.0.self_attn.indexer"
    proj = nn.Linear(2048, 640, bias=False, dtype=torch.float16)
    proj.requires_grad_(False)
    proj.weight.copy_(torch.randint(-2, 3, proj.weight.shape))
    proj.output_size = 640
    proj.quant_method = UnquantizedLinearMethod()
    indexer.index_qk_proj = proj
    monkeypatch.setattr(
        indexer_qsa, "get_forward_context", lambda: NS(is_uniform_decode=False)
    )
    monkeypatch.setattr(
        indexer_qsa, "hc_prefill_input_linear", lambda x, layer: layer(x)
    )
    _route_setup(monkeypatch)
    monkeypatch.setattr(
        qsa.envs, "VLLM_SM70_QSA_INDEXER_CUBLAS_MIN_SCORE_ELEMENTS", str(1024**2)
    )

    prepare = Mock()
    select = Mock(side_effect=lambda *args, **kw: args[8])
    monkeypatch.setattr(indexer_qsa, "qsa_pre_indexer", prepare)
    monkeypatch.setattr(qsa, "qsa_select_paged_tokens", select)
    x = torch.randint(-2, 3, (rows, 2048)).to(torch.float16)
    out = torch.empty((rows, 2051), dtype=torch.int32)
    indexer_qsa.QSAIndexer.forward(indexer, x, rope_positions, out)
    full_q, full_k, full_positions = prepare.call_args.args[:3]
    assert full_q.shape == (rows, 512)
    assert prepare.call_args.kwargs["q_positions"] is None
    assert not select.call_args.kwargs["q_already_folded8"]

    peer = NS(rank=rank, wait_ag_peers_ready=Mock())
    mm = Mock(wraps=torch.mm)
    monkeypatch.setattr(torch, "mm", mm)
    with sm70_hc_prefill_peer.hc_prefill_peer_context(peer):
        indexer_qsa.QSAIndexer.forward(indexer, x, rope_positions, out)
    peer.wait_ag_peers_ready.assert_called_once_with()
    assert [call.args[0].shape[0] for call in mm.call_args_list] == [512, 512]
    folded_q, full_height_k, k_positions = prepare.call_args.args[:3]
    folded_rows = torch.cat((positions[512:1024], positions[3072:3584]))
    torch.testing.assert_close(folded_q, full_q[folded_rows], rtol=0, atol=0)
    torch.testing.assert_close(full_height_k, full_k, rtol=0, atol=0)
    assert torch.equal(k_positions, full_positions)
    assert torch.equal(
        prepare.call_args.kwargs["q_positions"], rope_positions[:, folded_rows]
    )
    assert select.call_args.kwargs["q_already_folded8"]
    assert select.call_args.args[0].shape == (rows // 4, 4, 128)
    assert select.call_args.args[4] is positions
    assert select.call_args.args[8] is out


def test_sharded_mtp_draft_mixed_prefill_routes_all_rows(monkeypatch):
    from vllm.config import CUDAGraphMode
    from vllm.models.qwen4_exp.nvidia.ops import qsa_int8
    from vllm.v1.attention.kv_codecs import INT8
    from vllm.v1.worker.gpu.spec_decode.eagle.speculator import EagleSpeculator

    rows = 5 + 256
    starts = torch.tensor([0, 5, rows], dtype=torch.int32)
    positions = torch.cat((torch.arange(507, 512), torch.arange(256, 512)))
    requests = torch.repeat_interleave(
        torch.arange(2, dtype=torch.int32), starts.diff()
    )
    table = torch.arange(32, dtype=torch.int32).view(2, 16)
    raw = NS(
        num_actual_tokens=rows,
        slot_mapping=None,
        block_table=table,
        query_start_loc=starts,
        logical_positions=positions,
    )
    compressed = NS(
        slot_mapping=None,
        k_work_metadata=None,
        block_table=table,
        token_to_req=requests,
        logical_positions=positions,
        seq_lens=torch.tensor([512, 512], dtype=torch.int32),
        query_start_loc_cpu=starts,
        max_seq_len=512,
        seq_lens_cpu_upper_bound=None,
        index_dcp_world_size=4,
        index_dcp_rank=0,
    )
    indexer = _packed_indexer(monkeypatch, raw, compressed)
    indexer.prefix = "model.mtp.layers.0.indexer"
    indices = torch.full((rows, 2051), -1, dtype=torch.int32)
    monkeypatch.setattr(qsa, "qsa_select_paged_tokens", Mock(return_value=indices))

    calls = []
    monkeypatch.setitem(sys.modules, "vllm._sm70_qsa_device_C", NS())
    monkeypatch.setattr(
        qsa_int8.current_platform, "is_device_capability", lambda _: True
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        torch.ops.vllm_sm70_qsa_device,
        "rows_int8_planar",
        lambda q, *args: calls.append(("rows", q.shape[0])),
        raising=False,
    )
    monkeypatch.setattr(
        qsa_int8,
        "native_grouped",
        lambda q, *a, **kw: calls.append(("grouped", q.shape[0])),
    )

    k = torch.empty(32, 16, 1, 256, dtype=torch.int8)
    scales = torch.ones(k.shape[:-1])

    def model(*, hidden_states, positions, **kwargs):
        selection = indexer_qsa.QSAIndexer.forward(indexer, hidden_states, positions)
        query = hidden_states.new_empty((hidden_states.shape[0], 12, 256))
        written = qsa.qsa_dcp_sparse_paged_attention_sm70_grouped_page4(
            query,
            k,
            k,
            selection,
            table,
            requests,
            torch.empty_like(query, dtype=torch.float32),
            torch.empty(query.shape[:2]),
            INT8.name,
            1.0,
            1.0,
            scales,
            scales,
            local_width=1026,
        )
        calls.append(("written", written))
        return hidden_states

    speculator = EagleSpeculator.__new__(EagleSpeculator)
    speculator.model = model
    speculator.supports_mm_inputs = False
    speculator.vllm_config = NS(
        parallel_config=NS(data_parallel_size=1),
        kernel_config=KernelConfig(),
        compilation_config=NS(
            fast_moe_cold_start=False,
            static_forward_context={},
            max_cudagraph_capture_size=0,
        ),
    )
    speculator.input_buffers = NS(input_ids=torch.zeros(rows, dtype=torch.long))
    speculator.last_token_indices = starts[1:].long() - 1
    speculator.idx_mapping = torch.arange(2, dtype=torch.int32)
    speculator.current_draft_step = torch.tensor(0)
    speculator.draft_logits = None
    speculator.draft_tokens = torch.empty(2, 4, dtype=torch.long)
    speculator._sample_draft = Mock(return_value=torch.zeros(2, dtype=torch.long))

    # Each step-0 forward creates a fresh context. Keep the reader geometry fixed.
    for ranges, expected in [(((5, rows),), ("rows", 261)), ((), ("grouped", 256))]:
        compressed.prefill_ranges = ranges
        speculator.hidden_states = torch.empty(rows, 640, dtype=torch.float16)
        speculator.input_buffers.positions = positions.clone()
        calls.clear()
        speculator.prefill(2, rows, {}, {}, None, CUDAGraphMode.PIECEWISE)
        assert calls == [expected, ("written", expected[1])]


class Scored(Exception):
    def __init__(self, visible):
        self.visible = visible


@pytest.mark.parametrize(
    "rows,split,folded",
    [
        (1023, False, False),
        (1024, True, False),
        (2047, True, False),
        (2048, True, True),
        (2049, True, False),
        (2056, True, True),
        (16384, True, True),
        (16385, False, False),
    ],
)
def test_real_select_route_boundaries(monkeypatch, rows, split, folded):
    # Use the supported legacy 256-row tuning to exercise the 1024 boundary.
    _route_setup(monkeypatch, min_rows=256)
    visible = torch.arange(rows, dtype=torch.int32)
    monkeypatch.setattr(qsa, "_qsa_visible_blocks", lambda *a, **kw: visible)
    monkeypatch.setattr(
        qsa, "_qsa_mqa_cublas", lambda q, k, valid, v: (_ for _ in ()).throw(Scored(v))
    )
    rank = 1
    group = NS(world_size=4, rank_in_group=rank)
    with pytest.raises(Scored) as exc:
        _select(rows, group=group)
    if not split:
        chunk_rows = qsa._LOGITS_WORKSPACE_BYTES // (8192 * 4)
        expected = visible[:chunk_rows]
    elif folded:
        h = rows // 8
        expected = torch.cat(
            (
                visible[rank * h : (rank + 1) * h],
                visible[(7 - rank) * h : (8 - rank) * h],
            )
        )
    else:
        step = (rows + 3) // 4
        expected = visible[rank * step : (rank + 1) * step]
    assert torch.equal(exc.value.visible, expected)


def _route_setup(monkeypatch, min_rows=512):
    monkeypatch.setattr(qsa, "_SM70_INDEXER_CUBLAS", True)
    monkeypatch.setattr(
        qsa.envs, "VLLM_SM70_QSA_INDEXER_CUBLAS_MIN_ROWS", str(min_rows)
    )
    monkeypatch.setattr(qsa.current_platform, "is_device_capability", lambda *_: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        qsa,
        "_qsa_gather_single_request_keys",
        lambda *a: (torch.empty(0), torch.empty(0)),
    )


@pytest.mark.parametrize("reject_gate", ["shape", "work"])
def test_prefolded_q_bypasses_cublas_gates(monkeypatch, reject_gate):
    _route_setup(monkeypatch)
    shape_gate = Mock(return_value=reject_gate != "shape")
    work_gate = Mock(return_value=False)
    monkeypatch.setattr(qsa, "_use_sm70_qsa_indexer_cublas", shape_gate)
    monkeypatch.setattr(qsa, "_qsa_indexer_cublas_work_supported", work_gate)
    monkeypatch.setattr(qsa, "_use_sm70_qsa_request_segments", lambda *a: False)
    monkeypatch.setattr(qsa, "_qsa_visible_blocks", lambda _r, p, *_a: p)

    class Paged(Exception):
        pass

    monkeypatch.setattr(qsa, "qsa_mqa_paged", Mock(side_effect=Paged))
    rows = 4096
    positions = torch.arange(rows)
    local = torch.cat((positions[512:1024], positions[3072:3584]))
    full = positions[:, None, None].expand(-1, 4, 128).to(torch.float16)
    folded = full[local].contiguous()

    def score(q, keys, valid, visible):
        assert torch.equal(q, folded)
        raise Scored(visible)

    monkeypatch.setattr(qsa, "_qsa_mqa_cublas", score)
    group = NS(world_size=4, rank_in_group=1)
    cache = torch.empty(16, 64, 1, 128, dtype=torch.float16)
    table = torch.arange(16, dtype=torch.int32).view(1, 16)
    out = torch.empty((rows, 2051), dtype=torch.int32)

    def select(q, already_folded):
        return qsa.qsa_select_paged_tokens(
            q,
            cache,
            table,
            torch.zeros(rows, dtype=torch.int32),
            positions,
            torch.tensor([rows]),
            2048,
            4,
            out=out,
            max_seq_len=rows,
            tp_group=group,
            q_already_folded8=already_folded,
        )

    with pytest.raises(Scored) as exc:
        select(folded, True)
    assert torch.equal(exc.value.visible, local)
    shape_gate.assert_not_called()
    work_gate.assert_not_called()

    with pytest.raises(Paged):
        select(full, False)
    shape_gate.assert_called_once()
    assert work_gate.call_count == int(reject_gate == "work")


def _select(rows, group=None, world=1, requests=1, columns=8192):
    query = torch.zeros(rows, 4, 128, dtype=torch.float16)
    cache = torch.empty(1, 64, 1, 128, dtype=torch.float16)
    table = torch.zeros(requests, columns // 64, dtype=torch.int32)
    positions = torch.arange(rows, dtype=torch.int32)
    return qsa.qsa_select_paged_tokens(
        query,
        cache,
        table,
        torch.zeros_like(positions),
        positions,
        torch.full((requests,), columns * 4, dtype=torch.int32),
        2048,
        4,
        max_seq_len=columns * 4,
        index_dcp_world_size=world,
        tp_group=group,
    )


def test_default_per_rank_and_work_thresholds(monkeypatch):
    _route_setup(monkeypatch)
    monkeypatch.setattr(qsa, "_qsa_visible_blocks", lambda t, *a, **kw: t)
    monkeypatch.setattr(
        qsa, "_qsa_mqa_cublas", lambda q, k, valid, v: (_ for _ in ()).throw(Scored(v))
    )
    group = NS(world_size=4, rank_in_group=0)
    for rows, columns, expected in [
        (1024, 8192, 1024),
        (2048, 8192, 512),
        (2048, 1984, 2048),
        (2048, 2048, 512),
    ]:
        with pytest.raises(Scored) as exc:
            _select(rows, group, columns=columns)
        assert exc.value.visible.numel() == expected


def test_dcp_column_shards_do_not_row_split(monkeypatch):
    _route_setup(monkeypatch)
    monkeypatch.setattr(qsa, "_qsa_visible_blocks", lambda t, *a, **kw: t)
    monkeypatch.setattr(
        qsa, "_qsa_mqa_cublas", lambda q, k, valid, v: (_ for _ in ()).throw(Scored(v))
    )
    with pytest.raises(Scored) as exc:
        _select(2048, NS(world_size=4, rank_in_group=0), world=4)
    assert exc.value.visible.numel() == 2048


def test_multi_request_never_uses_row_split(monkeypatch):
    _route_setup(monkeypatch)

    class Batched(Exception):
        pass

    monkeypatch.setattr(
        qsa, "qsa_mqa_paged", lambda *a, **kw: (_ for _ in ()).throw(Batched())
    )
    monkeypatch.setattr(qsa, "_use_sm70_qsa_request_segments", lambda *a: False)
    with pytest.raises(Batched):
        _select(2048, NS(world_size=4, rank_in_group=0), requests=2)


def test_mixed_batch_request_split_keeps_replicated_scoring(monkeypatch):
    _route_setup(monkeypatch)
    monkeypatch.setattr(qsa, "_qsa_visible_blocks", lambda t, *a, **kw: t)
    monkeypatch.setattr(
        qsa, "_qsa_mqa_cublas", lambda q, k, valid, v: (_ for _ in ()).throw(Scored(v))
    )
    real_select = qsa.qsa_select_paged_tokens

    def select(*args, **kwargs):
        if args[0].shape[0] < 512:
            return args[8]
        return real_select(*args, **kwargs)

    monkeypatch.setattr(qsa, "qsa_select_paged_tokens", select)
    rows = 2050
    with pytest.raises(Scored) as exc:
        real_select(
            torch.zeros(rows, 4, 128, dtype=torch.float16),
            torch.empty(1, 64, 1, 128, dtype=torch.float16),
            torch.zeros(2, 128, dtype=torch.int32),
            torch.zeros(rows, dtype=torch.int32),
            torch.arange(rows, dtype=torch.int32),
            torch.full((2,), 32768, dtype=torch.int32),
            2048,
            4,
            query_start_loc_cpu=torch.tensor([0, 2, rows]),
            max_seq_len=32768,
            tp_group=NS(world_size=4, rank_in_group=0),
        )
    assert exc.value.visible.numel() == 2048


@pytest.mark.parametrize("tp", [4, 2])
@pytest.mark.parametrize("rows,folded", [(2048, True), (2049, False)])
def test_real_selector_gathers_all_chunks(monkeypatch, tp, rows, folded):
    _route_setup(monkeypatch, min_rows=256)
    monkeypatch.setattr(qsa, "_LOGITS_WORKSPACE_BYTES", 170 * 8192 * 4)
    monkeypatch.setattr(
        qsa,
        "_qsa_visible_blocks",
        lambda t, *a, **kw: torch.arange(rows, dtype=torch.int32),
    )
    monkeypatch.setattr(qsa, "_use_sm70_qsa_lexicographic_topk", lambda k: True)
    monkeypatch.setattr(qsa, "_qsa_mqa_cublas", lambda q, k, valid, v: (v[:, None], v))

    def topk(logits, visible, out, k):
        out.fill_(-1)
        out[:, 0] = logits[:, 0]

    monkeypatch.setattr(qsa, "_sm70_qsa_lexicographic_topk_op", lambda: topk)
    monkeypatch.setattr(
        torch.ops._C,
        "qsa_lexicographic_topk",
        lambda logits, visible, out, k, mtp: topk(logits, visible, out, k),
        raising=False,
    )
    step = (rows + tp - 1) // tp
    expected = []
    for rank in range(tp):
        if folded:
            segments = torch.arange(rows).chunk(2 * tp)
            indices = torch.cat((segments[rank], segments[-1 - rank]))
        else:
            indices = torch.arange(rank * step, min((rank + 1) * step, rows))
        blocks = torch.full((step, 512), -1, dtype=torch.int32)
        blocks[: len(indices), 0] = indices.int()
        expected.append(blocks)

    def expand(
        blocks, positions, lengths, requests, ratio, topk, out, *, folded8, folded4
    ):
        assert folded8 == (folded and tp == 4)
        assert folded4 == (folded and tp == 2)
        assert torch.equal(blocks, torch.cat(expected)[:rows])
        return out

    monkeypatch.setattr(qsa, "expand_qsa_block_indices_cuda", expand)
    for rank in range(tp):

        def gather(blocks, dim, rank=rank):
            assert dim == 0
            assert torch.equal(blocks, expected[rank])
            return torch.cat(expected)

        _select(rows, NS(world_size=tp, rank_in_group=rank, all_gather=gather))


def _interpret_bool_comparisons(monkeypatch):
    # This Triton interpreter version incorrectly retains the integer operand
    # dtype for comparisons. Restore boolean comparison results for CPU only.
    import numpy as np
    from triton.runtime.interpreter import InterpreterBuilder, TensorHandle

    from vllm.triton_utils import tl

    for name, op in {
        "SLT": np.less,
        "SLE": np.less_equal,
        "SGT": np.greater,
        "SGE": np.greater_equal,
        "ULT": np.less,
        "ULE": np.less_equal,
        "UGT": np.greater,
        "UGE": np.greater_equal,
        "EQ": np.equal,
        "NE": np.not_equal,
    }.items():
        monkeypatch.setattr(
            InterpreterBuilder,
            f"create_icmp{name}",
            lambda self, lhs, rhs, op=op: TensorHandle(op(lhs.data, rhs.data), tl.int1),
        )


@pytest.mark.parametrize("tp", [4, 2])
def test_folded_expansion_and_small_geometry_topk(monkeypatch, tp):
    # Exact tied scores deliberately exercise lower-column tie breaking.
    torch.manual_seed(4)
    rows, heads, dim, columns, k = 16, 2, 4, 12, 4
    queries = torch.randint(-2, 3, (rows, heads, dim), dtype=torch.float32)
    queries[0].zero_()
    keys = torch.randint(-2, 3, (columns, dim), dtype=torch.float32)
    keys[1] = keys[0]

    def select(q):
        scores = (q @ keys.T).clamp_min(0).sum(dim=1)
        return (
            torch.argsort(scores, dim=1, descending=True, stable=True)[:, :k]
            .sort(dim=1)
            .values.to(torch.int32)
        )

    whole = select(queries)
    assert whole[0].tolist() == list(range(k))
    assert bool(((whole == 0).any(dim=1) & (whole == 1).any(dim=1)).any())
    contiguous = torch.cat([select(chunk) for chunk in queries.chunk(tp)])
    assert torch.equal(contiguous, whole)
    segments = queries.chunk(2 * tp)
    shards = [select(torch.cat((segments[r], segments[-1 - r]))) for r in range(tp)]
    gathered = torch.cat(shards)
    assert not torch.equal(gathered, whole)

    def expand(
        blocks,
        _positions,
        _lengths,
        _requests,
        out,
        *_,
        COMPRESS_RATIO,
        FOLD_COUNT,
        **_launch_options,
    ):
        # All selected blocks are complete in this geometry. Undo the gathered
        # rank pairs before expanding their block IDs into token IDs.
        segments = blocks.chunk(FOLD_COUNT)
        logical = torch.cat(segments[::2] + segments[1::2][::-1])
        offsets = torch.arange(COMPRESS_RATIO, dtype=blocks.dtype)
        tokens = (logical[..., None] * COMPRESS_RATIO + offsets).flatten(1)
        out.fill_(-1)
        out[:, : tokens.shape[1]] = tokens

    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    if os.environ.get("TRITON_INTERPRET") == "1" and qsa.HAS_TRITON:
        # The interpreter runs the real expansion kernel on these CPU tensors.
        _interpret_bool_comparisons(monkeypatch)
    else:
        # Otherwise the CPU tensors cannot reach the GPU kernel, and Triton is
        # disabled on a host without an active driver.
        monkeypatch.setattr(qsa, "HAS_TRITON", True)
        monkeypatch.setattr(qsa, "_expand_qsa_indices_kernel", {(rows, 1): expand})
    positions = torch.full((rows,), 4 * k - 1, dtype=torch.int64)
    lengths = torch.full((1,), 4 * columns, dtype=torch.int32)
    req = torch.zeros(rows, dtype=torch.int32)
    baseline = qsa.expand_qsa_block_indices_cuda(
        whole, positions, lengths, req, 4, 4 * k
    )
    restored = qsa.expand_qsa_block_indices_cuda(
        gathered, positions, lengths, req, 4, 4 * k, folded8=tp == 4, folded4=tp == 2
    )
    assert torch.equal(restored, baseline)
    assert torch.equal(restored[:, : 4 * k : 4] // 4, whole)
