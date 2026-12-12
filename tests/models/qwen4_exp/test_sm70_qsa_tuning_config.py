# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM70 QSA tuning defaults and dispatch."""

import math
import os
from dataclasses import asdict
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from pydantic import ValidationError

from vllm import envs
from vllm.compilation.sm70_decode_graph import sm70_decode_graph_compilation
from vllm.config import KernelConfig, VllmConfig
from vllm.config.kernel import Sm70QsaTuningConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.forward_context import set_forward_context
from vllm.models.qwen4_exp.nvidia import qsa
from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops
from vllm.models.qwen4_exp.nvidia.ops import qsa_shared_key
from vllm.models.qwen4_exp.nvidia.ops.qsa_request_segments import (
    request_segments_unsupported,
)
from vllm.models.qwen4_exp.nvidia.ops.sm70_qsa_tuning import sm70_qsa_tuning
from vllm.utils.argparse_utils import FlexibleArgumentParser

pytestmark = pytest.mark.skip_global_cleanup
requires_interpreter = pytest.mark.skipif(
    os.getenv("TRITON_INTERPRET") != "1", reason="CPU interpreter"
)

LEGACY = (
    "VLLM_SM70_QSA_INDEXER_SCORE_TILE_MB",
    "VLLM_SM70_QSA_INDEXER_CUBLAS_MIN_ROWS",
    "VLLM_SM70_QSA_INDEXER_CUBLAS_MIN_SCORE_ELEMENTS",
    "VLLM_SM70_QSA_XQA_PAGE4_MIN_ROWS",
)


def _is_sm70(capability, device_id=None):
    return capability in (70, (7, 0))


@pytest.fixture(autouse=True)
def default_tuning(monkeypatch):
    envs.disable_envs_cache()
    for name in LEGACY:
        monkeypatch.delenv(name, raising=False)
    yield
    envs.disable_envs_cache()


def configure(*, uniform=False, **members):
    kernel = KernelConfig(sm70_qsa_tuning=Sm70QsaTuningConfig(**members))
    config = VllmConfig(kernel_config=kernel)
    return set_forward_context(None, config, is_uniform_decode=uniform)


def test_defaults_are_the_former_constants():
    assert asdict(Sm70QsaTuningConfig()) == {
        "score_tile_mb": 64,
        "cublas_min_rows": 512,
        "cublas_min_score_elements": 1024**2,
        "xqa_page4_min_rows": 64,
        "device_history_nonuniform_max_rows": 16,
        "fused_prepare_eager_max_rows": 16,
        "request_segments_min_rows_per_request": 2,
        "shared_key_min_rows": 2,
        "shared_key_single_request_max_rows": 8,
    }


def test_partial_override_keeps_other_defaults():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(
        ["--kernel-config", '{"sm70_qsa_tuning":{"cublas_min_rows":1024}}']
    )
    kernel = EngineArgs.from_cli_args(args).kernel_config
    assert kernel.sm70_qsa_tuning == Sm70QsaTuningConfig(cublas_min_rows=1024)
    defaults = KernelConfig(sm70_qsa_tuning={}).compute_hash()
    assert defaults == KernelConfig().compute_hash()
    assert kernel.compute_hash() != defaults


@pytest.mark.parametrize(
    "member", ["fused_prepare_eager_max_rows", "shared_key_single_request_max_rows"]
)
def test_native_row_limit(member):
    with pytest.raises(ValidationError, match=member):
        KernelConfig(sm70_qsa_tuning={member: 65})


def test_legacy_environment_still_wins(monkeypatch):
    monkeypatch.setenv("VLLM_SM70_QSA_INDEXER_CUBLAS_MIN_ROWS", "4096")
    with configure(cublas_min_rows=1024, xqa_page4_min_rows=32):
        assert qsa_ops._qsa_indexer_cublas_min_rows() == 4096
        assert qsa_ops._qsa_xqa_page4_rows(6, 32, False, False)


def _cublas_inputs(rows):
    q = torch.zeros(rows, 4, 128, dtype=torch.float16)
    cache = torch.zeros(2, 64, 1, 128, dtype=torch.float16)
    return q, cache, torch.zeros(1, 2, dtype=torch.int32)


def test_cublas_row_and_work_floors(monkeypatch):
    monkeypatch.setattr(qsa_ops, "_SM70_INDEXER_CUBLAS", True)
    monkeypatch.setattr(qsa_ops, "_SM70_QSA_SHORT_APPEND", False)
    monkeypatch.setattr(qsa_ops.current_platform, "is_device_capability", _is_sm70)
    assert qsa_ops._use_sm70_qsa_indexer_cublas(*_cublas_inputs(512))
    assert qsa_ops._qsa_indexer_cublas_work_supported(1024, 1024)
    with configure(cublas_min_rows=1024, cublas_min_score_elements=1024**2 + 1):
        # Below the raised floors the batch keeps the paged scorer.
        assert not qsa_ops._use_sm70_qsa_indexer_cublas(*_cublas_inputs(512))
        assert qsa_ops._use_sm70_qsa_indexer_cublas(*_cublas_inputs(1024))
        assert not qsa_ops._qsa_indexer_cublas_work_supported(1024, 1024)
    assert qsa_ops._use_sm70_qsa_indexer_cublas(*_cublas_inputs(512))


@requires_interpreter
def test_score_tile_size_does_not_change_scores(monkeypatch):
    rows, columns = 260, 768
    rng = torch.Generator().manual_seed(42)
    keys = torch.randn(columns, 128, dtype=torch.float16, generator=rng)
    q = torch.randn(rows, 4, 128, dtype=torch.float16, generator=rng)
    visible = torch.full((rows,), columns, dtype=torch.int32)
    mm = torch.mm
    monkeypatch.setattr(
        torch, "mm", lambda a, b, *, out_dtype: mm(a.float(), b.float())
    )

    def run(tile_mb):
        tiles = []

        def load_tile(start, stop):
            tiles.append(start)
            return keys[start:stop], torch.ones(stop - start, dtype=torch.int32)

        with configure(score_tile_mb=tile_mb):
            scores, _ = qsa_ops._qsa_mqa_cublas_tiles(q, visible, columns, load_tile)
        return scores, tiles

    one_tile, tiles = run(64)
    assert tiles == [0]
    # 1 MiB holds 256 columns of 260 rows x 4 heads: three tiles.
    split, tiles = run(1)
    assert tiles == [0, 256, 512]
    torch.testing.assert_close(split, one_tile, rtol=0, atol=0)


def test_xqa_page4_row_floor():
    assert qsa_ops._qsa_xqa_page4_rows(6, 64, False, False)
    with configure(xqa_page4_min_rows=128):
        # Fewer rows keep the Triton paged reader.
        assert not qsa_ops._qsa_xqa_page4_rows(6, 64, False, False)
        assert qsa_ops._qsa_xqa_page4_rows(6, 128, False, False)


def _segments_batch(requests, rows_per_request):
    rows = requests * rows_per_request
    q = torch.zeros((rows, 4, 128), dtype=torch.float16)
    cache = torch.zeros((8 * requests, 416, 1, 128), dtype=torch.float16)
    table = torch.arange(8 * requests, dtype=torch.int32).reshape(requests, 8)
    t2r = torch.arange(requests, dtype=torch.int32).repeat_interleave(rows_per_request)
    pos = torch.arange(rows, dtype=torch.int64) + 1000
    lens = torch.full((requests,), 2000, dtype=torch.int32)
    return q, cache, table, t2r, pos, lens


def test_request_segments_admission():
    assert request_segments_unsupported(*_segments_batch(32, 8)) is None
    assert request_segments_unsupported(*_segments_batch(8, 2)) is None
    assert request_segments_unsupported(*_segments_batch(32, 9)) == "rows"
    with configure(request_segments_min_rows_per_request=3):
        # Below the floor the batch keeps the paged scorer.
        assert request_segments_unsupported(*_segments_batch(8, 2)) == (
            "one_row_per_request"
        )
        assert request_segments_unsupported(*_segments_batch(8, 3)) is None


def _shared_key_reason(requests, rows):
    q = torch.zeros((rows, 4, 128), dtype=torch.float16)
    cache = torch.zeros((8, 64, 1, 128), dtype=torch.float16)
    table = torch.zeros((requests, 2), dtype=torch.int32)
    req = torch.zeros(rows, dtype=torch.int32)
    pos = torch.zeros(rows, dtype=torch.int64)
    lens = torch.zeros(requests, dtype=torch.int32)
    return qsa_shared_key.shared_key_reason(q, cache, table, req, pos, lens)


def test_shared_key_row_bands(monkeypatch):
    monkeypatch.setattr(
        qsa_shared_key.current_platform, "is_device_capability", _is_sm70
    )
    monkeypatch.setattr(qsa_shared_key, "load_operator", lambda: True)
    assert _shared_key_reason(1, 8) is None
    assert _shared_key_reason(1, 9) == "single_request_M9_64"
    assert _shared_key_reason(2, 9) is None
    assert _shared_key_reason(2, 64) is None
    assert _shared_key_reason(2, 65) == "requires_M2_64_H4_D128"
    with configure(shared_key_min_rows=3, shared_key_single_request_max_rows=4):
        assert _shared_key_reason(1, 2) == "requires_M2_64_H4_D128"
        assert _shared_key_reason(1, 4) is None
        assert _shared_key_reason(1, 5) == "single_request_M9_64"
        assert _shared_key_reason(2, 4) == "multiple_requests"
        assert _shared_key_reason(2, 5) is None


@requires_interpreter
@pytest.mark.parametrize(
    "requests,rows_per_request,member,limit",
    [
        (1, 4, "cublas_min_rows", 5),
        (1, 4, "cublas_min_score_elements", 17),
        (2, 2, "request_segments_min_rows_per_request", 3),
        (1, 2, "shared_key_min_rows", 3),
        (1, 4, "shared_key_single_request_max_rows", 3),
    ],
)
def test_indexer_paged_fallback_selects_the_expected_tokens(
    monkeypatch, requests, rows_per_request, member, limit
):
    rows = requests * rows_per_request
    q = torch.zeros(rows, 4, 128, dtype=torch.float16)
    q[..., 0] = 1
    cache = torch.zeros(requests, 4, 1, 128, dtype=torch.float16)
    cache[..., 0] = torch.arange(1, 5)[:, None]
    table = torch.arange(requests, dtype=torch.int32)[:, None]
    req = torch.arange(requests, dtype=torch.int32).repeat_interleave(rows_per_request)
    pos = torch.arange(16 - rows_per_request, 16).repeat(requests)
    lens = torch.full((requests,), 16, dtype=torch.int32)

    cublas = member.startswith("cublas_")
    segments = member.startswith("request_segments_")
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(qsa_ops.current_platform, "is_device_capability", _is_sm70)
    monkeypatch.setattr(qsa_ops, "_SM70_INDEXER_CUBLAS", cublas)
    monkeypatch.setattr(qsa_ops, "_SM70_QSA_SHORT_APPEND", False)
    monkeypatch.setattr(qsa_ops, "_SM70_QSA_MTP_TOPK", False)
    monkeypatch.setattr(envs, "VLLM_SM70_QSA_REQUEST_SEGMENTS", segments)
    monkeypatch.setattr(envs, "VLLM_SM70_QSA_COMPACT_TOPK", False)
    monkeypatch.setattr(qsa_ops, "_use_sm70_qsa_lexicographic_topk", lambda _: True)
    monkeypatch.setattr(qsa_shared_key, "load_operator", lambda: True)

    def unexpected(*args, **kwargs):
        pytest.fail("The batch must use the ordinary paged scorer")

    monkeypatch.setattr(qsa_ops, "_qsa_mqa_cublas", unexpected)
    monkeypatch.setattr(qsa_ops, "qsa_mqa_request_segments_paged", unexpected)
    monkeypatch.setattr(torch.ops, "vllm_sm70_qsa_indexer", NS(run_batch=unexpected))

    def select(scores, visible, out, topk):
        assert visible.tolist() == ((pos + 1) // 4).tolist()
        columns = torch.arange(scores.shape[1])
        valid = columns[None, :] < visible[:, None]
        expected = (4.0 / math.sqrt(128) * (columns + 1)).expand_as(scores)
        torch.testing.assert_close(scores[valid], expected[valid])
        out.copy_(scores.masked_fill(~valid, -torch.inf).topk(topk).indices)

    monkeypatch.setattr(qsa_ops, "_sm70_qsa_lexicographic_topk_op", lambda: select)
    overrides = {"cublas_min_rows": 1, "cublas_min_score_elements": 1}
    overrides[member] = limit
    with configure(**overrides):
        output = qsa_ops.qsa_select_paged_tokens(
            q,
            cache,
            table,
            req,
            pos,
            lens,
            8,
            4,
            shared_key_scoring=member.startswith("shared_key_"),
            max_seq_len=16,
        )
    expected = []
    for p in pos.tolist():
        end = (p + 1) // 4 * 4
        tokens = [*range(end - 4, end), *range(end - 8, end - 4), *range(end, p + 1)]
        expected.append(tokens + [-1] * (11 - len(tokens)))
    assert output.tolist() == expected


@requires_interpreter
def test_short_capture_keeps_long_replay_blocks_visible(monkeypatch):
    rows, columns = 8, 576
    q = torch.zeros(rows, 4, 128, dtype=torch.float16)
    q[..., 0] = 1
    cache = torch.zeros(9, 64, 1, 128, dtype=torch.float16)
    cache[..., 0] = torch.arange(columns).reshape(9, 64, 1)
    table = torch.arange(9, dtype=torch.int32)[None, :]
    request = torch.zeros(rows, dtype=torch.int32)
    positions = torch.arange(rows)
    lengths = torch.tensor([rows], dtype=torch.int32)
    capturing = True
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(qsa_ops.current_platform, "is_device_capability", _is_sm70)
    monkeypatch.setattr(qsa_ops, "_SM70_INDEXER_CUBLAS", True)
    monkeypatch.setattr(qsa_ops, "_SM70_QSA_MTP_TOPK", False)
    monkeypatch.setattr(envs, "VLLM_SM70_QSA_COMPACT_TOPK", False)
    monkeypatch.setattr(qsa_ops, "_use_sm70_qsa_lexicographic_topk", lambda _: True)

    def select(scores, visible, out, topk):
        valid = torch.arange(scores.shape[1])[None, :] < visible[:, None]
        indices = scores.masked_fill(~valid, -torch.inf).topk(topk).indices
        out.copy_(indices.masked_fill(~valid.gather(1, indices), -1))

    def unexpected_cublas(*args, **kwargs):
        pytest.fail("cuBLAS would record only 512 columns during capture")

    monkeypatch.setattr(qsa_ops, "_sm70_qsa_lexicographic_topk_op", lambda: select)
    monkeypatch.setattr(qsa_ops, "_qsa_gather_single_request_keys", unexpected_cublas)

    def run(bound):
        return qsa_ops.qsa_select_paged_tokens(
            q, cache, table, request, positions, lengths, 2048, 4, max_seq_len=bound
        )

    with configure(cublas_min_rows=8, cublas_min_score_elements=4096):
        run(rows)
        # Simulate replay: keep the captured host routing and update device metadata.
        positions.add_(4 * columns - rows)
        lengths.fill_(4 * columns)
        replay = run(rows)
    capturing = False
    eager = run(4 * columns)
    torch.testing.assert_close(replay, eager, rtol=0, atol=0)
    assert replay[-1, 0].item() == 4 * (columns - 1)


def _h4_route(monkeypatch, rows, uniform, **members):
    readers = {"H4": Mock(), "paged": Mock()}
    monkeypatch.setattr(qsa, "qsa_gpu_history", readers["H4"])
    monkeypatch.setattr(qsa_ops, "qsa_sparse_paged_attention", readers["paged"])
    impl = object.__new__(qsa.Qwen4ExpQSAFlashAttentionImpl)
    impl.head_size, impl.kv_cache_dtype = 256, "auto"
    impl.alibi_slopes, impl.sinks, impl.sliding_window = None, None, (-1, -1)
    layer = NS(
        topk_indices_buffer=torch.zeros(rows, 2048, dtype=torch.int32),
        qsa_dcp_sharded=False,
        sm70_qsa_device_history=True,
        sm70_qsa_tuning=Sm70QsaTuningConfig(**members),
        qsa_draft_native_scales=None,
        sm70_qsa_paged_int8_h6=False,
        sm70_qsa_prefill_page4=False,
        _k_scale_float=1.0,
        _v_scale_float=1.0,
    )
    query = torch.zeros(rows, 4, 256, dtype=torch.float16)
    kv_cache = torch.zeros(4, 2, 16, 1, 256, dtype=torch.float16)
    metadata = NS(
        num_actual_tokens=rows, max_query_len=rows, block_table=torch.zeros(1, 4)
    )
    with configure(uniform=uniform):
        impl.forward_qsa(
            layer,
            query,
            None,
            None,
            kv_cache,
            metadata,
            torch.empty_like(query),
            torch.zeros(rows, dtype=torch.int32),
            output_gate=query,
            query_positions=torch.zeros(rows, dtype=torch.int64),
            sequence_lengths=torch.ones(1, dtype=torch.int32),
        )
    return {name for name, reader in readers.items() if reader.called}


def test_device_history_nonuniform_row_limit(monkeypatch):
    assert _h4_route(monkeypatch, 16, uniform=False) == {"H4"}
    assert _h4_route(monkeypatch, 17, uniform=False) == {"paged"}
    limit = {"device_history_nonuniform_max_rows": 8}
    # Larger non-uniform batches use the general paged reader; uniform decode
    # keeps the native reader up to its 64 rows.
    assert _h4_route(monkeypatch, 9, uniform=False, **limit) == {"paged"}
    assert _h4_route(monkeypatch, 8, uniform=False, **limit) == {"H4"}
    assert _h4_route(monkeypatch, 9, uniform=True, **limit) == {"H4"}


@requires_interpreter
@pytest.mark.parametrize("heads", [4, 6])
def test_h4_and_xqa_paged_fallback_attention(monkeypatch, heads):
    rows = 9
    options = (
        {"device_history_nonuniform_max_rows": 8}
        if heads == 4
        else {"xqa_page4_min_rows": 10}
    )
    impl = NS(
        head_size=256,
        kv_cache_dtype="auto",
        alibi_slopes=None,
        sinks=None,
        sliding_window=(-1, -1),
    )
    width = 8 if heads == 4 else 2051
    indices = torch.full((rows, width), -1, dtype=torch.int32)
    indices[:, :2] = torch.tensor([0, 1])
    layer = NS(
        topk_indices_buffer=indices,
        sm70_qsa_device_history=heads == 4,
        sm70_qsa_tuning=Sm70QsaTuningConfig(**options),
        qsa_draft_native_scales=None,
        sm70_qsa_paged_int8_h6=False,
        sm70_qsa_prefill_page4=False,
        _k_scale_float=1.0,
        _v_scale_float=1.0,
    )
    query = torch.zeros(rows, heads, 256, dtype=torch.float16)
    cache = torch.zeros(1, 2, 16, 1, 256, dtype=torch.float16)
    cache[0, 1, 0].fill_(2)
    cache[0, 1, 1].fill_(5)
    metadata = NS(
        num_actual_tokens=rows,
        max_query_len=rows,
        block_table=torch.zeros(1, 1, dtype=torch.int32),
    )
    history = Mock()
    page4 = Mock()
    monkeypatch.setattr(qsa, "qsa_gpu_history", history)
    monkeypatch.setattr(qsa_ops, "_SM70_QSA_XQA_PAGE4", True)
    monkeypatch.setattr(qsa_ops, "_qsa_sparse_paged_attention_sm70_xqa_page4", page4)
    monkeypatch.setattr(qsa_ops.current_platform, "is_device_capability", _is_sm70)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    # Use the single-split launch. The CPU interpreter cannot reduce the
    # scalar boolean mask in the multi-split merge.
    monkeypatch.setattr(qsa_ops, "_qsa_sparse_launch_profile", lambda *_: (16, 1, 4))
    with configure(**options):
        out = qsa.Qwen4ExpQSAFlashAttentionImpl.forward_qsa(
            impl,
            layer,
            query,
            None,
            None,
            cache,
            metadata,
            torch.empty_like(query),
            torch.zeros(rows, dtype=torch.int32),
            output_gate=query,
            query_positions=torch.arange(2, rows + 2),
            sequence_lengths=torch.tensor([rows + 2], dtype=torch.int32),
        )
    history.assert_not_called()
    page4.assert_not_called()
    # Two equally weighted values and a zero output gate give (2 + 5) / 4.
    torch.testing.assert_close(out, torch.full_like(query, 1.75))


def test_fused_prepare_eager_row_limit(monkeypatch):
    def prepared(rows, decode_graph=False):
        x = torch.zeros(rows, 2048)
        qkv = torch.arange(2560, dtype=x.dtype).repeat(rows, 1)
        monkeypatch.setattr(
            qsa, "current_platform", NS(opaque_attention_op=lambda: False)
        )
        attention = Mock()
        monkeypatch.setattr(qsa, "qwen4_exp_qsa_with_output", attention)
        owner = NS(
            qkv_proj=lambda _: (qkv, None),
            indexer=NS(index_qk_proj=NS()),
            num_heads=4,
            num_kv_heads=1,
            head_dim=256,
            q_size=1024,
            kv_size=256,
            q_norm=lambda x: x + 1,
            k_norm=lambda x: x + 2,
            rotary_emb=lambda _pos, q, k: (q + 4, k + 8),
            layer_name="model.layers.3.self_attn",
            use_fused_qsa_prepare=True,
            sm70_qsa_tuning=sm70_qsa_tuning(),
            o_proj=lambda y: (y, None),
        )
        owner._project_qkv_gate = lambda *args: (
            qsa.Qwen4ExpQSAAttention._project_qkv_gate(owner, *args)
        )
        with sm70_decode_graph_compilation(decode_graph):
            qsa.Qwen4ExpQSAAttention.forward(owner, torch.arange(rows), None, x)
        _, _, query, key, value, _, gate, _ = attention.call_args.args
        if gate is None:
            assert query is key is value is qkv
            return True
        heads = qkv[:, :2048].reshape(rows, 4, 512)
        torch.testing.assert_close(query, heads[:, :, :256] + 5)
        torch.testing.assert_close(gate.view_as(query), heads[:, :, 256:])
        torch.testing.assert_close(key.flatten(1), qkv[:, 2048:2304] + 10)
        torch.testing.assert_close(value.flatten(1), qkv[:, 2304:])
        return False

    assert prepared(16)
    assert not prepared(17)
    with configure(fused_prepare_eager_max_rows=8):
        # Larger eager batches project in PyTorch.
        assert prepared(8)
        assert not prepared(9)
        assert prepared(9, decode_graph=True)
