# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU launch contracts; GPU score and top-k parity is a separate gate."""

import os
import weakref
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.models.qwen4_exp.common import qsa_cache
from vllm.models.qwen4_exp.common.qsa_index_codec import (
    decode_qsa_index_int8,
    encode_qsa_index_int8,
)
from vllm.models.qwen4_exp.nvidia.ops import qsa


@pytest.mark.parametrize(
    "bound,expected", [(None, None), ([], None), ([9, 8192, 0], 8192)]
)
def test_host_upper_bound(bound, expected):
    helper = getattr(qsa_cache, "_host_max_seq_len", None)
    assert helper is not None
    metadata = NS(
        seq_lens_cpu_upper_bound=None if bound is None else torch.tensor(bound)
    )
    assert helper(metadata) == expected


@pytest.mark.parametrize("split", [False, True])
def test_cublas_bound_never_reads_visible_tensor(monkeypatch, split):
    # Exercise the real entry and its recursive mixed-request split. Stop
    # immediately before the first CUDA key gather; no CUDA execution is faked.
    class NoHostRead:
        def max(self):
            raise AssertionError("device metadata read on host")

    class ReachedGather(Exception):
        pass

    monkeypatch.setattr(qsa, "_SM70_INDEXER_CUBLAS", True)
    monkeypatch.setattr(qsa.current_platform, "is_device_capability", lambda *_: True)
    monkeypatch.setattr(qsa, "_qsa_visible_blocks", lambda *_: NoHostRead())
    monkeypatch.setattr(qsa, "_qsa_indexer_cublas_work_supported", lambda *_: True)
    columns = []

    def gather(cache, table, width):
        columns.append(width)
        raise ReachedGather

    monkeypatch.setattr(qsa, "_qsa_gather_single_request_keys", gather)
    lengths = [5, 1024] if split else [1024]
    n = len(lengths)
    rows = sum(lengths)
    q = torch.zeros(rows, 4, 128, dtype=torch.float16)
    cache = torch.zeros(4, 64, 1, 128, dtype=torch.float16)
    table = torch.zeros(n, 200, dtype=torch.int32)
    # Short run never takes the cuBLAS path. Replace its paged scorer only
    # at the recursive call, leaving the long-request selection entry real.
    real_select = qsa.qsa_select_paged_tokens

    def select(*args, **kwargs):
        if args[0].shape[0] < 512:
            return args[8]
        return real_select(*args, **kwargs)

    monkeypatch.setattr(qsa, "qsa_select_paged_tokens", select)
    bounds = torch.tensor([131072, 8192] if split else [8192])
    with pytest.raises(ReachedGather):
        real_select(
            q,
            cache,
            table,
            torch.zeros(rows, dtype=torch.int32),
            torch.arange(rows),
            bounds,
            2048,
            4,
            query_start_loc_cpu=torch.tensor([0, 5, rows]) if split else None,
            max_seq_len=int(bounds.max()),
            seq_lens_cpu_upper_bound=bounds,
        )
    assert columns == [2048]


@pytest.mark.skipif(
    os.getenv("TRITON_INTERPRET") != "1", reason="CPU Triton interpreter required"
)
def test_int8_cublas_tile_offsets_and_visibility(monkeypatch):
    columns = 278
    encoded = encode_qsa_index_int8(torch.randn(16, 17, 1, 128, dtype=torch.float16))
    # A host bound can include columns of the next, not yet allocated page.
    table = torch.tensor([list(range(15, -1, -1)) + [-1]], dtype=torch.int32)
    q = torch.randn(2, 4, 128, dtype=torch.float16)
    visible = torch.tensor([268, 272], dtype=torch.int32)
    monkeypatch.setattr(qsa, "_qsa_indexer_score_tile_bytes", lambda: 1)
    mm = torch.mm
    previous = None

    def cpu_mm(a, b, *, out_dtype):
        assert a.dtype == b.dtype == torch.float16
        assert out_dtype == torch.float32
        nonlocal previous
        assert previous is None or previous() is None
        tile = mm(a.float(), b.float())
        previous = weakref.ref(tile)
        return tile

    monkeypatch.setattr(torch, "mm", cpu_mm)
    gathered = []

    def load_tile(start, stop):
        gathered.append((start, stop))
        return qsa._qsa_gather_single_request_keys(
            encoded, table, stop - start, column_start=start
        )

    scores, lengths = qsa._qsa_mqa_cublas_tiles(q, visible, columns, load_tile)
    assert gathered == [(0, 256), (256, 278)]
    keys = decode_qsa_index_int8(encoded.flip(0)).reshape(-1, 128)
    expected = (q.float() @ keys.float().T).relu().sum(1) / (128**0.5)
    torch.testing.assert_close(lengths, visible, rtol=0, atol=0)
    for i, length in enumerate(visible.tolist()):
        torch.testing.assert_close(scores[i, :length], expected[i, :length])
        assert torch.isneginf(scores[i, length:]).all()
    _, valid = qsa._qsa_gather_single_request_keys(encoded, table, 22, column_start=256)
    assert valid.tolist() == [1] * 16 + [0] * 6
