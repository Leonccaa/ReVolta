# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.v1.sample.ops import topk_topp_triton
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
from vllm.v1.sample.ops.topk_topp_triton import (
    apply_top_k_top_p_triton,
    sort_topk_with_vocab_ties,
)
from vllm.v1.worker.gpu.sample.states import SamplingStates


@pytest.fixture
def pivot_device():
    if os.environ.get("TRITON_INTERPRET") == "1":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    pytest.skip("CUDA or CPU Triton interpreter required")


def _assert_pivot_support(logits, actual, expected):
    kept = torch.isfinite(actual)
    expected_kept = torch.isfinite(expected)
    assert torch.equal(kept, expected_kept), (
        "unexpected (row, token) "
        f"{torch.nonzero(kept & ~expected_kept)[:12].tolist()}, "
        f"missing (row, token) {torch.nonzero(~kept & expected_kept)[:12].tolist()}"
    )
    assert torch.equal(actual[kept].view(torch.int32), expected[kept].view(torch.int32))
    assert torch.equal(actual[kept].view(torch.int32), logits[kept].view(torch.int32))
    assert torch.isneginf(actual[~kept]).all()


def _single_row_reference(logits, k, p):
    order = logits.argsort(dim=-1, descending=True, stable=True)
    if k is not None:
        order = order[:, : int(k[0])]
    values = logits.gather(1, order)
    if p is not None and p[0] < 1:
        # FP64 isolates the ordering rule from the cutoff kernels' FP32 scans.
        mass = values.double().softmax(dim=-1).cumsum(dim=-1)
        values[:, 1:].masked_fill_(mass[:, :-1] >= p[0], -float("inf"))
    return torch.full_like(logits, -float("inf")).scatter_(1, order, values)


def _sampling_states(vocab, device, params):
    state = object.__new__(SamplingStates)
    state.vocab_size = vocab
    for name, dtype in (
        ("top_k", np.int32),
        ("top_p", np.float32),
        ("temperature", np.float32),
        ("min_p", np.float32),
        ("seeds", np.int64),
    ):
        setattr(state, name, SimpleNamespace(np=np.empty(len(params), dtype=dtype)))
    state.num_logprobs = np.empty(len(params), dtype=np.int32)
    for slot, param in enumerate(params):
        state.add_request(slot, param)
    for entry in (state.top_k, state.top_p):
        entry.gpu = torch.as_tensor(entry.np, device=device)
    return state


def _rule_rows(vocab, device):
    tied = torch.full((vocab,), -20.0, device=device)
    tied[[5, 9, 13, 17]] = 0.0
    tied[[21, 25, 29, 33]] = -6.0
    kth = tied.clone()
    kth[37] = -6.0
    masked = torch.full_like(tied, -float("inf"))
    masked[[5, 9, 13, 17]] = 0.0
    underflow = masked.clone()
    underflow[3] = -120.0
    underflow[5] = -0.0
    return [
        (kth, 8, 1.0, [5, 9, 13, 17, 21, 25, 29, 33]),
        (tied, 8, 0.70, [5, 9, 13]),
        (masked, 8, 0.70, [5, 9, 13]),
        (masked, -1, 0.70, [5, 9, 13]),
        (underflow, -1, 1.0, [3, 5, 9, 13, 17]),
        (masked, 2, 1.0, [5, 9]),
    ]


@pytest.mark.parametrize(
    "case",
    range(6),
    ids=["k-tie", "p-tie", "pre-masked", "p-only", "p-off", "uniform-k"],
)
@pytest.mark.parametrize("batch_size", [1, 2, 5, 8, 40])
@pytest.mark.parametrize("neighbor_k", [8, -1])
def test_dense_cutoffs_do_not_depend_on_batch(
    pivot_device, batch_size, neighbor_k, case
):
    vocab = 32768 if pivot_device == "cuda" else 256
    neighbor = torch.full((vocab,), -20.0, device=pivot_device)
    neighbor[:8] = torch.arange(8, device=pivot_device)
    neighbors = SamplingParams(top_k=neighbor_k, top_p=0.70, seed=0)
    slots = np.arange(batch_size)
    mapping = torch.as_tensor(slots, device=pivot_device)
    row, k, p, expected_ids = _rule_rows(vocab, pivot_device)[case]
    row_params = SamplingParams(top_k=k, top_p=p, seed=0)
    for position in sorted({0, batch_size // 2, batch_size - 1}):
        params = [neighbors] * batch_size
        params[position] = row_params
        state = _sampling_states(vocab, pivot_device, params)
        logits = neighbor.repeat(batch_size, 1)
        logits[position] = row
        selection = slice(position, position + 1)
        expected = _single_row_reference(
            row[None], state.top_k.gpu[selection], state.top_p.gpu[selection]
        )
        assert (
            torch.nonzero(torch.isfinite(expected[0])).flatten().tolist()
            == expected_ids
        )
        actual = state.apply_top_k_top_p(logits, mapping, slots)
        _assert_pivot_support(row[None], actual[selection], expected)


def test_split_cutoff_matches_single_row_reference(pivot_device):
    vocab = 32768
    # Tie members span multiple splits and the stable prefix removes one.
    ids = [5, vocab // 4 + 9, vocab // 2 + 13, 3 * vocab // 4 + 17]
    logits = torch.full((2, vocab), -float("inf"), device=pivot_device)
    logits[:, ids] = 0.0
    logits[1, [101, 205]] = -6.0
    p = logits.new_tensor([0.70, 0.70])
    expected = torch.cat(
        [
            _single_row_reference(row[None], None, prob[None])
            for row, prob in zip(logits, p)
        ]
    )
    actual = logits.clone()
    topk_topp_triton._apply_topp_split(actual, None, p, -float("inf"), 8)
    _assert_pivot_support(logits, actual, expected)


def test_split_exhausted_rounds_use_exact_prefix(pivot_device):
    vocab = 32768
    random_row = torch.randn(4, vocab, generator=torch.Generator().manual_seed(491))[3]
    near_uniform_row = torch.arange(vocab, dtype=torch.float32) * 1e-6
    logits = torch.stack((random_row, near_uniform_row)).to(pivot_device)
    p = logits.new_tensor([0.954, 0.123])
    expected = torch.cat(
        [
            _single_row_reference(row[None], None, prob[None])
            for row, prob in zip(logits, p)
        ]
    )
    # The fixed-round pivot kept 24,610 and 3,983 IDs on these rows.
    assert torch.isfinite(expected).sum(-1).tolist() == [24606, 3974]
    actual = logits.clone()
    topk_topp_triton._apply_topp_split(actual, None, p, -float("inf"), 8)
    _assert_pivot_support(logits, actual, expected)
    if pivot_device == "cuda":
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual.copy_(logits)
            topk_topp_triton._apply_topp_split(actual, None, p, -float("inf"), 8)
        graph.replay()
        _assert_pivot_support(logits, actual, expected)


def _pivot_rows(vocab, rest, device):
    # Rows 0-1 have a tie at the smallest logit. Rows 2-3 include a
    # grammar-style nucleus when the remaining vocabulary is masked.
    logits = torch.full((4, vocab), rest, device=device)
    logits[:2, :24] = 1.0
    logits[:2, :2] = 2.0
    logits[2:, 100] = 5.0
    logits[2:, 200] = 3.0
    logits[2:, 300] = 2.5
    return logits


def _run_monolithic(logits, k, p, monkeypatch):
    # Call the monolithic launcher directly, including for small p-only batches.
    monkeypatch.setattr(
        topk_topp_triton.current_platform, "is_cuda_alike", lambda: False
    )
    actual = logits.clone()
    topk_topp_triton._topk_topp(
        actual,
        torch.empty_like(logits),
        logits.new_tensor(topk_topp_triton._PERCENTILE_TO_STD_TABLE),
        logits.new_tensor(topk_topp_triton._NORMAL_CDF_TO_SIGMA_TABLE),
        k,
        p,
        -float("inf"),
        logits.shape[0],
    )
    return actual


def test_monolithic_topp_orders_scores_that_share_a_probability(pivot_device):
    logits = torch.full((2, 248320), -20.0, device=pivot_device)
    logits[:, :12] = 2.0**-13 - 2.0**-24
    logits[:, 100:108] = 2.0**-13
    logits[:, 200] = 2.0
    params = [SamplingParams(top_k=20, top_p=0.95)] * 2
    state = _sampling_states(logits.shape[1], pivot_device, params)
    k, p = state.top_k.gpu[:1], state.top_p.gpu[:1]
    expected = _single_row_reference(logits[:1], k, p).expand_as(logits)
    assert torch.where(expected[0].isfinite())[0].tolist() == [
        *range(10),
        *range(100, 108),
        200,
    ]
    _assert_pivot_support(
        logits,
        apply_top_k_top_p_pytorch(logits.clone(), state.top_k.gpu, state.top_p.gpu),
        expected,
    )
    slots = np.arange(2)
    actual = state.apply_top_k_top_p(
        logits.clone(), torch.as_tensor(slots, device=pivot_device), slots
    )
    _assert_pivot_support(logits, actual, expected)


def test_monolithic_topp_resolves_near_uniform_joint_and_masked_rows(pivot_device):
    logits = torch.full((2, 248320), -float("inf"), device=pivot_device)
    hi = 2.0**-9
    lo = hi - 2.0**-20
    logits[0, :16] = hi
    logits[0, 16:21] = lo
    # Top-k is a no-op for this row after a grammar-style mask.
    logits[1, 0] = -20.0
    logits[1, 8192:8208] = hi
    logits[1, 8208:8212] = lo
    params = [SamplingParams(top_k=k, top_p=0.72) for k in (20, 50)]
    state = _sampling_states(logits.shape[1], pivot_device, params)
    expected = torch.full_like(logits, -float("inf"))
    expected[0, :15] = hi
    expected[1, 8192:8207] = hi
    for row in (slice(0, 1), slice(1, 2)):
        k, p = state.top_k.gpu[row], state.top_p.gpu[row]
        single = apply_top_k_top_p_pytorch(logits[row].clone(), k, p)
        _assert_pivot_support(logits[row], single, expected[row])
    slots = np.arange(2)
    actual = state.apply_top_k_top_p(
        logits.clone(), torch.as_tensor(slots, device=pivot_device), slots
    )
    _assert_pivot_support(logits, actual, expected)


def test_monolithic_topp_keeps_first_id_after_fp32_underflow(pivot_device):
    logits = torch.full((2, 32768), -20.0, device=pivot_device)
    # Top-k has work on the first row and is a no-op on the grammar-masked row.
    logits[1].fill_(-float("inf"))
    logits[:, 9:11] = 2.0
    params = [SamplingParams(temperature=1.0, top_k=20, top_p=1e-46)] * 2
    state = _sampling_states(logits.shape[1], pivot_device, params)
    assert state.top_p.np.tolist() == [0.0, 0.0]
    expected = torch.full_like(logits, -float("inf"))
    expected[:, 9] = logits[:, 9]
    for row in (slice(0, 1), slice(1, 2)):
        k, p = state.top_k.gpu[row], state.top_p.gpu[row]
        single = apply_top_k_top_p_pytorch(logits[row].clone(), k, p)
        _assert_pivot_support(logits[row], single, expected[row])
    slots = np.arange(2)
    actual = state.apply_top_k_top_p(
        logits.clone(), torch.as_tensor(slots, device=pivot_device), slots
    )
    _assert_pivot_support(logits, actual, expected)


def test_monolithic_topp_keeps_only_first_id_when_it_reaches_p(pivot_device):
    # The second token's weight (~8.5e-17) vanishes next to the first in FP64,
    # so a pivot search over the first two tokens cannot place the cut.
    logits = torch.full((2, 32768), -65.0, device=pivot_device)
    logits[0, 2:20] = -64.0
    logits[1].fill_(-float("inf"))
    logits[1, 2] = -64.0
    logits[:, 0] = 64.0
    logits[:, 1] = 27.0
    params = [SamplingParams(temperature=1.0, top_k=20, top_p=0.01)] * 2
    state = _sampling_states(logits.shape[1], pivot_device, params)
    expected = torch.full_like(logits, -float("inf"))
    expected[:, 0] = logits[:, 0]
    for row in (slice(0, 1), slice(1, 2)):
        k, p = state.top_k.gpu[row], state.top_p.gpu[row]
        single = apply_top_k_top_p_pytorch(logits[row].clone(), k, p)
        _assert_pivot_support(logits[row], single, expected[row])
    slots = np.arange(2)
    actual = state.apply_top_k_top_p(
        logits.clone(), torch.as_tensor(slots, device=pivot_device), slots
    )
    _assert_pivot_support(logits, actual, expected)


@pytest.mark.parametrize("top_k", [20, 0])
@pytest.mark.parametrize("third,kept", [(-30.0, (0, 1)), (-float("inf"), (0,))])
def test_topp_half_keeps_tied_leaders_below_p(pivot_device, top_k, third, kept):
    # vllm-project/vllm#72022: for scores [0, 0, -30] each leader has mass
    # 1 / (2 + exp(-30)) < 0.5, so the shortest prefix reaching top-p 0.5 holds
    # both. With the third token masked the first leader has exactly 0.5.
    logits = torch.full((1, 32768), -float("inf"), device=pivot_device)
    logits[0, :2] = 0.0
    logits[0, 2] = third
    params = [SamplingParams(temperature=1.0, top_k=top_k, top_p=0.5)]
    state = _sampling_states(logits.shape[1], pivot_device, params)
    expected = torch.full_like(logits, -float("inf"))
    expected[0, list(kept)] = 0.0
    k, p = state.top_k.gpu[:1], state.top_p.gpu[:1]
    single = apply_top_k_top_p_pytorch(logits.clone(), k, p)
    _assert_pivot_support(logits, single, expected)
    slots = np.arange(1)
    actual = state.apply_top_k_top_p(
        logits.clone(), torch.as_tensor(slots, device=pivot_device), slots
    )
    _assert_pivot_support(logits, actual, expected)


@pytest.mark.parametrize(
    "vocab,rest,top_k,top_p",
    [
        (vocab, rest, k, p)
        for vocab in (32768, 248320)
        for rest in (-float("inf"), 1.0)
        for k, p in (
            (20, None),
            (20, 1.0),
            (20, 0.8),
            (50, 0.95),
            (None, 0.95),
            (None, 0.8),
        )
        if (vocab, rest, k) != (248320, 1.0, None)
    ],
)
def test_pivot_kernel_cutoff_below_smallest_finite_logit(
    pivot_device, top_k, top_p, rest, vocab, monkeypatch
):
    logits = _pivot_rows(vocab, rest, pivot_device)
    k = None if top_k is None else logits.new_full((4,), top_k, dtype=torch.int32)
    p = None if top_p is None else logits.new_full((4,), top_p)
    expected = torch.cat(
        [
            _single_row_reference(
                logits[i : i + 1],
                None if k is None else k[i : i + 1],
                None if p is None else p[i : i + 1],
            )
            for i in range(logits.shape[0])
        ]
    )
    _assert_pivot_support(logits, _run_monolithic(logits, k, p, monkeypatch), expected)


@pytest.mark.parametrize("top_p", [0.95, 0.8])
def test_pivot_boundary_in_large_uniform_tail(pivot_device, top_p, monkeypatch):
    vocab = 248320
    logits = _pivot_rows(vocab, 1.0, pivot_device)
    p = logits.new_full((4,), top_p)
    actual = _run_monolithic(logits, None, p, monkeypatch)
    kept = torch.isfinite(actual)
    tied = logits == 1.0
    budget = (tied & kept).sum(dim=-1, keepdim=True)
    expected_mask = ~tied | (tied.cumsum(dim=-1) <= budget)
    _assert_pivot_support(
        logits, actual, logits.masked_fill(~expected_mask, -float("inf"))
    )
    # A token in this boundary group contributes about 4e-6 mass. The error
    # from summing FP32 tile partials can move several IDs within the group.
    weights = logits.double().softmax(dim=-1)
    mass = (weights * kept).sum(dim=-1)
    tail_weight = weights[:, -1]
    tile = 256 if pivot_device == "cpu" else 8192
    roundoff = ((vocab + tile - 1) // tile) * torch.finfo(torch.float32).eps
    assert ((mass >= p - roundoff) & (mass - tail_weight <= p + roundoff)).all()


@pytest.mark.parametrize("rows,top_k", [(1, 3), (65, None)])
def test_monolithic_cutoff_after_grammar_or_min_p(pivot_device, rows, top_k):
    # Three logits survive grammar or min_p masking. With p=0.95, the
    # nucleus needs all three. A pure top-p batch of 65 bypasses the split path.
    x = torch.full((rows, 4096), -float("inf"), device=pivot_device)
    x[:, 100] = 5.0
    x[:, 200] = 3.0
    x[:, 300] = 2.5
    k = (
        None
        if top_k is None
        else torch.full((rows,), top_k, dtype=torch.int32, device=pivot_device)
    )
    p = torch.full((rows,), 0.95, device=pivot_device)
    expected = apply_top_k_top_p_pytorch(x.clone(), k, p)
    actual = apply_top_k_top_p_triton(x.clone(), k, p)
    _assert_pivot_support(x, actual, expected)


@pytest.mark.parametrize(
    "rows,pattern,top_k,top_p,kept_per_row",
    [
        (1, "tied", 20, 0.79, 16),
        (1, "tied", None, 0.8, 19),
        (1, "tied", 20, None, 20),
        (1, "grammar", 20, 0.79, 16),
        (1, "grammar", None, 0.8, 19),
        (1, "grammar", 50, 0.8, 19),
        (1, "unique", 20, 0.8, None),
        (8, "unique", 20, 0.8, None),
    ],
)
def test_v2_filter_matches_pytorch_support(
    pivot_device, rows, pattern, top_k, top_p, kept_per_row
):
    vocab_size = 32768
    logits = torch.full(
        (rows, vocab_size),
        -float("inf") if pattern == "grammar" else -20.0,
        device=pivot_device,
    )
    if pattern == "unique":
        logits[:, :32] = torch.arange(32, 0, -1, device=pivot_device) / 8
    elif pattern == "grammar":
        logits[:, : 23 * 7 : 7] = 1.0
    else:
        logits[:, :23] = 1.0

    state = object.__new__(SamplingStates)
    state.vocab_size = vocab_size
    kn = np.full(rows, vocab_size if top_k is None else top_k, dtype=np.int32)
    pn = np.full(rows, 1.0 if top_p is None else top_p, dtype=np.float32)
    state.top_k = SimpleNamespace(np=kn, gpu=torch.tensor(kn, device=pivot_device))
    state.top_p = SimpleNamespace(np=pn, gpu=torch.tensor(pn, device=pivot_device))
    expected = apply_top_k_top_p_pytorch(
        logits.clone(),
        None if top_k is None else state.top_k.gpu,
        None if top_p is None else state.top_p.gpu,
    )
    actual = state.apply_top_k_top_p(
        logits.clone(), torch.arange(rows, device=pivot_device), np.arange(rows)
    )
    assert torch.equal(torch.isfinite(actual), torch.isfinite(expected)), (
        f"kept per row: actual={torch.isfinite(actual).sum(-1).tolist()}, "
        f"expected={torch.isfinite(expected).sum(-1).tolist()}"
    )
    assert torch.equal(actual, expected)
    if kept_per_row is not None:
        assert torch.isfinite(actual).sum(-1).tolist() == [kept_per_row] * rows


def test_dense_topp_boundary_preserves_order_and_value_bits(pivot_device):
    row = torch.full((256,), -float("inf"), device=pivot_device)
    row[[5, 9, 13, 17]] = row.new_tensor([-0.0, 0.0, -0.0, 0.0])
    logits = row.repeat(2, 1)
    p = logits.new_full((2,), np.nextafter(np.float32(0.75), np.float32(1)))
    for actual in (
        apply_top_k_top_p_pytorch(logits.clone(), None, p),
        apply_top_k_top_p_triton(logits.clone(), None, p),
    ):
        # FP32 implementations can resolve the CDF on either side of 0.75.
        # Only the last token in the boundary group may differ.
        expected = logits.clone()
        expected[~torch.isfinite(actual[:, 17]), 17] = -float("inf")
        _assert_pivot_support(logits, actual, expected)


@pytest.mark.parametrize("width", [21, 64, 128])
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_shortlist_order_preserves_radix_ties_and_value_bits(width, descending):
    torch.manual_seed(1540)
    ids = torch.stack(
        [torch.randperm(248320, device="cuda")[: width + 3] for _ in range(8)]
    )[:, :width]
    storage = torch.randn(8, width + 3, device="cuda")
    values = storage[:, :width]
    output = sort_topk_with_vocab_ties(
        values, ids, vocab_size=248320, descending=descending
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = sort_topk_with_vocab_ties(
            values, ids, vocab_size=248320, descending=descending
        )
    for amplitude in (0.1, 2.0):
        values.normal_(0, amplitude)
        values[:, :12] = 1.0
        values[:, 12:18] = torch.tensor(
            [-0.0, 0.0, -float("inf"), float("inf"), float("nan"), -float("nan")],
            device="cuda",
        )
        ordered_ids, permutation = ids.sort(dim=-1)
        ordered_values = values.gather(1, permutation)
        ordered_values, permutation = ordered_values.sort(
            dim=-1, descending=descending, stable=True
        )
        ordered_ids = ordered_ids.gather(1, permutation)
        graph.replay()
        assert torch.equal(output[1], ordered_ids)
        assert torch.equal(
            output[0].view(torch.int32), ordered_values.view(torch.int32)
        )
