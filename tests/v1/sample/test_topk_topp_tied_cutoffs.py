# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.v1.sample.ops import topk_topp_triton
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
from vllm.v1.sample.ops.topk_topp_triton import (
    apply_top_k_top_p_triton,
    sort_topk_with_vocab_ties,
)
from vllm.v1.worker.gpu.sample.states import SamplingStates
from vllm.v1.worker.gpu.spec_decode.dflash2 import sparse_rejection
from vllm.v1.worker.gpu.spec_decode.dflash2.sparse_rejection import (
    _compact_target_requires_reference,
)


@pytest.fixture
def pivot_device():
    if os.environ.get("TRITON_INTERPRET") == "1":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    pytest.skip("CUDA or CPU Triton interpreter required")


def _assert_pivot_support(logits, actual, expected):
    kept = torch.isfinite(actual)
    assert torch.equal(actual, logits.masked_fill(~kept, -float("inf")))
    # Equal logits at a top-p boundary are interchangeable. Check the exact
    # number kept at each value as well as the original value at each token.
    assert torch.equal(actual.sort().values, expected.sort().values)


@pytest.mark.parametrize("vocab", [32768, 248320])
@pytest.mark.parametrize("rest", [-float("inf"), 1.0])
@pytest.mark.parametrize(
    "top_k,top_p",
    [(20, None), (20, 1.0), (20, 0.8), (50, 0.95), (None, 0.95), (None, 0.8)],
)
def test_pivot_kernel_cutoff_below_smallest_finite_logit(
    pivot_device, top_k, top_p, rest, vocab
):
    # Rows 0-1 have a tie at the smallest logit. Rows 2-3 include a
    # grammar-style nucleus when the remaining vocabulary is masked.
    x = torch.full((4, vocab), rest, device=pivot_device)
    x[:2, :24] = 1.0
    x[:2, :2] = 2.0
    x[2:, 100] = 5.0
    x[2:, 200] = 3.0
    x[2:, 300] = 2.5
    k = (
        None
        if top_k is None
        else torch.full((4,), top_k, dtype=torch.int32, device=pivot_device)
    )
    p = None if top_p is None else torch.full((4,), top_p, device=pivot_device)
    expected = apply_top_k_top_p_pytorch(x.clone(), k, p)

    # Call the monolithic launcher directly, including for small p-only batches.
    actual = x.clone()
    topk_topp_triton._topk_topp(
        actual,
        torch.empty_like(x),
        x.new_tensor(topk_topp_triton._PERCENTILE_TO_STD_TABLE),
        x.new_tensor(topk_topp_triton._NORMAL_CDF_TO_SIGMA_TABLE),
        k,
        p,
        -float("inf"),
        x.shape[0],
    )
    _assert_pivot_support(x, actual, expected)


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
        (1, "tied", 20, 0.8, 19),
        (1, "tied", None, 0.8, 19),
        (1, "tied", 20, None, 23),
        (1, "grammar", 20, 0.8, 19),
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


def test_compact_guard_only_rejects_ambiguous_cutoffs():
    unique = torch.arange(21, 0, -1, dtype=torch.float32)[None] / 8
    assert not _compact_target_requires_reference(unique, 1.0, 0.95)
    k_tie = unique.clone()
    k_tie[:, -1] = k_tie[:, -2]
    assert _compact_target_requires_reference(k_tie, 1.0, 1.0)
    p_tie = torch.ones(1, 21)
    p_tie[:, :2] = 2.0
    p_tie[:, -1] = -20.0
    assert _compact_target_requires_reference(p_tie, 1.0, 0.95)
    assert not _compact_target_requires_reference(p_tie, 1.0, 1.0)


@pytest.mark.parametrize("temperature", [0.5, 1.0, 2.0])
def test_compact_guard_checks_each_rows_sampling_parameters(temperature):
    unique = torch.arange(21, 0, -1, dtype=torch.float32) / 8
    tied = torch.ones(21)
    tied[:2] = 2.0
    tied[-1] = -20.0
    probe = torch.stack((unique, tied, tied))
    temperatures = np.array([1.0, temperature, temperature], dtype=np.float32)
    top_p = np.array([1.0, 1.0, 0.95], dtype=np.float32)
    # Using the first request's top_p for the whole batch misses the final
    # row's split tie, changing the retained vocabulary support.
    assert not _compact_target_requires_reference(probe, 1.0, 1.0)
    expected = any(
        _compact_target_requires_reference(probe[i : i + 1], t, p)
        for i, (t, p) in enumerate(zip(temperatures, top_p))
    )
    assert expected
    assert _compact_target_requires_reference(probe, temperatures, top_p) == expected


@pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1", reason="CPU Triton interpreter required"
)
@pytest.mark.parametrize(
    ("temperatures", "top_ps"),
    [([0.5, 2.0, 1.0], [0.95, 0.9, 1.0]), ([1.0, 2.0, 0.1], [0.8, 0.9, 0.8])],
)
def test_compact_rejection_uses_request_mapping_and_variable_row_counts(
    monkeypatch, temperatures, top_ps
):
    class Speculator:
        def get_sparse_draft_logits(self):
            return None, None

    monkeypatch.setattr(sparse_rejection, "DFlash2Speculator", Speculator)
    monkeypatch.setattr(
        sparse_rejection.envs, "VLLM_SM70_DFLASH2_SPARSE_TARGET_REJECTION", True
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (7, 0))
    monkeypatch.setattr(
        sparse_rejection, "_supports_sparse_sampling_contract", lambda *args: True
    )
    probe = torch.ones(3, 21)
    probe[:, :2] = 2.0
    probe[:, -1] = -20.0
    states = SimpleNamespace(
        vocab_size=256,
        temperature=SimpleNamespace(
            np=np.array(temperatures), gpu=torch.tensor(temperatures)
        ),
        top_p=SimpleNamespace(np=np.array(top_ps)),
    )
    states.apply_temperature = lambda x, mapping, idx: SamplingStates.apply_temperature(
        states, x, mapping, idx
    )
    batch = SimpleNamespace(
        has_structured_output_reqs=False,
        num_reqs=2,
        idx_mapping_np=np.array([2, 0]),
        cu_num_logits_np=np.array([0, 1, 3]),
        expanded_idx_mapping=torch.tensor([2, 0, 0]),
    )
    # Request 2 is unambiguous; the two rows of request 0 need the reference.
    # No GPU sampling should be attempted after detecting the split tie.
    result = sparse_rejection.try_dflash2_sparse_target_rejection(
        SimpleNamespace(
            get_topk_tokens_and_logits=lambda *args: (
                torch.arange(21).expand(3, -1),
                probe,
            )
        ),
        Speculator(),
        SimpleNamespace(
            sampler=SimpleNamespace(reasoning_eos=None, sampling_states=states)
        ),
        SimpleNamespace(device=SimpleNamespace(type="cuda")),
        batch,
        None,
    )
    assert result is None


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
