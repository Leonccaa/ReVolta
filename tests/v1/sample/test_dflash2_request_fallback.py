# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packing exact fallback requests must preserve request RNG and rejection."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm.model_executor.layers.logits_processor import CachedLogitsFallback
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
from vllm.v1.worker.gpu.sample.gumbel import apply_temperature
from vllm.v1.worker.gpu.sample.states import SamplingStates
from vllm.v1.worker.gpu.spec_decode.dflash2 import sparse_rejection
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample


def test_reference_mask_keeps_safe_rows():
    probe = torch.arange(21, 0, -1, dtype=torch.float32)[None].repeat(4, 1) / 8
    probe[2, -1] = probe[2, -2]
    assert not sparse_rejection._compact_target_reference_rows(probe).any()
    scaled = np.array([False, False, True, False])
    mask = sparse_rejection._compact_target_reference_rows(probe, scaled)
    np.testing.assert_array_equal(mask, scaled)


@pytest.mark.parametrize(
    "fallback_kind",
    ["partial", "all", "callable", "mask_idle", "mask_guarded"],
)
def test_cached_fallback_gathers_only_reference_rows(
    caplog_vllm, monkeypatch, fallback_kind
):
    caplog = caplog_vllm
    caplog.set_level("DEBUG", logger=sparse_rejection.__name__)
    # Three ragged requests, with permuted slot and input-buffer mappings.
    slots = torch.tensor([7, 2, 5])
    cu = torch.tensor([0, 1, 4, 6])
    indices = torch.arange(6) * 2
    expanded = torch.tensor([7, 2, 2, 2, 5, 5])
    local_pos = torch.tensor([0, 0, 1, 2, 0, 1])
    local_logits = torch.arange(6 * 24).reshape(6, 24).float()
    gather = Mock(side_effect=lambda rows: torch.cat((rows, rows + 144), dim=1))
    processor = SimpleNamespace(_gather_cached_logits=gather)
    fallback = CachedLogitsFallback(processor, local_logits)
    if fallback_kind == "callable":
        fallback = Mock(side_effect=fallback)

    model = SimpleNamespace(
        get_topk_tokens_and_logits=Mock(),
        get_topk_tokens_and_logits_with_fallback=Mock(
            return_value=(local_logits.long()[:, :21], local_logits[:, :21], fallback)
        ),
    )
    batch = SimpleNamespace(
        has_structured_output_reqs=False,
        num_reqs=3,
        num_tokens=12,
        is_prefilling_np=np.zeros(3, dtype=bool),
        idx_mapping=slots,
        idx_mapping_np=slots.numpy(),
        cu_num_logits=cu,
        cu_num_logits_np=cu.numpy(),
        expanded_idx_mapping=expanded,
        expanded_local_pos=local_pos,
        logits_indices=indices,
        input_ids=torch.arange(12) + 40,
        positions=torch.arange(12) + 100,
    )
    process = Mock(side_effect=lambda logits, *_: logits)
    states = SimpleNamespace(
        vocab_size=24,
        temperature=SimpleNamespace(np=np.ones(8), gpu=torch.ones(8)),
        top_p=SimpleNamespace(np=np.ones(8), gpu=torch.ones(8)),
        seeds=SimpleNamespace(gpu=torch.arange(8)),
        apply_temperature=Mock(),
    )
    reasoning_eos = (
        SimpleNamespace(active_requests=lambda _: [])
        if fallback_kind == "mask_idle"
        else SimpleNamespace(active_requests=lambda _: [1])
        if fallback_kind == "mask_guarded"
        else None
    )
    sampler = SimpleNamespace(
        reasoning_eos=reasoning_eos,
        sampling_states=states,
        penalties_state=SimpleNamespace(use_penalty=np.zeros(16, dtype=bool)),
        use_fp64_gumbel=False,
        apply_sampling_params=process,
    )
    rejection = SimpleNamespace(
        sampler=sampler, num_speculative_steps=2, fallback_count=None, compact_window=64
    )
    speculator = SimpleNamespace(
        draft_logits=torch.zeros(8, 2, 48),
        get_sparse_draft_logits=lambda: (None, None),
    )
    dense_sample = Mock(return_value=(torch.full((1, 3), 99), torch.tensor([2])))
    monkeypatch.setattr(sparse_rejection, "DFlash2Speculator", SimpleNamespace)
    monkeypatch.setattr(sparse_rejection, "sm70_dflash2_enabled", lambda *_: True)
    monkeypatch.setattr(
        sparse_rejection, "_supports_sparse_sampling_contract", lambda *_: True
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (7, 0))
    monkeypatch.setattr(sparse_rejection.envs, "VLLM_SPEC_DUMP_ALIGNMENT", False)
    monkeypatch.setattr(
        sparse_rejection,
        "_compact_target_reference_rows",
        lambda *_: np.array(
            [True, True, True, True, True, True]
            if fallback_kind == "all"
            else [False, False, True, False, False, False]
        ),
    )
    monkeypatch.setattr(sparse_rejection, "rejection_sample", dense_sample)
    monkeypatch.setattr(
        sparse_rejection,
        "dflash2_sparse_topk_rejection_sample",
        lambda *args, **kwargs: (
            torch.zeros(3, 3, dtype=torch.long),
            torch.ones(3, dtype=torch.long),
        ),
    )

    out = sparse_rejection.try_dflash2_sparse_target_rejection(
        model,
        speculator,
        rejection,
        SimpleNamespace(device=torch.device("cuda")),
        batch,
        None,
    )
    gather.assert_called_once()
    if fallback_kind == "all":
        assert isinstance(out, sparse_rejection.DFlash2LogitsFallback)
        torch.testing.assert_close(
            out.logits, torch.cat((local_logits, local_logits + 144), dim=1)
        )
        dense_sample.assert_not_called()
        assert "route=dense reason=reference_all requests=3" in caplog.text
        return
    guarded = int(fallback_kind == "mask_guarded")
    assert (
        "route=compact requests=3 reference_requests=1 "
        f"guarded={guarded}" in caplog.text
    )
    rows = slice(1, 4)
    # A mounted reasoning EOS mask with no guarded request gathers the very
    # same rows as a disabled one. Only guarded rows, which come from rank
    # local state, widen the gather to the whole batch.
    packed = fallback_kind in ("partial", "mask_idle")
    sent = local_logits[rows] if packed else local_logits
    torch.testing.assert_close(gather.call_args.args[0], sent)
    expected = torch.cat((local_logits[rows], local_logits[rows] + 144), dim=1)
    logits, reqs, reqs_np, pos, draft, local = process.call_args.args
    for actual, expected_arg in (
        (logits, expected),
        (reqs, expanded[rows]),
        (pos, batch.positions[indices[rows]]),
        (draft, batch.input_ids[indices[rows]]),
        (local, local_pos[rows]),
    ):
        torch.testing.assert_close(actual, expected_arg)
    np.testing.assert_array_equal(reqs_np, [2])
    args = dense_sample.call_args.args
    torch.testing.assert_close(args[2], draft)
    assert args[3].tolist() == [0, 3]
    torch.testing.assert_close(args[4], pos)
    assert args[5].tolist() == [2]
    torch.testing.assert_close(args[6], reqs)
    torch.testing.assert_close(args[7], local)
    assert out.sampled_token_ids.tolist() == [[0, 0, 0], [99, 99, 99], [0, 0, 0]]
    assert out.num_sampled.tolist() == [1, 2, 1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("batch_size", [2, 4, 8])
@pytest.mark.parametrize("ragged", [False, True])
@pytest.mark.parametrize("use_fp64", [False, True])
@pytest.mark.parametrize("vocab", [32768, 248320])
@pytest.mark.parametrize("wide_probe", [False, True])
@torch.inference_mode()
def test_partial_fallback_matches_dense_with_request_slot_permutation(
    monkeypatch, batch_size, ragged, use_fp64, vocab, wide_probe
):
    torch.manual_seed(260926)
    device = "cuda"
    # At 248320 tokens, packing reference requests can cross the SM70
    # top-k/top-p kernel's batch-dependent warp-count boundary. Cover that
    # real vocabulary as well as the smaller generic dispatch case.
    steps, slots = 7, 16
    counts = np.resize([1, 8, 5, 3], batch_size) if ragged else np.full(batch_size, 8)
    cu_np = np.concatenate(([0], counts.cumsum())).astype(np.int32)
    rows = int(cu_np[-1])
    mapping_np = np.array([7, 2, 11, 0, 6, 3, 9, 5][:batch_size])
    mapping = torch.tensor(mapping_np, dtype=torch.int32, device=device)
    cu = torch.tensor(cu_np, device=device)
    expanded = mapping.repeat_interleave(torch.tensor(counts, device=device))
    local = torch.cat([torch.arange(int(n), device=device) for n in counts]).int()
    positions = 8192 + expanded.long() * 32 + local
    target = torch.full((rows, vocab), -20.0, device=device)
    # Use unique, separated supports for safe rows, with a top-20 tie in
    # exactly one row of each fallback request.
    target[:, :21] = torch.arange(21, 0, -1, device=device).float() / 8
    ambiguous = np.array([1] if batch_size < 8 else [1, 5])
    for request in [0, *ambiguous]:
        target[int(cu_np[request]), : (80 if wide_probe else 24)] = 2.0
    ids = target.argsort(dim=-1, descending=True, stable=True)[
        :, : (64 if wide_probe else 21)
    ]
    values = target.gather(-1, ids)
    draft_ids = torch.arange(16, device=device).expand(slots, steps, 16).contiguous()
    draft_scores = torch.randn(slots, steps, 16, device=device) * 0.5
    draft_dense = torch.full((slots, steps, vocab), -float("inf"), device=device)
    draft_dense.scatter_(2, draft_ids, draft_scores)
    inputs = (local.long() % 16).int()
    # Exercise nonidentity logits_indices as well as ragged q1--q8 tails.
    input_buffer = torch.full((rows * 2,), -1, device=device, dtype=torch.int32)
    position_buffer = torch.zeros(rows * 2, device=device, dtype=torch.int64)
    indices = torch.arange(rows, device=device) * 2
    input_buffer[indices] = inputs
    position_buffer[indices] = positions
    temp_np = np.resize(np.array([0.7, 1.0, 1.3], dtype=np.float32), slots)
    p_np = np.resize(np.array([0.8, 0.95, 1.0], dtype=np.float32), slots)
    temp_np[mapping_np[ambiguous]] = 1.3
    temp_np[mapping_np[0]] = 1.0
    temperatures = torch.tensor(temp_np, device=device)
    top_ps = torch.tensor(p_np, device=device)
    seeds = torch.arange(slots, device=device, dtype=torch.int64) + 20260926
    calls = []

    def process(logits, expanded_idx, req_idx_np, pos, draft, local_pos):
        calls.append((logits.shape[0], req_idx_np.copy()))
        logits = logits.float().clone()
        apply_temperature(logits, expanded_idx, temperatures)
        return apply_top_k_top_p(
            logits,
            torch.full((logits.shape[0],), 20, device=device, dtype=torch.int32),
            top_ps[expanded_idx],
        )

    states = SimpleNamespace(
        vocab_size=vocab if wide_probe else 0,
        temperature=SimpleNamespace(np=temp_np, gpu=temperatures),
        top_p=SimpleNamespace(np=p_np, gpu=top_ps),
        seeds=SimpleNamespace(gpu=seeds),
    )
    states.apply_temperature = lambda x, mapping, idx: SamplingStates.apply_temperature(
        states, x, mapping, idx
    )
    sampler = SimpleNamespace(
        reasoning_eos=None,
        sampling_states=states,
        penalties_state=SimpleNamespace(use_penalty=np.zeros(16, dtype=bool)),
        use_fp64_gumbel=use_fp64,
        apply_sampling_params=process,
    )
    rejection = SimpleNamespace(
        sampler=sampler,
        num_speculative_steps=steps,
        fallback_count=None,
        compact_window=64,
    )
    batch = SimpleNamespace(
        has_structured_output_reqs=False,
        num_reqs=batch_size,
        idx_mapping_np=mapping_np,
        is_prefilling_np=np.zeros(batch_size, dtype=bool),
        idx_mapping=mapping,
        cu_num_logits_np=cu_np,
        cu_num_logits=cu,
        expanded_idx_mapping=expanded,
        expanded_local_pos=local,
        logits_indices=indices,
        input_ids=input_buffer,
        positions=position_buffer,
        num_tokens=rows * 2,
    )

    class Speculator:
        draft_logits = draft_dense

        def get_sparse_draft_logits(self):
            return draft_ids, draft_scores

    monkeypatch.setattr(sparse_rejection, "DFlash2Speculator", Speculator)
    monkeypatch.setattr(
        sparse_rejection.envs, "VLLM_SM70_DFLASH2_SPARSE_TARGET_REJECTION", True
    )
    monkeypatch.setattr(sparse_rejection.envs, "VLLM_SPEC_DUMP_ALIGNMENT", False)
    monkeypatch.setattr(
        sparse_rejection, "_supports_sparse_sampling_contract", lambda *args: True
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (7, 0))
    gather = Mock(side_effect=lambda logits: logits)
    processor = SimpleNamespace(_gather_cached_logits=gather)
    fallback = CachedLogitsFallback(processor, target)
    model = SimpleNamespace(
        get_topk_tokens_and_logits=lambda *args: (ids, values),
        get_topk_tokens_and_logits_with_fallback=lambda *args: (ids, values, fallback),
    )
    fallback_rows = int(counts[ambiguous].sum())
    for _ in range(8):
        seeds.add_(17)
        processed = process(target, expanded, mapping_np, positions, inputs, local)
        expected, num_expected = rejection_sample(
            processed,
            draft_dense,
            inputs,
            cu,
            positions,
            mapping,
            expanded,
            local,
            temperatures,
            seeds,
            steps,
            use_fp64=use_fp64,
        )
        calls.clear()
        actual = sparse_rejection.try_dflash2_sparse_target_rejection(
            model,
            Speculator(),
            rejection,
            torch.empty(rows, 4, device=device),
            batch,
            None,
        )
        assert calls[0][0] == fallback_rows
        np.testing.assert_array_equal(calls[0][1], mapping_np[ambiguous])
        assert torch.equal(actual.num_sampled, num_expected)
        valid = torch.arange(8, device=device)[None] < num_expected[:, None]
        assert torch.equal(actual.sampled_token_ids[valid], expected[valid])
    assert gather.call_count == 8
    assert all(call.args[0].shape[0] == fallback_rows for call in gather.call_args_list)


def test_wide_reference_guard_keeps_complete_cutoff_ties():
    probe = torch.full((5, 64), -20.0)
    probe[:, :24] = 1.0
    probe[:, :2] = 2.0
    probe[1].fill_(1.0)  # The shortlist truncates the top-k boundary.
    probe[2, 0] = 200.0  # Underflow does not affect candidate ordering.
    probe[3, 5:] = -float("inf")
    probe[4, 24:] = -float("inf")
    assert not sparse_rejection._compact_target_reference_rows(probe).any()
    mask = sparse_rejection._compact_target_reference_rows(probe, True)
    np.testing.assert_array_equal(mask, [False, True, False, False, False])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("amplitude", [0.01, 1.0, 20.0, 400.0])
def test_gpu_reference_guard_matches_cpu(amplitude):
    torch.manual_seed(270927)
    probe = (torch.randn(256, 64, device="cuda") * amplitude).half().float()
    probe = probe.sort(descending=True).values
    probe[0].fill_(1.0)  # Truncated top-k tie.
    probe[1, 5:] = -float("inf")
    scaled = np.arange(probe.shape[0]) % 2 == 0
    cpu = sparse_rejection._compact_target_reference_rows(probe, scaled)
    gpu = sparse_rejection._compact_target_reference_rows_gpu(probe, scaled)
    np.testing.assert_array_equal(cpu[:2], [True, False])
    np.testing.assert_array_equal(gpu, cpu)
