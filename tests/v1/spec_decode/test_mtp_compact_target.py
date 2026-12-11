# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm.config import KernelConfig
from vllm.sampling_params import SamplingParams
from vllm.triton_utils import tl, tldevice, triton
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.sample import states as sampling_states
from vllm.v1.worker.gpu.sample.reasoning_eos import NUM_MASKED_EOS, ReasoningEOSState
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS, SamplingStates
from vllm.v1.worker.gpu.spec_decode import mtp_compact_target as compact
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    _dflash2_compact_target_row,
)

# The top-k Qwen recommends; any top-k up to the window samples compactly.
_TOP_K = 20


@triton.jit
def _interpreter_log1p(x):
    return tl.log(1.0 + x)


@pytest.fixture
def device(monkeypatch):
    if os.getenv("TRITON_INTERPRET") == "1":
        monkeypatch.setattr(compact, "_is_sm70", lambda _: True)
        monkeypatch.setattr(tldevice, "log1p", _interpreter_log1p)
        from triton.runtime.interpreter import InterpreterBuilder, TensorHandle

        # Interpreter 3.6 casts NumPy float comparison results back to the
        # operand dtype, which breaks bitwise ops on these declared predicates.
        for predicate, op in (("GE", np.greater_equal), ("LT", np.less)):

            def compare(builder, lhs, rhs, op=op):
                return TensorHandle(op(lhs.data, rhs.data), tl.int1)

            # Both are ordered float predicates (the `O` prefix).
            monkeypatch.setattr(InterpreterBuilder, f"create_fcmpO{predicate}", compare)
        # Triton's interpreter cannot cast the Python loop index in the
        # dense top-k/top-p kernel. Use the existing PyTorch reference on
        # these inputs; CUDA uses the real MRv2 dense filter without patches.
        monkeypatch.setattr(
            sampling_states,
            "apply_top_k_top_p",
            lambda logits, k, p, **_: apply_top_k_top_p_pytorch(logits, k, p),
        )
        return "cpu"
    if not compact._is_sm70(torch.device("cuda")):
        pytest.skip("requires SM70 or TRITON_INTERPRET=1")
    return "cuda"


def make_batch(
    c,
    device,
    vocab,
    use_fp64=False,
    *,
    k=5,
    max_k=5,
    drafts=None,
    temperatures=None,
    top_ps=None,
    top_ks=None,
):
    slots = max(12, c + 4)
    drafts = np.full(c, k, dtype=np.int32) if drafts is None else np.asarray(drafts)
    widths = drafts + 1
    order = [7, 2, 11, 0, 6, 3, 9, 5]
    order += [s for s in range(slots) if s not in order]
    idx = np.array(order[:c], dtype=np.int32)
    cu = np.insert(widths.cumsum(dtype=np.int32), 0, 0)
    rows = int(cu[-1])

    def tensor(data, **kwargs):
        return torch.tensor(data, device=device, **kwargs)

    def state(data, dtype):
        array = np.full(slots, data, dtype=dtype)
        return NS(np=array, gpu=tensor(array))

    states = object.__new__(SamplingStates)
    states.vocab_size = vocab
    states.temperature = state(0.0, np.float32)
    states.top_p = state(1.0, np.float32)
    states.top_k = state(vocab, np.int32)
    states.min_p = state(0.0, np.float32)
    states.seeds = state(0, np.int64)
    states.num_logprobs = np.full(slots, NO_LOGPROBS)
    for i, slot in enumerate(idx):
        states.add_request(
            slot,
            SamplingParams(
                temperature=1 if temperatures is None else temperatures[i],
                top_k=_TOP_K if top_ks is None else top_ks[i],
                top_p=0.95 if top_ps is None else top_ps[i],
                seed=17 + int(slot),
            ),
        )
    for s in (states.temperature, states.top_p, states.top_k, states.seeds):
        s.gpu.copy_(torch.from_numpy(s.np))

    sampler = object.__new__(Sampler)
    sampler.sampling_states = states
    sampler.compute_nans = False
    sampler.use_fp64_gumbel = use_fp64
    sampler.penalties_state = NS(use_penalty=np.zeros(slots), apply_penalties=Mock())
    sampler.logit_bias_state = NS(
        use_logit_bias=np.zeros(slots), apply_logit_bias=Mock()
    )
    sampler.bad_words_state = NS(
        num_bad_words=state(0, np.int32), apply_bad_words=Mock()
    )
    sampler.logprob_token_ids_state = NS(max_num_token_ids=lambda _: 0)
    sampler.logprobs_mode = "raw_logprobs"
    spec = NS(
        method="mtp",
        num_speculative_tokens=max_k,
        draft_sample_method="greedy",
        rejection_sample_method="standard",
    )
    rejection = RejectionSampler(sampler, spec, torch.device(device), compact_window=64)

    expanded = tensor(np.repeat(idx, widths))
    local = tensor(np.concatenate([np.arange(w, dtype=np.int32) for w in widths]))
    indices = torch.arange(1, rows * 2, 2, device=device)
    inputs = torch.zeros(rows * 2, dtype=torch.int32, device=device)
    positions = torch.zeros(rows * 2, dtype=torch.int64, device=device)
    positions[indices] = 8192 + expanded.long() * 32 + local
    batch = NS(
        num_reqs=c,
        num_tokens=rows * 2,
        num_draft_tokens=int(drafts.sum()),
        is_prefilling_np=np.zeros(c, dtype=bool),
        is_dummy_batch=False,
        has_structured_output_reqs=False,
        cu_num_logits_np=cu,
        cu_num_logits=tensor(cu),
        idx_mapping_np=idx,
        idx_mapping=tensor(idx),
        expanded_idx_mapping=expanded,
        expanded_local_pos=local,
        logits_indices=indices,
        input_ids=inputs,
        positions=positions,
        seq_lens=torch.full((c,), 10000, dtype=torch.int32, device=device),
    )
    hidden = torch.rand(rows * 2, 4, device=device)
    target = torch.full((rows, vocab), -14.0, dtype=torch.float16, device=device)
    # FP16 logits, IDs scattered across the vocabulary, with top-p cutting
    # inside top-20. Some proposals have p=0, some p>0; the first request
    # deterministically reaches bonus from a single-token nucleus on rows 0..4.
    ids = torch.as_tensor(
        np.random.default_rng(19).choice(vocab, 64, replace=False), device=device
    )
    target[:, ids] = torch.linspace(5, -3, 64, device=device).half()
    target[: drafts[0], ids[0]] = 16
    inputs[indices] = torch.where(local == 2, ids[3], ids[0]).int()
    inputs[indices[: widths[0]]] = ids[0].int()
    fallback = Mock(return_value=target)

    def probe(x, width):
        torch.testing.assert_close(x, hidden[indices], atol=0, rtol=0)
        order = target.argsort(dim=-1, descending=True, stable=True)
        top_ids = order[:, :width].contiguous()
        return top_ids, target.float().gather(-1, top_ids), fallback

    runner = NS(
        model=NS(
            compute_logits=Mock(return_value=target),
            get_mtp_target_topk_with_fallback=Mock(side_effect=probe),
        ),
        vllm_config=NS(kernel_config=KernelConfig()),
        speculative_config=spec,
        speculator=NS(draft_logits=None),
        sampler=sampler,
        rejection_sampler=rejection,
        device=torch.device(device),
        lora_config=None,
        req_states=NS(prefill_len=state(1024, np.int32)),
    )
    return runner, batch, hidden, target, fallback


def set_reasoning(runner, batch, device, positions, eos, *, end, tool, eos2=None):
    """Mark the requests at ``positions`` as reasoning, with their mask IDs."""
    reasoning = object.__new__(ReasoningEOSState)
    num_slots = len(runner.sampler.sampling_states.temperature.np)
    slots = torch.zeros((num_slots, 4), dtype=torch.int32, device=device)
    reasoning.requests = set()
    for position in positions:
        slot = int(batch.idx_mapping_np[position])
        reasoning.requests.add(slot)
        second = eos if eos2 is None else eos2
        slots[slot] = torch.tensor([eos + 1, second, end, tool], device=device)
    reasoning.slots = NS(gpu=slots)
    runner.sampler.reasoning_eos = reasoning
    return reasoning


def test_config_off_and_no_compile_hash_change():
    off = KernelConfig()
    on = KernelConfig(sm70_sparse_target_sampling=True)
    assert off.sm70_sparse_target_sampling is None  # unset until resolution
    assert on.sm70_sparse_target_sampling is True
    assert off.compute_hash() == on.compute_hash()


@pytest.mark.parametrize("window", [20, 64])
@torch.inference_mode()
def test_mtp_guarded_window_keeps_cross_window_ties_compact(device, window):
    vocab = 248320
    runner, batch, hidden, target, fallback = make_batch(2, device, vocab)
    runner.rejection_sampler.compact_window = window
    target[0, :1024] = 24
    target[0, 4200:4218] = 24.125
    dense, dense_counts, dense_rejected = GPUModelRunner.sample(
        runner, hidden, batch, None
    )
    runner.vllm_config.kernel_config.sm70_sparse_target_sampling = True
    result, counts, rejected = GPUModelRunner.sample(runner, hidden, batch, None)
    assert torch.equal(counts, dense_counts)
    assert torch.equal(rejected, dense_rejected)
    valid = torch.arange(6, device=device) < counts[:, None]
    assert torch.equal(result.sampled_token_ids[valid], dense.sampled_token_ids[valid])
    assert runner.model.get_mtp_target_topk_with_fallback.call_args.args[1] == window
    fallback.assert_not_called()
    runner.model.compute_logits.assert_called_once()


@pytest.mark.parametrize(
    "c,case,k,max_k",
    [
        (1, "hit", 5, 5),
        (2, "hit", 5, 5),
        (4, "reasoning", 5, 5),
        (8, "hit", 5, 5),
        (1, "ties", 5, 5),
        (1, "hit", 2, 3),
        (1, "hit", 2, 6),
        (1, "ties", 2, 6),
        (1, "hit", 3, 3),
        (2, "hit", 3, 5),
        (4, "reasoning", 3, 5),
        (1, "ties", 3, 5),
        (2, "hit", 4, 4),
        (8, "reasoning", 4, 5),
        # Batch sizes and draft counts outside the earlier 1-8 / K3-K5 range.
        (1, "hit", 1, 1),
        (9, "hit", 3, 3),
        (16, "reasoning", 2, 3),
        (3, "hit", 7, 7),
        (2, "reasoning_all", 3, 3),
    ],
)
@torch.inference_mode()
def test_mrv2_mtp_compact_vs_dense(caplog, device, c, case, k, max_k):
    caplog.set_level("DEBUG", logger=compact.__name__)
    vocab = 248320
    runner, batch, hidden, target, fallback = make_batch(
        c, device, vocab, use_fp64=c == 8, k=k, max_k=max_k
    )
    if case == "ties":
        target[(c - 1) * (k + 1), :65] = 24
    if case == "reasoning":
        # One reasoning request whose EOS is the top candidate of its first
        # row; its mask also depends on its proposals. The others sample
        # unmasked in the same compact batch.
        eos = int(target[k + 1].argmax())
        set_reasoning(runner, batch, device, [1], eos, end=vocab - 1, tool=vocab - 2)
    if case == "reasoning_all":
        # Every request reasons; the masked EOS ranks fourth on every row.
        eos = int(target[0].argsort(descending=True, stable=True)[3])
        set_reasoning(
            runner, batch, device, range(c), eos, end=vocab - 1, tool=vocab - 2
        )
    dense, dense_counts, dense_rejected = GPUModelRunner.sample(
        runner, hidden, batch, None
    )
    runner.model.compute_logits.assert_called_once()
    runner.model.get_mtp_target_topk_with_fallback.assert_not_called()
    # True and "device_top64" select the same compact mode.
    mode = "device_top64" if c % 2 else True
    runner.vllm_config.kernel_config.sm70_sparse_target_sampling = mode
    actual, counts, rejected = GPUModelRunner.sample(runner, hidden, batch, None)
    runner.model.compute_logits.assert_called_once()  # No dense projection.
    runner.model.get_mtp_target_topk_with_fallback.assert_called_once()
    fallback.assert_not_called()
    assert "SM70 MTP compact target route=compact" in caplog.text
    assert torch.equal(counts, dense_counts)
    assert torch.equal(rejected, dense_rejected)
    assert torch.all(counts + rejected == k + 1)
    assert (
        actual.sampled_token_ids.shape
        == dense.sampled_token_ids.shape
        == (c, max_k + 1)
    )
    assert (
        actual.sampled_token_ids.stride()
        == dense.sampled_token_ids.stride()
        == (max_k + 1, 1)
    )
    mask = torch.arange(max_k + 1, device=device) < counts[:, None]
    assert torch.equal(actual.sampled_token_ids[mask], dense.sampled_token_ids[mask])
    # The tied first row in the single-request case excludes the draft token.
    assert counts[0] == (1 if case == "ties" else k + 1)
    if c > 1 and k >= 2:
        assert torch.any(counts[1:] < k + 1)  # Residual.


@torch.inference_mode()
def test_mtp_compact_uses_original_seed_and_rejection_position(device):
    runner, batch, hidden, target, fallback = make_batch(1, device, 248320)
    row, slot = 4, int(batch.idx_mapping_np[0])
    target[row, target[row].argmax()] = 5.0
    batch.input_ids[batch.logits_indices[row + 1]] = target[row].argmin()
    seeds = runner.sampler.sampling_states.seeds
    residual = []
    for seed in (3, 51, 110, 453):
        seeds.np[slot] = seed
        seeds.gpu.copy_(torch.from_numpy(seeds.np))
        runner.vllm_config.kernel_config.sm70_sparse_target_sampling = False
        dense, dense_counts, dense_rejected = GPUModelRunner.sample(
            runner, hidden, batch, None
        )
        runner.vllm_config.kernel_config.sm70_sparse_target_sampling = True
        actual, counts, rejected = GPUModelRunner.sample(runner, hidden, batch, None)
        assert counts.item() == row + 1 and torch.equal(counts, dense_counts)
        assert torch.equal(rejected, dense_rejected)
        assert torch.equal(
            actual.sampled_token_ids[:, : row + 1],
            dense.sampled_token_ids[:, : row + 1],
        )
        residual.append(actual.sampled_token_ids[0, row].item())
    assert len(set(residual)) > 1
    assert runner.model.compute_logits.call_count == 4
    fallback.assert_not_called()


@pytest.mark.parametrize("reject_at", [0, 1, None])
@pytest.mark.parametrize("use_fp64", [False, True])
@torch.inference_mode()
def test_single_request_k2_uses_original_slot_and_seed(device, reject_at, use_fp64):
    runner, batch, hidden, target, fallback = make_batch(
        1, device, 248320, use_fp64, k=2, max_k=6
    )
    slot = int(batch.idx_mapping_np[0])
    row = 2 if reject_at is None else reject_at
    counts_expected = row + 1
    if reject_at is not None:
        top = target[row].argmax()
        target[row, top] = 5.0
        # This proposal is outside the compact support. Other rows before it
        # accept deterministically, so both residual positions are exercised.
        batch.input_ids[batch.logits_indices[reject_at + 1]] = target[row].argmin()
    seeds = runner.sampler.sampling_states.seeds
    sampled_at_branch = []
    for seed in (3, 51, 110, 453):
        seeds.np[slot] = seed
        seeds.gpu.copy_(torch.from_numpy(seeds.np))
        config = runner.vllm_config.kernel_config
        config.sm70_sparse_target_sampling = False
        dense, dense_counts, dense_rejected = GPUModelRunner.sample(
            runner, hidden, batch, None
        )
        config.sm70_sparse_target_sampling = True
        actual, counts, rejected = GPUModelRunner.sample(runner, hidden, batch, None)
        assert counts.item() == counts_expected
        assert rejected.item() == 3 - counts_expected
        assert torch.equal(counts, dense_counts)
        assert torch.equal(rejected, dense_rejected)
        assert torch.equal(
            actual.sampled_token_ids[:, :counts_expected],
            dense.sampled_token_ids[:, :counts_expected],
        )
        sampled_at_branch.append(actual.sampled_token_ids[0, row].item())
    # Validate that this probe actually distinguishes random streams.
    assert len(set(sampled_at_branch)) > 1
    assert runner.model.compute_logits.call_count == 4
    assert runner.model.get_mtp_target_topk_with_fallback.call_count == 4
    fallback.assert_not_called()


@pytest.mark.parametrize(
    ("drafts", "max_k"),
    [([2, 5], 5), ([2, 6], 6), ([2, 2], 5), ([1, 3, 0, 2], 3), ([3, 1], 3)],
)
@torch.inference_mode()
def test_mixed_widths_and_short_drafts_use_compact(device, drafts, max_k):
    runner, batch, hidden, _, fallback = make_batch(
        len(drafts), device, 248320, max_k=max_k, drafts=drafts
    )
    dense, dense_counts, dense_rejected = GPUModelRunner.sample(
        runner, hidden, batch, None
    )
    runner.vllm_config.kernel_config.sm70_sparse_target_sampling = True
    actual, counts, rejected = GPUModelRunner.sample(runner, hidden, batch, None)
    assert torch.equal(counts, dense_counts)
    assert torch.equal(rejected, dense_rejected)
    assert torch.equal(counts + rejected, torch.tensor(drafts, device=device) + 1)
    valid = torch.arange(max_k + 1, device=device) < counts[:, None]
    assert torch.equal(actual.sampled_token_ids[valid], dense.sampled_token_ids[valid])
    runner.model.compute_logits.assert_called_once()  # Only the dense run.
    runner.model.get_mtp_target_topk_with_fallback.assert_called_once()
    fallback.assert_not_called()


@torch.inference_mode()
def test_batch_with_requests_in_prefill_uses_compact(device):
    # Request 0 finishes its prefill in this step and keeps its bonus token;
    # request 2 is mid-prefill and samples nothing. Both have one logits row.
    runner, batch, hidden, _, fallback = make_batch(
        4, device, 248320, max_k=3, drafts=[0, 3, 0, 2]
    )
    batch.is_prefilling_np[[0, 2]] = True
    batch.seq_lens[0] = 1024
    batch.seq_lens[2] = 512
    dense, dense_counts, dense_rejected = GPUModelRunner.sample(
        runner, hidden, batch, None
    )
    runner.vllm_config.kernel_config.sm70_sparse_target_sampling = True
    actual, counts, rejected = GPUModelRunner.sample(runner, hidden, batch, None)
    assert torch.equal(counts, dense_counts)
    assert torch.equal(rejected, dense_rejected)
    assert (counts[0].item(), rejected[0].item()) == (1, 0)
    assert (counts[2].item(), rejected[2].item()) == (0, 0)
    valid = torch.arange(4, device=device) < counts[:, None]
    assert torch.equal(actual.sampled_token_ids[valid], dense.sampled_token_ids[valid])
    runner.model.compute_logits.assert_called_once()  # Only the dense run.
    runner.model.get_mtp_target_topk_with_fallback.assert_called_once()
    fallback.assert_not_called()


@pytest.mark.parametrize(
    "reason",
    [
        "not_sm70",
        "not_greedy_draft",
        "grammar",
        "lora",
        "temperature",
        "top_k",
        "no_top_k",
        "min_p",
        "penalties",
        "logit_bias",
        "logprobs",
        "bad_words",
        "compute_nans",
        "synthetic",
        "unsupported_target",
        "window_too_small",
        "reasoning_window_too_small",
    ],
)
def test_unsupported_batch_does_not_project(monkeypatch, reason):
    monkeypatch.setattr(compact, "_is_sm70", lambda _: reason != "not_sm70")
    runner, batch, hidden, _, _ = make_batch(2, "cpu", 248320, k=5, max_k=5)
    spec = runner.speculative_config
    sampler = runner.sampler
    states = sampler.sampling_states
    probe = runner.model.get_mtp_target_topk_with_fallback
    slot = batch.idx_mapping_np[-1]  # One request can force a whole-batch fallback.
    if reason == "not_greedy_draft":
        spec.draft_sample_method = "probabilistic"
    elif reason == "grammar":
        batch.has_structured_output_reqs = True
    elif reason in ("temperature", "top_k", "min_p"):
        # top_k: wider than the default window of 64.
        getattr(states, reason).np[slot] = dict(temperature=0, top_k=65, min_p=0.1)[
            reason
        ]
    elif reason == "no_top_k":
        states.top_k.np[slot] = states.vocab_size  # top_k=-1
    elif reason == "penalties":
        sampler.penalties_state.use_penalty[slot] = True
    elif reason == "logit_bias":
        sampler.logit_bias_state.use_logit_bias[slot] = True
    elif reason == "logprobs":
        states.num_logprobs[slot] = 0
    elif reason == "bad_words":
        sampler.bad_words_state.num_bad_words.np[slot] = 1
    elif reason == "compute_nans":
        sampler.compute_nans = True
    elif reason == "synthetic":
        runner.rejection_sampler.rejection_sample_method = "synthetic"
    elif reason == "unsupported_target":
        del runner.model.get_mtp_target_topk_with_fallback
    elif reason == "window_too_small":
        runner.rejection_sampler.compact_window = (
            compact.compact_window_needed(_TOP_K, False) - 1
        )
    elif reason == "reasoning_window_too_small":
        sampler.reasoning_eos = NS(active_requests=lambda _: [1])
        runner.rejection_sampler.compact_window = (
            compact.compact_window_needed(_TOP_K, True) - 1
        )
    assert (
        compact.try_mtp_compact_target_rejection(
            runner.model,
            spec,
            None,
            runner.rejection_sampler,
            hidden,
            batch,
            None,
            has_lora=reason == "lora",
        )
        is None
    )
    probe.assert_not_called()


@pytest.mark.parametrize("ties", [20, 21, 1024])
@torch.inference_mode()
def test_device_top64_cutoff_ties(monkeypatch, device, ties):
    runner, batch, hidden, target, fallback = make_batch(1, device, 248320, k=3)
    target[3].fill_(-14)
    target[3, :ties] = 24
    target[3, 4200:4218] = 24.125  # The nucleus also needs the lowest tied ID.
    k = torch.full((target.shape[0],), 20, dtype=torch.int32, device=device)
    p = torch.full_like(k, 0.95, dtype=torch.float32)
    dense = apply_top_k_top_p_pytorch(target.float(), k, p)
    assert dense[3].isfinite().nonzero().flatten().tolist() == [0, *range(4200, 4218)]

    seeds = runner.sampler.sampling_states.seeds
    for seed in (3, 51):
        seeds.np[batch.idx_mapping_np[0]] = seed
        seeds.gpu.copy_(torch.from_numpy(seeds.np))
        runner.vllm_config.kernel_config.sm70_sparse_target_sampling = False
        # Independently filter in PyTorch, then use the dense rejection
        # verifier with the original request slot, seed and absolute positions.
        with monkeypatch.context() as patch:
            patch.setattr(runner.sampler, "apply_sampling_params", lambda *args: dense)
            reference, ref_counts, ref_rejected = GPUModelRunner.sample(
                runner, hidden, batch, None
            )
        runner.vllm_config.kernel_config.sm70_sparse_target_sampling = "device_top64"
        actual, counts, rejected = GPUModelRunner.sample(runner, hidden, batch, None)
        fallback.assert_not_called()
        assert torch.equal(counts, ref_counts)
        assert torch.equal(rejected, ref_rejected)
        valid = torch.arange(6, device=device) < counts[:, None]
        assert torch.equal(
            actual.sampled_token_ids[valid], reference.sampled_token_ids[valid]
        )


@torch.inference_mode()
def test_eos_mask_keeps_mixed_batch_dense(device):
    runner, batch, hidden, target, fallback = make_batch(2, device, 248320, k=3)
    slot = int(batch.idx_mapping_np[1])
    eos = int(target[4].argmax())
    bias = runner.sampler.logit_bias_state
    bias.use_logit_bias[slot] = True

    def mask_eos(logits, expanded, idx, pos):
        # Exercise the public sampler's existing EOS/logit-bias fallback,
        # with one masked request and one ordinary request in the same batch.
        logits[expanded == slot, eos] = -float("inf")

    bias.apply_logit_bias.side_effect = mask_eos
    dense, dense_counts, dense_rejected = GPUModelRunner.sample(
        runner, hidden, batch, None
    )
    runner.vllm_config.kernel_config.sm70_sparse_target_sampling = "device_top64"
    actual, counts, rejected = GPUModelRunner.sample(runner, hidden, batch, None)
    runner.model.get_mtp_target_topk_with_fallback.assert_not_called()
    fallback.assert_not_called()
    assert (
        runner.model.compute_logits.call_count == bias.apply_logit_bias.call_count == 2
    )
    assert torch.equal(counts, dense_counts)
    assert torch.equal(rejected, dense_rejected)
    valid = torch.arange(6, device=device) < counts[:, None]
    assert torch.equal(actual.sampled_token_ids[valid], dense.sampled_token_ids[valid])
    assert eos not in actual.sampled_token_ids[1, : counts[1]].tolist()


def _window(scores, width):
    """Exact top window by score descending, then ID ascending."""
    order = torch.argsort(scores, dim=-1, descending=True, stable=True)[:, :width]
    return order.contiguous(), scores.gather(-1, order).contiguous()


@triton.jit
def _compact_keep_kernel(ids, logits, top_ks, top_ps, keep_out, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    _, _, keep, _ = _dflash2_compact_target_row(
        ids,
        logits,
        WIDTH,
        row,
        tl.load(top_ps + row),
        tl.load(top_ks + row),
        TOP_K=WIDTH,
        BLOCK_K=WIDTH,
    )
    col = tl.arange(0, WIDTH)
    tl.store(keep_out + row * WIDTH + col, keep.to(tl.int8))


def _kept_sets(runner, batch, target, reasoning=None):
    """IDs the compact window kernel keeps and IDs dense top-k/top-p keeps."""
    states = runner.sampler.sampling_states
    expanded = batch.expanded_idx_mapping
    top_ks, top_ps = states.top_k.gpu[expanded], states.top_p.gpu[expanded]
    scores = target.float()
    window = runner.rejection_sampler.compact_window
    ids, logits = _window(scores, window)
    dense = scores.clone()
    if reasoning is not None:
        drafts = batch.input_ids[batch.logits_indices]
        local = batch.expanded_local_pos
        ids, logits = reasoning.mask_window(ids, logits, expanded, drafts, local)
        reasoning.mask(dense, expanded, drafts, local)
    keep = torch.empty(ids.shape, dtype=torch.int8, device=ids.device)
    _compact_keep_kernel[(ids.shape[0],)](
        ids, logits.contiguous(), top_ks, top_ps, keep, WIDTH=window
    )
    dense = apply_top_k_top_p_pytorch(dense, top_ks, top_ps)
    compact_sets = [set(i[k.bool()].tolist()) for i, k in zip(ids, keep)]
    dense_sets = [set(row.isfinite().nonzero().flatten().tolist()) for row in dense]
    return compact_sets, dense_sets


def _mask_inputs(device):
    # Request 0 reasons on rows 0..4; request 1 does not (rows 5..7).
    expanded = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1], dtype=torch.int32, device=device)
    local = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2], dtype=torch.int32, device=device)
    return expanded, local


@torch.inference_mode()
def test_reasoning_window_bound_matches_the_mask(device):
    # compact_window_needed is the exactness bound of the reasoning window
    # mask: the window must hold the sampled top-k plus every ID the dense
    # mask can remove. The default window must meet it, and the dense mask
    # must remove no more IDs than the bound allows for.
    assert KernelConfig().compact_window >= compact.compact_window_needed(_TOP_K, True)
    vocab = 512
    state = object.__new__(ReasoningEOSState)
    slots = torch.tensor([[7 + 1, 300, 5, 6]], dtype=torch.int32, device=device)
    state.slots = NS(gpu=slots)
    logits = torch.zeros((1, vocab), device=device)
    zero = torch.zeros(1, dtype=torch.int32, device=device)
    state.mask(logits, zero, zero, zero)
    assert int(torch.isneginf(logits).sum()) == NUM_MASKED_EOS


@pytest.mark.parametrize("eos_rank", [0, 19, 21, 40, None])
@torch.inference_mode()
def test_window_mask_matches_dense_mask(device, eos_rank):
    vocab, width = 512, compact.compact_window_needed(_TOP_K, True)
    torch.manual_seed(5)
    scores = torch.randn(8, vocab, device=device).half().float()
    expanded, local = _mask_inputs(device)
    ranked = torch.argsort(scores[0], descending=True, stable=True)
    first = int(ranked[eos_rank]) if eos_rank is not None else int(ranked[-1])
    second = int(ranked[1 if eos_rank != 1 else 2])
    end, tool = vocab - 1, vocab - 2
    # Request 0's second proposal (the input of its row 2) is think end, so
    # its rows 2-4 predict tokens after reasoning; rows 0 and 1 mask both EOS.
    input_ids = torch.tensor([9, 10, end, 11, 12, 9, 10, 11], device=device)
    state = object.__new__(ReasoningEOSState)
    slots = torch.zeros((2, 4), dtype=torch.int32, device=device)
    slots[0] = torch.tensor([first + 1, second, end, tool], device=device)
    state.slots = NS(gpu=slots)

    dense = scores.clone()
    state.mask(dense, expanded, input_ids, local)
    want_ids, want_scores = _window(dense, _TOP_K)

    ids, window = _window(scores, width)
    ids, window = state.mask_window(ids, window, expanded, input_ids, local)
    assert torch.equal(ids[:, :_TOP_K], want_ids)
    assert torch.equal(window[:, :_TOP_K], want_scores)
    masked = torch.isneginf(dense).any(dim=-1).tolist()
    assert masked == [True, True, False, False, False, False, False, False]


@torch.inference_mode()
def test_temperature_and_top_p_requests_match_dense(device):
    runner, batch, hidden, _, fallback = make_batch(
        4,
        device,
        248320,
        k=3,
        temperatures=[0.6, 0.7, 1.3, 1.0],
        top_ps=[0.8, 1.0, 0.95, 0.5],
    )
    seeds = runner.sampler.sampling_states.seeds
    config = runner.vllm_config.kernel_config
    for seed in (3, 51, 110):
        seeds.np[batch.idx_mapping_np] = seed + np.arange(4)
        seeds.gpu.copy_(torch.from_numpy(seeds.np))
        config.sm70_sparse_target_sampling = False
        dense, dense_counts, dense_rejected = GPUModelRunner.sample(
            runner, hidden, batch, None
        )
        config.sm70_sparse_target_sampling = "device_top64"
        actual, counts, rejected = GPUModelRunner.sample(runner, hidden, batch, None)
        assert torch.equal(counts, dense_counts)
        assert torch.equal(rejected, dense_rejected)
        valid = torch.arange(6, device=device) < counts[:, None]
        assert torch.equal(
            actual.sampled_token_ids[valid], dense.sampled_token_ids[valid]
        )
    assert runner.model.get_mtp_target_topk_with_fallback.call_count == 3
    fallback.assert_not_called()


@pytest.mark.parametrize("c", [1, 2, 5, 8])
@torch.inference_mode()
def test_per_request_top_k_with_ties_matches_dense(caplog, device, c):
    # Each request keeps its own top-k from the window, at any batch position;
    # a top-k equal to the window still samples compactly.
    caplog.set_level("DEBUG", logger=compact.__name__)
    top_ks = [[1, 7, 20, 64, 33, 2, 64, 13][(i + c) % 8] for i in range(c)]
    runner, batch, hidden, target, fallback = make_batch(
        c, device, 248320, k=3, max_k=3, top_ks=top_ks
    )
    # On each request's second row, 70 IDs tie above every other score, so
    # both the k-th score and the top-p boundary fall inside the tie.
    target[batch.cu_num_logits_np[:-1] + 1, :70] = 24
    compact_sets, dense_sets = _kept_sets(runner, batch, target)
    assert compact_sets == dense_sets
    seeds = runner.sampler.sampling_states.seeds
    config = runner.vllm_config.kernel_config
    for seed in (3, 51):
        seeds.np[batch.idx_mapping_np] = seed + np.arange(c)
        seeds.gpu.copy_(torch.from_numpy(seeds.np))
        config.sm70_sparse_target_sampling = False
        dense, dense_counts, dense_rejected = GPUModelRunner.sample(
            runner, hidden, batch, None
        )
        config.sm70_sparse_target_sampling = "device_top64"
        actual, counts, rejected = GPUModelRunner.sample(runner, hidden, batch, None)
        assert torch.equal(counts, dense_counts)
        assert torch.equal(rejected, dense_rejected)
        valid = torch.arange(4, device=device) < counts[:, None]
        assert torch.equal(
            actual.sampled_token_ids[valid], dense.sampled_token_ids[valid]
        )
    assert "SM70 MTP compact target route=dense" not in caplog.text
    assert runner.model.get_mtp_target_topk_with_fallback.call_count == 2
    fallback.assert_not_called()


@pytest.mark.parametrize("top_k,route", [(62, "compact"), (63, "dense")])
@torch.inference_mode()
def test_reasoning_top_k_needs_room_for_masked_eos(caplog, device, top_k, route):
    caplog.set_level("DEBUG", logger=compact.__name__)
    # top_p=1 keeps the whole top-k, so 63 would need a candidate past the
    # window once both EOS IDs are masked.
    runner, batch, hidden, target, _ = make_batch(
        2, device, 248320, k=3, max_k=3, top_ks=[top_k, 5], top_ps=[1.0, 0.95]
    )
    eos, eos2 = target[0].float().topk(2).indices.tolist()
    reasoning = set_reasoning(
        runner, batch, device, [0], eos, end=248319, tool=248318, eos2=eos2
    )
    compact_sets, dense_sets = _kept_sets(runner, batch, target, reasoning)
    assert (compact_sets == dense_sets) == (route == "compact")
    config = runner.vllm_config.kernel_config
    config.sm70_sparse_target_sampling = False
    dense, dense_counts, _ = GPUModelRunner.sample(runner, hidden, batch, None)
    config.sm70_sparse_target_sampling = "device_top64"
    actual, counts, _ = GPUModelRunner.sample(runner, hidden, batch, None)
    assert f"SM70 MTP compact target route={route}" in caplog.text
    assert torch.equal(counts, dense_counts)
    valid = torch.arange(4, device=device) < counts[:, None]
    assert torch.equal(actual.sampled_token_ids[valid], dense.sampled_token_ids[valid])


@torch.inference_mode()
def test_eos_room_applies_only_to_reasoning_requests(caplog, device):
    # Only the reasoning request (top_k=5) needs room for the masked EOS IDs;
    # the request that has finished reasoning may use the whole window.
    caplog.set_level("DEBUG", logger=compact.__name__)
    runner, batch, hidden, target, _ = make_batch(
        2, device, 248320, k=3, max_k=3, top_ks=[64, 5]
    )
    eos = int(target[4].argmax())
    set_reasoning(runner, batch, device, [1], eos, end=248319, tool=248318)
    config = runner.vllm_config.kernel_config
    config.sm70_sparse_target_sampling = False
    dense, dense_counts, _ = GPUModelRunner.sample(runner, hidden, batch, None)
    config.sm70_sparse_target_sampling = "device_top64"
    actual, counts, _ = GPUModelRunner.sample(runner, hidden, batch, None)
    assert "SM70 MTP compact target route=compact" in caplog.text
    assert torch.equal(counts, dense_counts)
    valid = torch.arange(4, device=device) < counts[:, None]
    assert torch.equal(actual.sampled_token_ids[valid], dense.sampled_token_ids[valid])
