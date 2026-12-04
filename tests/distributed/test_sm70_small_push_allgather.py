# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Captured small TP4 all-gathers use the SM70 push mailbox."""

from types import SimpleNamespace

import pytest
import torch

from vllm.distributed.device_communicators import custom_all_reduce as car
from vllm.distributed.device_communicators.base_device_communicator import (
    DeviceCommunicatorBase,
)
from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator


def _ca(push_ready: bool = True):
    ca = car.CustomAllreduce.__new__(car.CustomAllreduce)
    ca.disabled, ca._ptr = True, 0
    ca._can_sm70_tp4_push_allgather = lambda inp: push_ready
    return ca


@pytest.mark.parametrize(
    ("shape", "dtype", "admitted"),
    [
        ((1, 4, 512), torch.float16, True),  # Qwen4 MTP fc shard, 1 row
        ((4, 4, 512), torch.float16, True),  # first draft step, 4 rows
        ((32, 4, 512), torch.float16, True),
        ((1, 2), torch.float32, True),  # top-1 pair
        ((4, 2), torch.float32, True),
        ((64, 2), torch.float32, True),
        ((33, 4, 512), torch.float16, True),
        ((48, 4, 512), torch.float16, True),
        ((64, 4, 512), torch.float16, True),
        ((65, 4, 512), torch.float16, False),
        ((1, 4, 640), torch.float16, True),  # Flash-Next fc shard
        ((16, 4, 640), torch.float16, True),
        ((17, 4, 640), torch.float16, True),
        ((24, 4, 640), torch.float16, True),
        ((28, 4, 640), torch.float16, True),
        ((32, 4, 640), torch.float16, True),
        ((40, 4, 640), torch.float16, True),
        ((41, 4, 640), torch.float16, True),
        ((48, 4, 640), torch.float16, True),
        ((64, 4, 640), torch.float16, True),  # fills the 320 KiB mailbox
        ((65, 4, 640), torch.float16, False),
        ((65, 2), torch.float32, False),
        ((1, 2), torch.int64, False),
    ],
)
def test_small_push_allgather_sizes(shape, dtype, admitted):
    inp = torch.zeros(shape, dtype=dtype)
    assert _ca().can_sm70_tp4_small_push_allgather(inp) is admitted
    assert not _ca(push_ready=False).can_sm70_tp4_small_push_allgather(inp)


def _comm(ca):
    comm = CudaCommunicator.__new__(CudaCommunicator)
    comm.ca_comm = ca
    comm.world_size = 4
    return comm


@pytest.mark.parametrize(
    ("shape", "dim"),
    [
        ((4, 4, 512), -1),
        ((48, 4, 512), -1),
        ((64, 4, 512), -1),
        ((17, 4, 640), -1),
        ((64, 4, 640), -1),
        ((3, 2), -1),
    ],
)
def test_push_allgather_matches_concat_layout(shape, dim):
    dtype = torch.float16 if len(shape) == 3 else torch.float32
    base = torch.arange(torch.Size(shape).numel()).reshape(shape)
    shards = [(base + 7 * r).to(dtype) for r in range(4)]
    ca = _ca()
    ca.try_sm70_tp4_push_allgather = lambda inp: torch.stack(shards)
    out = _comm(ca).all_gather(shards[0], dim)
    assert torch.equal(out, torch.cat(shards, dim=dim))


def test_uncaptured_gather_keeps_the_base_path(monkeypatch):
    called: list[int] = []

    def base_all_gather(self, inp, dim=-1):
        called.append(dim)
        return inp

    monkeypatch.setattr(DeviceCommunicatorBase, "all_gather", base_all_gather)
    inp = torch.zeros((1, 2), dtype=torch.float32)
    assert _comm(_ca(push_ready=False)).all_gather(inp, -1) is inp
    assert _comm(None).all_gather(inp, -1) is inp
    assert called == [-1, -1]


def test_pick_kernel_matches_torch_argmax():
    import os

    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("CPU requires TRITON_INTERPRET=1")
    from vllm.model_executor.layers.logits_processor import _tp_top1_pick_kernel

    values = torch.tensor(
        [[1.0, 3.0, 2.0, 3.0], [-5.0, -4.0, -6.0, -7.0], [0.5, 0.1, 0.2, 0.3]]
    )
    ids = torch.tensor(
        [
            [10.0, 70000.0, 130000.0, 200000.0],
            [1.0, 62081.0, 124161.0, 186241.0],
            [7.0, 62090.0, 124170.0, 186250.0],
        ]
    )
    gathered = torch.stack([values, ids], dim=-1).reshape(3, 8).contiguous()
    out = torch.empty(3, dtype=torch.int64)
    _tp_top1_pick_kernel[(3,)](gathered, out, TP=4, TP_PAD=4)
    ref = ids.gather(1, values.argmax(dim=1, keepdim=True)).squeeze(1).long()
    assert torch.equal(out, ref)
    assert out.tolist() == [70000, 62081, 7]  # tie keeps the lower rank


def test_local_top1_pair_admission_is_sm70_fp16(monkeypatch):
    from vllm.model_executor.layers import logits_processor as lp

    proc = lp.LogitsProcessor(8)
    head = SimpleNamespace(
        weight=torch.zeros(8, 4, dtype=torch.float16),
        maybe_get_sm70_lm_head_top1=lambda x, b: None,
    )
    seen: list[int] = []

    def get_local_top1(h, x, b):
        seen.append(x.shape[0])
        return torch.zeros(x.shape[0]), torch.zeros(x.shape[0], dtype=torch.long)

    monkeypatch.setattr(proc, "get_local_top1", get_local_top1)
    # CPU tensors never take the segmented SM70 top-1 route.
    pair = proc._get_local_top1_pair(head, torch.zeros(4, 4, dtype=torch.float16), None)
    assert pair.shape == (4, 2) and seen == [4]


def test_local_top1_pair_keeps_fp32_logits_off_the_fp16_kernel(monkeypatch):
    from vllm.model_executor.layers import logits_processor as lp

    def native(*_):
        raise AssertionError("the segmented kernel reads FP16 logits only")

    monkeypatch.setattr(
        torch.ops,
        "_C",
        SimpleNamespace(qwen38_mtp_local_top1_sm70_out=native),
        raising=False,
    )
    monkeypatch.setattr(lp.current_platform, "is_device_capability", lambda _: True)
    # DFlash2 fp32_logits: FP16 hidden states and weights, FP32 projection.
    logits = torch.tensor([[0.0, 3.0, 1.0, 9.0], [2.0, -1.0, 0.5, 9.0]])
    head = SimpleNamespace(
        weight=torch.zeros(4, 4, dtype=torch.float16),
        maybe_get_sm70_lm_head_top1=lambda x, b: None,
        quant_method=SimpleNamespace(apply=lambda head, x, bias=None: logits.clone()),
        shard_indices=SimpleNamespace(
            num_org_vocab_padding=1, org_vocab_start_index=100, num_org_elements=3
        ),
    )
    hidden = SimpleNamespace(shape=(2, 4), dtype=torch.float16, is_cuda=True)
    pair = lp.LogitsProcessor(4)._get_local_top1_pair(head, hidden, None)
    assert pair.tolist() == [[3.0, 101.0], [2.0, 100.0]]
