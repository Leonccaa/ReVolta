# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM70 TP2 push all-reduce: policy, admission, buffer layout, GPU replay."""

from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest
import regex as re
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm import envs
from vllm.distributed.device_communicators import custom_all_reduce as car
from vllm.platforms.interface import DeviceCapability
from vllm.platforms.sm70_interconnect import _select_interconnect

HEADER = Path(__file__).parents[2] / "csrc" / "custom_all_reduce.cuh"


def _custom(monkeypatch, *, capturing=True, buffers=True):
    comm = object.__new__(car.CustomAllreduce)
    comm.disabled = False
    comm._ptr = 0
    comm.world_size = 2
    comm.fully_connected = True
    comm.tp8_hierarchical = False
    comm._IS_CAPTURING = capturing
    comm._vmm_safe = False
    comm.sm70_pcie_switch = False
    comm.dispatch_max_size = 8 * 1024 * 1024
    comm.tp2_push_buffer_ptrs = [1, 2] if buffers else None
    comm.all_reduce = Mock(side_effect=lambda inp, registered=False: inp)
    comm.all_reduce_sum2 = Mock(side_effect=lambda a, b: a)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.delenv("VLLM_CUSTOM_ALLREDUCE_ALGO", raising=False)
    envs.disable_envs_cache()
    return comm


@pytest.mark.parametrize("rows", [1, 5, 8, 33, 64])
def test_tp2_push_admits_captured_fp16_up_to_64_rows(monkeypatch, rows):
    comm = _custom(monkeypatch)
    inp = torch.zeros(rows, 5120, dtype=torch.float16)
    assert comm._tp2_push_ar_active(inp)
    assert comm.custom_all_reduce(inp) is inp
    comm.all_reduce.assert_called_once_with(inp, registered=True)
    comm.all_reduce.reset_mock()
    assert comm.custom_all_reduce_sum2(inp, inp) is inp
    comm.all_reduce_sum2.assert_called_once_with(inp, inp)


@pytest.mark.parametrize(
    "shape,dtype",
    [
        ((65, 5120), torch.float16),  # above the push buffer
        ((8, 5120), torch.float32),
        ((8, 5120), torch.bfloat16),
    ],
)
def test_tp2_push_rejects_other_payloads(monkeypatch, shape, dtype):
    comm = _custom(monkeypatch)
    assert not comm._tp2_push_ar_active(torch.zeros(shape, dtype=dtype))


def test_tp2_push_requires_buffers_and_no_algo_override(monkeypatch):
    inp = torch.zeros(4, 2048, dtype=torch.float16)
    assert not _custom(monkeypatch, buffers=False)._tp2_push_ar_active(inp)
    comm = _custom(monkeypatch)
    monkeypatch.setenv("VLLM_CUSTOM_ALLREDUCE_ALGO", "1stage")
    envs.disable_envs_cache()
    assert not comm._tp2_push_ar_active(inp)


def test_tp2_push_is_not_used_outside_capture(monkeypatch):
    comm = _custom(monkeypatch, capturing=False)
    inp = torch.zeros(4, 2048, dtype=torch.float16)
    assert comm.custom_all_reduce(inp) is inp
    comm.all_reduce.assert_called_once_with(inp, registered=False)


def test_tp2_buffer_layout_matches_native_constants():
    text = HEADER.read_text()

    def const(name):
        match = re.search(rf"{name}\s*=\s*([^;]+);", text)
        assert match, name
        return match.group(1)

    assert const("kSm70Tp2PushAllreduceWorldSize") == "2"
    threads = int(const("kSm70Tp2PushAllreduceThreads"))
    blocks = int(const("kSm70Tp2PushAllreduceMaxBlocks"))
    epochs = int(const("kSm70Tp2PushAllreduceEpochs"))
    signal = int(const("kSm70Tp2PushAllreduceSignalBytes"))
    assert blocks * threads * 16 == car._SM70_TP2_PUSH_MAX_BYTES
    assert re.sub(r"\s+", " ", const("kSm70Tp2PushAllreduceMaxBytes")) == (
        "64 * kSm70GemmaRmsNormHiddenSize * sizeof(half)"
    )
    assert int(const("kSm70GemmaRmsNormHiddenSize")) == 5120
    assert blocks <= signal // 4  # one epoch word per block
    total = signal + epochs * car._SM70_TP2_PUSH_MAX_BYTES
    assert total == 4096 + 2 * 655360


@pytest.mark.parametrize("nvlink", [True, False])
@pytest.mark.parametrize("cap", [(7, 0), (8, 0)])
def test_two_gpu_policy(monkeypatch, nvlink, cap):
    monkeypatch.delenv("VLLM_SM70_INTERCONNECT", raising=False)
    monkeypatch.setattr(car.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(car.current_platform, "is_fully_connected", lambda _: nvlink)
    mode = _select_interconnect(2, DeviceCapability(*cap), [0, 1], False).mode
    if nvlink:
        assert mode == "nvlink"
    elif cap[0] == 7:
        assert mode == "no_p2p"
    else:
        assert mode == "upstream"


def _check_tp2_push(rank: int, rendezvous: str) -> None:
    torch.accelerator.set_device_index(rank)
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=rendezvous,
        timeout=timedelta(seconds=180),
    )
    communicator = car.CustomAllreduce(dist.group.WORLD, rank, max_size=8 * 1024 * 1024)
    try:
        assert not communicator.disabled and communicator.tp2_push_buffer_ptrs
        shapes = [(1, 2048), (8, 2048), (5, 5120), (64, 5120)]
        inputs = [torch.empty(s, dtype=torch.float16, device="cuda") for s in shapes]
        inputs_b = [torch.empty_like(x) for x in inputs]
        out = [torch.empty_like(x) for x in inputs]
        out2 = [torch.empty_like(x) for x in inputs]
        graph = torch.cuda.CUDAGraph()
        dist.barrier()
        with communicator.capture(), torch.cuda.graph(graph):
            for _ in range(4):
                for x, b, y, y2 in zip(inputs, inputs_b, out, out2):
                    assert communicator._tp2_push_ar_active(x)
                    y.copy_(communicator.custom_all_reduce(x))
                    y2.copy_(communicator.custom_all_reduce_sum2(x, b))
        for cycle in range(8):
            torch.manual_seed(91 + rank + 7 * cycle)
            for x, b, y, y2 in zip(inputs, inputs_b, out, out2):
                x.normal_().mul_(0.05 * (cycle + 1))
                b.normal_().mul_(0.05)
            exp = []
            for x, b in zip(inputs, inputs_b):
                peers = [torch.empty_like(x, device="cpu") for _ in range(2)]
                peers_b = [torch.empty_like(x, device="cpu") for _ in range(2)]
                dist.all_gather(peers, x.cpu())
                dist.all_gather(peers_b, b.cpu())
                exp.append(
                    (
                        (peers[0].float() + peers[1].float()).half(),
                        (
                            (peers[0] + peers_b[0]).float()
                            + (peers[1] + peers_b[1]).float()
                        ).half(),
                    )
                )
            dist.barrier()
            graph.replay()
            torch.accelerator.synchronize()
            for y, y2, (e1, e2) in zip(out, out2, exp):
                assert torch.equal(y.cpu().view(torch.int16), e1.view(torch.int16))
                assert torch.equal(y2.cpu().view(torch.int16), e2.view(torch.int16))
    finally:
        communicator.close()
        dist.destroy_process_group()


def test_tp2_push_graph_replay_matches_reference(tmp_path):
    if (
        not torch.cuda.is_available()
        or torch.accelerator.device_count() < 2
        or torch.cuda.get_device_capability() != (7, 0)
    ):
        pytest.skip("requires two NVLink-connected V100 GPUs")
    if not torch.cuda.can_device_access_peer(0, 1):
        pytest.skip("requires peer access between the two GPUs")
    rendezvous = (tmp_path / "tp2-push-rendezvous").as_uri()
    mp.spawn(_check_tp2_push, args=(rendezvous,), nprocs=2, join=True)
