# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM70 TP2 push all-reduce: policy, admission, GPU replay and release."""

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm import envs
from vllm.distributed.device_communicators import custom_all_reduce as car
from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
from vllm.platforms.interface import DeviceCapability
from vllm.platforms.sm70_interconnect import _select_interconnect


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


@pytest.fixture
def tp2_topology(monkeypatch):
    monkeypatch.setenv("VLLM_SM70_INTERCONNECT", "auto")
    monkeypatch.setenv("VLLM_SM70_PCIE_SWITCH_CUSTOM_AR", "auto")
    monkeypatch.setenv("VLLM_SM70_TP4_PUSH_ALLREDUCE", "1")
    envs.disable_envs_cache()
    monkeypatch.setattr(car.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(car.current_platform, "is_fully_connected", lambda _: False)
    switch = Mock(return_value=True)
    monkeypatch.setattr(car.current_platform, "is_pcie_switch_connected", switch)
    return switch


@pytest.mark.parametrize(
    "nvlink,switch,cap,expected",
    [
        (False, True, (7, 0), "tp2_pex_p2p"),
        (False, False, (7, 0), "no_p2p"),
        (True, True, (7, 0), "nvlink"),
        (True, False, (8, 0), "nvlink"),
        # Other architectures keep the upstream two-GPU rule.
        (False, True, (8, 0), "upstream"),
        (False, False, (8, 0), "upstream"),
    ],
)
def test_two_gpu_policy(monkeypatch, tp2_topology, nvlink, switch, cap, expected):
    monkeypatch.setattr(car.current_platform, "is_fully_connected", lambda _: nvlink)
    tp2_topology.return_value = switch
    decision = _select_interconnect(2, DeviceCapability(*cap), [0, 1], False)
    assert decision.mode == expected
    if expected == "tp2_pex_p2p":
        assert decision.fully_connected and decision.graph_only
        assert decision.max_bytes == envs.VLLM_SM70_PCIE_SWITCH_CAR_MAX_BYTES


@pytest.mark.parametrize(
    "requested,legacy,switch",
    [
        ("nccl", "auto", True),
        ("auto", "0", True),
        ("auto", "1", False),
        ("pex", "auto", False),
    ],
)
def test_tp2_pex_policy_switches(monkeypatch, tp2_topology, requested, legacy, switch):
    monkeypatch.setenv("VLLM_SM70_INTERCONNECT", requested)
    monkeypatch.setenv("VLLM_SM70_PCIE_SWITCH_CUSTOM_AR", legacy)
    tp2_topology.return_value = switch
    decision = _select_interconnect(2, DeviceCapability(7, 0), [0, 1], False)
    assert decision.mode == "no_p2p"


@pytest.mark.parametrize(
    "driver_ok,ipc_ok", [(True, True), (False, True), (True, False)]
)
def test_tp2_pex_requires_driver_and_fresh_ipc(
    monkeypatch, tp2_topology, driver_ok, ipc_ok
):
    driver = Mock(return_value=driver_ok)
    fresh = Mock(return_value=ipc_ok)
    monkeypatch.setattr(torch.cuda, "can_device_access_peer", driver)
    monkeypatch.setattr(car, "gpu_p2p_access_check_fresh", fresh)

    def gather(out, value, group):
        out[:] = [value, value]

    monkeypatch.setattr(car.dist, "all_gather_object", gather)
    decision = car._resolve_interconnect(
        "cpu", 0, 2, DeviceCapability(7, 0), [0, 1], [0, 1]
    )
    assert decision.mode == ("tp2_pex_p2p" if driver_ok and ipc_ok else "no_p2p")
    driver.assert_called_once_with(0, 1)
    if driver_ok:
        fresh.assert_called_once_with([0, 1])
    else:
        fresh.assert_not_called()


@pytest.mark.parametrize(
    "shape,dtype,capturing_stream,custom",
    [
        ((64, 5120), torch.float16, True, True),
        ((65, 5120), torch.float16, True, False),
        ((8, 2048), torch.float32, True, False),
        ((4, 2048), torch.float16, False, False),
        ((2049,), torch.float16, True, False),
    ],
)
def test_tp2_pex_dispatch(monkeypatch, shape, dtype, capturing_stream, custom):
    comm = _custom(monkeypatch, capturing=False)
    comm.interconnect_mode = "tp2_pex_p2p"
    comm.sm70_pcie_switch_max_bytes = 640 * 1024
    comm._vmm_safe = True
    comm._vmm_safe_graph_input = Mock(side_effect=AssertionError("unexpected staging"))
    comm.register_graph_buffers = Mock()
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: capturing_stream
    )
    pynccl = SimpleNamespace(
        world_size=2, disabled=False, all_reduce=Mock(side_effect=lambda inp: inp)
    )
    cuda_comm = object.__new__(CudaCommunicator)
    cuda_comm.ca_comm = comm
    cuda_comm.pynccl_comm = pynccl
    cuda_comm.use_custom_allreduce = True
    cuda_comm.qr_comm = cuda_comm.fi_ar_comm = cuda_comm.symm_mem_comm = None
    inp = torch.zeros(shape, dtype=dtype)
    with comm.capture():
        assert cuda_comm.all_reduce(inp) is inp
        if custom:
            comm.all_reduce.assert_called_once_with(inp, registered=True)
            assert cuda_comm.all_reduce_sum2(inp, inp) is inp
            comm.all_reduce_sum2.assert_called_once_with(inp, inp)
            pynccl.all_reduce.assert_not_called()
        else:
            assert torch.equal(cuda_comm.all_reduce_sum2(inp, inp), inp + inp)
            assert pynccl.all_reduce.call_count == 2
            comm.all_reduce.assert_not_called()
            comm.all_reduce_sum2.assert_not_called()
    comm.register_graph_buffers.assert_not_called()


def test_tp2_pex_obeys_payload_cap(monkeypatch):
    comm = _custom(monkeypatch)
    comm.interconnect_mode = "tp2_pex_p2p"
    comm.sm70_pcie_switch_max_bytes = 320 * 1024
    assert comm.should_custom_ar(torch.empty(32, 5120, dtype=torch.float16))
    assert not comm.should_custom_ar(torch.empty(33, 5120, dtype=torch.float16))
    comm._IS_CAPTURING = False
    assert not comm.should_custom_ar(torch.empty(32, 5120, dtype=torch.float16))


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
        # The communicator's release order: unmap the peer bank on every rank,
        # meet, then free the local bank.
        bank = car.Sm70Tp2PushBank(
            communicator.tp2_push_buffer_ptrs, rank, torch.device("cuda", rank)
        )
        bank.unmap_peers()
        dist.barrier()
        bank.free_own()
    finally:
        communicator.close()
        dist.destroy_process_group()


def test_tp2_push_graph_replay_matches_reference(tmp_path, monkeypatch):
    if (
        not torch.cuda.is_available()
        or torch.accelerator.device_count() < 2
        or any(torch.cuda.get_device_capability(i) != (7, 0) for i in (0, 1))
    ):
        pytest.skip("requires two V100 GPUs")
    physical = [car.current_platform.device_id_to_physical_device_id(i) for i in (0, 1)]
    if not car.current_platform.is_fully_connected(physical):
        if not car.current_platform.is_pcie_switch_connected(physical):
            pytest.skip("requires an NVLink or PIX/PXB V100 pair")
        # Exercise the full TP2 kernel capacity on PCIe as well as on NVLink.
        monkeypatch.setenv("VLLM_SM70_PCIE_SWITCH_CAR_MAX_BYTES", str(640 * 1024))
    rendezvous = (tmp_path / "tp2-push-rendezvous").as_uri()
    mp.spawn(_check_tp2_push, args=(rendezvous,), nprocs=2, join=True)
