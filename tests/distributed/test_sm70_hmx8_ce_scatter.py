# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sequence-parallel reduce-scatter and all-gather take SM70 H-MX8-CE."""

from types import SimpleNamespace

import pytest
import torch

from vllm.distributed.device_communicators import sm70_hmx8_ce
from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
from vllm.distributed.device_communicators.sm70_hmx8_ce import Sm70Hmx8CeCommunicator

MIN_BYTES = 512 * 1024


def _hmx8(world_size: int = 4, scatter: bool = True) -> Sm70Hmx8CeCommunicator:
    comm = Sm70Hmx8CeCommunicator.__new__(Sm70Hmx8CeCommunicator)
    comm.disabled, comm._handle = False, 1
    comm.world_size = world_size
    comm.min_bytes = MIN_BYTES
    comm.scatter_enabled = scatter
    return comm


def _tensor(shape, dtype=torch.float16, cuda=True):
    """The fields the gate reads; the suite has no GPU."""
    numel = 1
    for size in shape:
        numel *= size
    return SimpleNamespace(
        shape=tuple(shape),
        dtype=dtype,
        is_cuda=cuda,
        dim=lambda: len(shape),
        numel=lambda: numel,
        element_size=lambda: torch.empty((), dtype=dtype).element_size(),
    )


@pytest.fixture(autouse=True)
def _eager(monkeypatch):
    monkeypatch.setattr(
        sm70_hmx8_ce.torch.cuda, "is_current_stream_capturing", lambda: False
    )


@pytest.mark.parametrize(
    ("shape", "dim", "kwargs", "admitted"),
    [
        ((8192, 2560), 0, {}, True),  # Flash-Next full chunk
        ((8192, 2048), 0, {}, True),  # Qwen4-35B
        ((8192, 2560), -2, {}, True),
        ((104, 2560), 0, {}, True),  # just over 512 KiB
        ((100, 2560), 0, {}, False),  # under the threshold
        ((8192, 2560), 1, {}, False),  # not along the rows
        ((8192, 2560), -1, {}, False),
        ((8190, 2560), 0, {}, False),  # rows not divisible by the ranks
        ((132, 2570), 0, {}, False),  # a rank's part is not 64-aligned
        ((8192, 4, 640), 0, {}, False),  # hidden states are 2-D
        ((8192, 2560), 0, {"dtype": torch.float32}, False),
        ((8192, 2560), 0, {"dtype": torch.int16}, False),
        ((8192, 2560), 0, {"cuda": False}, False),
    ],
)
def test_reduce_scatter_gate(shape, dim, kwargs, admitted):
    inp = _tensor(shape, **kwargs)
    assert _hmx8().should_use_reduce_scatter(inp, dim) is admitted
    assert not _hmx8(scatter=False).should_use_reduce_scatter(inp, dim)


@pytest.mark.parametrize(
    ("shape", "dim", "kwargs", "admitted"),
    [
        ((2048, 2560), 0, {}, True),  # a rank's rows of a full chunk
        ((26, 2560), 0, {}, True),  # 4 x 26 rows are just over 512 KiB
        ((25, 2560), 0, {}, False),
        ((2048, 2560), 1, {}, False),
        ((33, 2570), 0, {}, False),  # not 64-aligned
        ((2048, 4, 640), 0, {}, False),
        ((2048, 2560), 0, {"dtype": torch.uint8}, False),  # packed FP8 states
        ((2048, 2560), 0, {"dtype": torch.int32}, False),  # packed indices
    ],
)
def test_all_gather_gate(shape, dim, kwargs, admitted):
    inp = _tensor(shape, **kwargs)
    assert _hmx8().should_use_all_gather(inp, dim) is admitted
    assert not _hmx8(scatter=False).should_use_all_gather(inp, dim)


def test_gate_is_eager_only(monkeypatch):
    monkeypatch.setattr(
        sm70_hmx8_ce.torch.cuda, "is_current_stream_capturing", lambda: True
    )
    assert not _hmx8().should_use_reduce_scatter(_tensor((8192, 2560)), 0)
    assert not _hmx8().should_use_all_gather(_tensor((2048, 2560)), 0)


def test_tp2_threshold_counts_the_full_tensor():
    hmx8 = _hmx8(world_size=2)
    assert hmx8.should_use_reduce_scatter(_tensor((104, 2560)), 0)
    assert hmx8.should_use_all_gather(_tensor((52, 2560)), 0)
    assert not hmx8.should_use_all_gather(_tensor((50, 2560)), 0)


class _Recorder:
    def __init__(self, admit: bool) -> None:
        self.admit = admit
        self.calls: list[str] = []

    def should_use_reduce_scatter(self, inp, dim):
        return self.admit

    def should_use_all_gather(self, inp, dim):
        return self.admit

    def reduce_scatter(self, inp):
        self.calls.append("reduce_scatter")
        return inp[: inp.shape[0] // 4] * 4

    def all_gather(self, inp):
        self.calls.append("all_gather")
        return inp.repeat(4, 1)


def _comm(hmx8):
    comm = CudaCommunicator.__new__(CudaCommunicator)
    comm.world_size = 4
    comm.ca_comm = None
    comm.sm70_hmx8_ce = hmx8
    comm.unique_name = "tp:0"
    return comm


def test_communicator_routes_admitted_collectives():
    hmx8 = _Recorder(admit=True)
    comm = _comm(hmx8)
    x = torch.ones((8, 64), dtype=torch.float16)
    assert comm.reduce_scatter(x, 0).shape == (2, 64)
    assert comm.all_gather(x, 0).shape == (32, 64)
    assert hmx8.calls == ["reduce_scatter", "all_gather"]


def test_communicator_keeps_the_rest_on_nccl(monkeypatch):
    hmx8 = _Recorder(admit=False)
    comm = _comm(hmx8)
    seen: list[str] = []

    def nccl_reduce_scatter(output, input_tensor):
        seen.append("nccl_reduce_scatter")
        output.zero_()

    comm.pynccl_comm = SimpleNamespace(reduce_scatter=nccl_reduce_scatter)
    monkeypatch.setattr(
        "vllm.distributed.device_communicators.base_device_communicator."
        "DeviceCommunicatorBase.all_gather",
        lambda self, input_, dim=-1: seen.append("base_all_gather"),
    )
    x = torch.ones((8, 64), dtype=torch.float16)
    comm.reduce_scatter(x, 0)
    comm.all_gather(x, 0)
    assert seen == ["nccl_reduce_scatter", "base_all_gather"]
    assert hmx8.calls == []
