# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The out variants of the group collectives (the prefill lane's graphs split
at them): same results as the functional ops, written into the caller's
buffer, and emitted only by groups that ask for them."""

import pytest
import torch

from vllm.distributed import parallel_state as ps

WORLD = 4


class _Comm:
    """Collectives of a fake 4-rank group whose peers hold the same tensor."""

    def all_reduce(self, x):
        return x * WORLD

    def reduce_scatter(self, x, dim):
        return x.chunk(WORLD, dim)[0] * WORLD

    def all_gather(self, x, dim):
        return torch.cat([x] * WORLD, dim)


class _DirectComm(_Comm):
    """A communicator that writes the out buffer itself."""

    def __init__(self):
        self.calls = []

    def all_reduce_out(self, x, out):
        self.calls.append("all_reduce_out")
        out.copy_(self.all_reduce(x))

    def reduce_scatter_out(self, x, out, dim):
        assert dim >= 0
        self.calls.append("reduce_scatter_out")
        out.copy_(self.reduce_scatter(x, dim))

    def all_gather_out(self, x, out, dim):
        assert dim >= 0
        self.calls.append("all_gather_out")
        out.copy_(self.all_gather(x, dim))


@pytest.fixture
def group(monkeypatch):
    g = object.__new__(ps.GroupCoordinator)
    g.unique_name = "test_out_ops:0"
    g.world_size = WORLD
    g.use_custom_op_call = True
    g.device_communicator = _Comm()
    monkeypatch.setitem(ps._groups, g.unique_name, lambda: g)
    return g


def _expected(x):
    return {
        "all_reduce": x * WORLD,
        "reduce_scatter": x.chunk(WORLD, 0)[0] * WORLD,
        "all_gather": torch.cat([x] * WORLD, 0),
    }


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("emit", [False, True])
def test_group_collectives_match_with_and_without_out_variants(
    group, monkeypatch, direct, emit
):
    if direct:
        group.device_communicator = _DirectComm()
    group.emit_out_ops = emit
    called: list[str] = []

    def recorded(name):
        op = getattr(torch.ops.vllm, name)

        def call(*args, **kwargs):
            called.append(name)
            return op(*args, **kwargs)

        return call

    for name in ("all_reduce", "reduce_scatter", "all_gather"):
        for op_name in (name, name + "_out"):
            monkeypatch.setattr(
                torch.ops.vllm, op_name, recorded(op_name), raising=False
            )
    x = torch.arange(8 * 3, dtype=torch.float32).reshape(8, 3)
    want = _expected(x)
    assert torch.equal(group.all_reduce(x), want["all_reduce"])
    # A negative dim reaches the communicator as its non-negative index.
    assert torch.equal(group.reduce_scatter(x, -2), want["reduce_scatter"])
    assert torch.equal(group.all_gather(x, -2), want["all_gather"])
    suffix = "_out" if emit else ""
    assert called == [
        n + suffix for n in ("all_reduce", "reduce_scatter", "all_gather")
    ]
    if direct and emit:
        assert group.device_communicator.calls == [
            "all_reduce_out",
            "reduce_scatter_out",
            "all_gather_out",
        ]


def test_out_variants_write_the_given_buffer(group):
    x = torch.ones(8, 3)
    out = torch.zeros(2, 3)
    address = out.data_ptr()
    torch.ops.vllm.reduce_scatter_out(x, out, 0, WORLD, group_name=group.unique_name)
    assert out.data_ptr() == address and torch.equal(out, torch.full((2, 3), 4.0))


def test_out_variants_are_splitting_points():
    for name in ("all_reduce_out", "reduce_scatter_out", "all_gather_out"):
        assert f"vllm::{name}" in ps.COLLECTIVE_OPS


def test_only_lane_groups_emit_out_variants():
    assert ps.GroupCoordinator.emit_out_ops is False


def test_all_reduce_out_buffer_is_contiguous_for_a_strided_input(group):
    # A transposed view keeps its strides under empty_like; the communicators
    # write the out buffer flat, so it must be contiguous.
    seen = []

    class _Flat(_Comm):
        def all_reduce_out(self, x, out):
            seen.append(out.is_contiguous())
            out.copy_(self.all_reduce(x))

    group.device_communicator = _Flat()
    group.emit_out_ops = True
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4).t()
    assert not x.is_contiguous()
    assert torch.equal(group.all_reduce(x), x * WORLD)
    assert seen == [True]
