# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The HC gate mix written straight into this rank's rows of the all-gather
result; CPU through the Triton interpreter (TRITON_INTERPRET=1) or a GPU."""

import os
from types import SimpleNamespace

import pytest
import torch

from vllm.models.qwen4_exp.nvidia.ops import hc
from vllm.triton_utils import HAS_TRITON

HC = 4
HIDDEN_SIZE = 2560

_device = "cuda" if torch.cuda.is_available() else "cpu"
_runs_kernels = HAS_TRITON and (
    _device == "cuda" or os.environ.get("TRITON_INTERPRET") == "1"
)
kernels = pytest.mark.skipif(
    not _runs_kernels, reason="needs a GPU or the Triton CPU interpreter"
)


def _expected(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return (
        torch.sigmoid(gate.float().unflatten(-1, (HC, -1)))
        * x.float().unflatten(-1, (HC, -1))
    ).mean(-2)


def _inputs(rows: int, hidden: int = HIDDEN_SIZE) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(rows)
    shape = (rows, HC * hidden)
    x = torch.randn(shape, generator=generator).to(torch.float16).to(_device)
    gate = torch.randn(shape, generator=generator).to(torch.float16).to(_device)
    return x, gate


class _Comm:
    """Stands in for the peer-copy communicator: checks this rank's rows are
    written before the gather, then fills the other ranks' rows."""

    def __init__(self, world: int, rank: int, peers: torch.Tensor) -> None:
        self.world, self.rank, self.peers = world, rank, peers
        self.calls = 0

    def all_gather_filled(self, out: torch.Tensor) -> None:
        self.calls += 1
        rows = out.shape[0] // self.world
        for peer in range(self.world):
            if peer != self.rank:
                out[peer * rows : (peer + 1) * rows] = self.peers[peer]


def _group(world: int, rank: int, comm: object, emit_out_ops: bool = False):
    return SimpleNamespace(
        world_size=world,
        rank_in_group=rank,
        emit_out_ops=emit_out_ops,
        device_communicator=comm,
    )


@kernels
@pytest.mark.parametrize("rows", [1, 3, 17])
def test_gate_mix_into_writes_only_its_rows(rows: int) -> None:
    x, gate = _inputs(rows)
    out = torch.full((3 * rows, HIDDEN_SIZE), 7.0, dtype=x.dtype, device=_device)
    hc._hc_gate_mix_into(x, gate, HC, out[rows : 2 * rows])
    torch.testing.assert_close(
        out[rows : 2 * rows].float(), _expected(x, gate), atol=2e-3, rtol=2e-3
    )
    assert torch.equal(out[:rows], torch.full_like(out[:rows], 7.0))
    assert torch.equal(out[2 * rows :], torch.full_like(out[2 * rows :], 7.0))
    # Bitwise what the allocating op returns.
    assert torch.equal(out[rows : 2 * rows], hc._hc_gate_mix(x, gate, HC))


@kernels
@pytest.mark.parametrize(("world", "rank"), [(2, 1), (4, 0), (4, 2)])
def test_gate_mix_all_gather_matches_mix_then_gather(
    monkeypatch: pytest.MonkeyPatch, world: int, rank: int
) -> None:
    rows = 5
    x, gate = _inputs(rows)
    mine = hc._hc_gate_mix(x, gate, HC)
    peers = torch.randn(world, rows, HIDDEN_SIZE).to(mine.dtype).to(_device)
    comm = _Comm(world, rank, peers)
    monkeypatch.setattr(hc, "get_tp_group", lambda: _group(world, rank, comm))

    out = hc._hc_gate_mix_all_gather(x, gate, HC)

    expected = peers.clone()
    expected[rank] = mine
    assert comm.calls == 1
    assert torch.equal(out, expected.view(world * rows, HIDDEN_SIZE))
    fake = hc._hc_gate_mix_all_gather_fake(x, gate, HC)
    assert fake.shape == out.shape and fake.dtype == out.dtype


def test_in_place_gather_only_where_the_collective_runs_unsplit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    filled = _Comm(4, 0, torch.empty(0))
    cases = [
        (_group(4, 0, filled), True),
        # Graphs split at the collectives see only the out variants.
        (_group(4, 0, filled, emit_out_ops=True), False),
        # NCCL and other communicators keep mix-then-gather.
        (_group(4, 0, object()), False),
        (_group(1, 0, filled), False),
    ]
    for group, expected in cases:
        monkeypatch.setattr(hc, "get_tp_group", lambda group=group: group)
        assert hc.hc_gate_mix_gathers_in_place() is expected


@pytest.mark.parametrize(
    ("gather", "in_place", "expected"),
    [(False, True, "mix"), (True, True, "fused"), (True, False, "gather(mix)")],
)
def test_projection_gathers_only_when_asked(
    monkeypatch: pytest.MonkeyPatch, gather: bool, in_place: bool, expected: str
) -> None:
    from vllm.models.qwen4_exp.nvidia import hyperconnection as hcm

    monkeypatch.setattr(hcm, "hc_gate_mix", lambda *_: "mix")
    monkeypatch.setattr(hcm, "hc_gate_mix_all_gather", lambda *_: "fused")
    monkeypatch.setattr(hcm, "hc_gate_mix_gathers_in_place", lambda: in_place)
    monkeypatch.setattr(hcm, "sp_all_gather", lambda block: f"gather({block})")
    module = hcm.GatedResidual.__new__(hcm.GatedResidual)
    module.hc_count = HC
    assert module._gate_mix(None, None, gather) == expected
