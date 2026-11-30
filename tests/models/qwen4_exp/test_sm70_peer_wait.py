# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Peer-wait bound of the SM70 NVLink HC LL and DCP2 transports (#398).

On a cold cache the first warmup forward JIT-compiles Triton kernels
rank-locally, so one rank can reach a peer op seconds after the others.
The ranks that arrived first spin in the peer kernel until the late rank
writes its tag; the kernel traps if that wait exceeds its cycle bound.
"""

from pathlib import Path

import pytest
import regex as re

_ROOT = Path(__file__).resolve().parents[3]
_SOURCES = (
    "csrc/sm70_turbomind/ops/hc_ll_shard_sm70.cu",
    "csrc/sm70_turbomind/ops/qsa_device_history_sm70.cu",
)
_OLD_BOUND = 4_000_000_000
_V100_MAX_SM_HZ = 1_530_000_000
# Seconds each rank spends compiling inside the forward before the first
# peer op: one warm rank, two single-kernel compiles, one autotuned kernel.
_COLD_JIT_SKEW = (0.0, 3.5, 8.0, 45.0)


def _source_bound(path: str) -> int:
    text = (_ROOT / path).read_text()
    # Every peer poll uses the named bound; no literal bound is left behind.
    polls = re.findall(r"clock64\(\) - t0 > (\w+)\) __trap\(\);", text)
    assert polls and set(polls) == {"kPeerWaitCycles"}, polls
    (value,) = re.findall(r"constexpr long long kPeerWaitCycles = (\d+)LL;", text)
    return int(value)


def _first_peer_op(jit_seconds, bound_cycles):
    """Run one peer op on a virtual SM clock.

    Returns the ranks that trap and the time every rank leaves the op.
    """
    arrive = [round(s * _V100_MAX_SM_HZ) for s in jit_seconds]
    trapped = []
    leave = []
    for rank, t0 in enumerate(arrive):
        # The op completes once every peer's tag is present.
        ready = max(t for peer, t in enumerate(arrive) if peer != rank)
        if ready - t0 > bound_cycles:
            trapped.append(rank)
            leave.append(t0 + bound_cycles)
        else:
            leave.append(max(t0, ready))
    return trapped, leave


def test_old_bound_traps_the_rank_that_arrives_first():
    trapped, _ = _first_peer_op(_COLD_JIT_SKEW, _OLD_BOUND)
    assert trapped == [0, 1, 2]


@pytest.mark.parametrize("path", _SOURCES)
def test_peer_waits_outlast_cold_jit_skew(path):
    bound = _source_bound(path)
    # At least the default 600 s process-group timeout at the max SM clock.
    assert bound >= 600 * _V100_MAX_SM_HZ
    trapped, leave = _first_peer_op(_COLD_JIT_SKEW, bound)
    assert trapped == []
    # All ranks leave the op together, after the slowest compile finished.
    assert set(leave) == {round(max(_COLD_JIT_SKEW) * _V100_MAX_SM_HZ)}
