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
# Source file and its number of peer polls: HC LL poll1, poll4 and the
# all-reduce combine; DCP2 poll2_tag.
_SOURCES = (
    ("csrc/sm70_turbomind/ops/hc_ll_shard_sm70.cu", 3),
    ("csrc/sm70_turbomind/ops/qsa_device_history_sm70.cu", 1),
)
_V100_MAX_SM_HZ = 1_530_000_000
_POLL = "if (clock64() - t0 > kPeerWaitCycles) __trap();"


@pytest.mark.parametrize(("path", "polls"), _SOURCES)
def test_peer_waits_outlast_cold_start_skew(path, polls):
    text = (_ROOT / path).read_text()
    # Every trap in the file is a peer poll on the named bound.
    traps = [line.strip() for line in text.splitlines() if "__trap()" in line]
    assert traps == [_POLL] * polls, traps
    (value,) = re.findall(r"constexpr long long kPeerWaitCycles = (\d+)LL;", text)
    # At least the default 600 s process-group timeout at the max SM clock.
    assert int(value) >= 600 * _V100_MAX_SM_HZ
