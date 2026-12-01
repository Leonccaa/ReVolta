# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Peer-wait bound of the SM70 NVLink peer kernels (#398).

On a cold cache the first warmup forward JIT-compiles Triton kernels
rank-locally, so one rank can reach a peer op seconds after the others.
The ranks that arrived first spin in the peer kernel until the late rank
writes its tag; the kernel traps if that wait exceeds its cycle bound.
"""

from pathlib import Path

import pytest
import regex as re

_ROOT = Path(__file__).resolve().parents[3]
# Source file, its number of peer polls, and the file defining the bound.
# HC LL: poll1, poll4, all-reduce combine. DCP2: poll2_tag. HCX: poll2,
# poll4, the two grid barriers (CTAs reach them after peer waits) and the
# local-schedule all-reduce poll; HCX batch reuses that poll and the HCX
# bound. Top-1 exchange: one poll. PLE: ple_poll4.
_OPS = "csrc/sm70_turbomind/ops/"
_SOURCES = (
    ("hc_ll_shard_sm70.cu", 3, "hc_ll_shard_sm70.cu"),
    ("qsa_device_history_sm70.cu", 1, "qsa_device_history_sm70.cu"),
    ("hcx_sm70.cu", 5, "hcx_sm70.cu"),
    ("hcx_batch_sm70.cuh", 1, "hcx_sm70.cu"),
    ("top1x_sm70.cu", 1, "top1x_sm70.cu"),
    ("qwen38_ple_spec_sm70_v154.cu", 1, "qwen38_ple_spec_sm70_v154.cu"),
)
_V100_MAX_SM_HZ = 1_530_000_000
_POLL = re.compile(r"if \(clock64\(\) - (t0|start) > kPeerWaitCycles\) __trap\(\);")


@pytest.mark.parametrize(("path", "polls", "bound_file"), _SOURCES)
def test_peer_waits_outlast_cold_start_skew(path, polls, bound_file):
    text = (_ROOT / _OPS / path).read_text()
    # Every trap in the file is a peer poll on the named bound.
    traps = [line.strip() for line in text.splitlines() if "__trap()" in line]
    assert len(traps) == polls, traps
    assert all(_POLL.fullmatch(t) for t in traps), traps
    bound = (_ROOT / _OPS / bound_file).read_text()
    (value,) = re.findall(r"constexpr long long kPeerWaitCycles = (\d+)LL;", bound)
    # At least the default 600 s process-group timeout at the max SM clock.
    assert int(value) >= 600 * _V100_MAX_SM_HZ
