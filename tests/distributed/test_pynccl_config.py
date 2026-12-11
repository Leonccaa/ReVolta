# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ncclConfig_t as PyNccl passes it to ncclCommInitRankConfig (CPU only)."""

import ctypes

from vllm.distributed.device_communicators.pynccl_wrapper import (
    NCCL_CONFIG_UNDEF_INT,
    ncclConfig_t,
)


def test_config_matches_the_nccl_2_17_layout():
    # nccl.h: size_t size; unsigned magic, version; int blocking,
    # cgaClusterSize, minCTAs, maxCTAs; const char *netName.
    offsets = {
        name: getattr(ncclConfig_t, name).offset for name, _ in ncclConfig_t._fields_
    }
    assert offsets == {
        "size": 0,
        "magic": 8,
        "version": 12,
        "blocking": 16,
        "cgaClusterSize": 20,
        "minCTAs": 24,
        "maxCTAs": 28,
        "netName": 32,
    }
    assert ctypes.sizeof(ncclConfig_t) == 40


def test_config_sets_only_max_ctas():
    config = ncclConfig_t.create(30)
    assert (config.size, config.magic, config.version) == (40, 0xCAFEBEEF, 21700)
    assert config.maxCTAs == 30
    undef = NCCL_CONFIG_UNDEF_INT
    assert (config.blocking, config.cgaClusterSize, config.minCTAs) == (undef,) * 3
    assert config.netName is None
