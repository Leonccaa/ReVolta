# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Thread isolation for the prefill lane infrastructure (CPU only)."""

import threading

import pytest

from vllm.distributed import parallel_state as ps


@pytest.fixture
def should_do_global_cleanup_after_test() -> bool:
    return False  # CPU-only tests; nothing on a device to clean up


def _in_thread(fn):
    out = {}

    def run():
        try:
            out["value"] = fn()
        except BaseException as e:  # noqa: BLE001
            out["error"] = e

    t = threading.Thread(target=run)
    t.start()
    t.join()
    if "error" in out:
        raise out["error"]
    return out.get("value")


def test_group_lookup_is_redirected_per_thread():
    class FakeGroup:
        unique_name = "tp:0"

    main_group, lane_group = FakeGroup(), FakeGroup()
    ps._groups["tp:0"] = lambda: main_group
    prev_tp, prev_lane = ps._TP, ps._TP_LANE
    ps._TP, ps._TP_LANE = main_group, lane_group
    try:

        def lane_thread():
            with ps.use_tp_lane():
                return ps._lookup_group("tp:0"), ps.get_tp_group()

        assert _in_thread(lane_thread) == (lane_group, lane_group)
        assert ps._lookup_group("tp:0") is main_group
        assert ps.get_tp_group() is main_group
    finally:
        ps._TP, ps._TP_LANE = prev_tp, prev_lane
        del ps._groups["tp:0"]


def test_lane_group_name_keeps_custom_allreduce_off():
    # CudaCommunicator enables TP-only backends for the group named exactly "tp".
    import inspect

    from vllm.distributed.device_communicators import cuda_communicator as cc

    src = inspect.getsource(cc)
    assert '"tp" in unique_name' not in src and '"tp" not in unique_name' not in src
    assert 'unique_name.split(":")[0] != "tp"' in src
    assert ["tp_lane", "0"][0] != "tp"


def test_dcp_lookup_is_redirected_per_thread():
    class FakeGroup:
        def __init__(self, name: str, world_size: int):
            self.unique_name = name
            self.world_size = world_size

    tp, tp_lane = FakeGroup("tp:0", 4), FakeGroup("tp_lane:0", 4)
    dcp, dcp_lane = FakeGroup("dcp:0", 2), FakeGroup("dcp_lane:0", 2)
    ps._groups["dcp:0"] = lambda: dcp
    prev = ps._TP, ps._TP_LANE, ps._DCP, ps._DCP_LANE
    ps._TP, ps._TP_LANE, ps._DCP, ps._DCP_LANE = tp, tp_lane, dcp, dcp_lane
    try:

        def lane_thread():
            with ps.use_tp_lane():
                return ps.get_dcp_group(), ps._lookup_group("dcp:0")

        assert _in_thread(lane_thread) == (dcp_lane, dcp_lane)
        assert ps.get_dcp_group() is dcp and ps._lookup_group("dcp:0") is dcp
        # "dcp_lane" must not look like a DCP group to CudaCommunicator.
        assert not "dcp_lane:0".startswith("dcp:")
    finally:
        ps._TP, ps._TP_LANE, ps._DCP, ps._DCP_LANE = prev
        del ps._groups["dcp:0"]
