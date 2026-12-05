# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Thread isolation for the prefill lane infrastructure (CPU only)."""

import threading

import pytest
import torch

from vllm import forward_context as fc
from vllm.distributed import parallel_state as ps
from vllm.v1.worker import workspace as ws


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


def test_thread_local_forward_context_is_isolated():
    main_ctx, lane_ctx = object(), object()
    with fc.override_forward_context(main_ctx):

        def lane():
            fc.use_thread_local_forward_context()
            assert not fc.is_forward_context_available()
            with fc.override_forward_context(lane_ctx):
                seen = fc.get_forward_context()
            assert not fc.is_forward_context_available()
            return seen

        assert _in_thread(lane) is lane_ctx
        assert fc.get_forward_context() is main_ctx
    assert not fc.is_forward_context_available()


def test_threads_without_opt_in_share_the_module_context():
    main_ctx = object()
    with fc.override_forward_context(main_ctx):
        assert _in_thread(fc.get_forward_context) is main_ctx


def test_thread_workspace_manager_routes_only_its_thread():
    main = ws.WorkspaceManager(torch.device("cpu"))
    lane = ws.WorkspaceManager(torch.device("cpu"), release_on_grow=False)
    prev = ws._manager
    ws._manager = main
    try:

        def lane_thread():
            with ws.use_thread_workspace_manager(lane):
                inside = ws.current_workspace_manager()
            return inside, ws.current_workspace_manager()

        inside, after = _in_thread(lane_thread)
        assert inside is lane and after is main
        assert ws.current_workspace_manager() is main
    finally:
        ws._manager = prev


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
