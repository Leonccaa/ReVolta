# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RunnerScope: the single lane interface (CPU only)."""

import threading

import pytest
import torch

from vllm import forward_context as fc
from vllm.distributed import parallel_state as ps
from vllm.v1.lane import scope as ls
from vllm.v1.worker import workspace as ws


@pytest.fixture
def should_do_global_cleanup_after_test() -> bool:
    return False  # CPU-only tests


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


class Owner:
    flag: bool = False


def test_main_path_is_unchanged():
    owner, persistent = Owner(), torch.zeros(4, 3)
    assert not ls.in_lane() and ls.current_scope() is ls.MAIN_SCOPE
    assert ls.scoped_buffer(owner, "buf", persistent) is persistent
    ls.scoped_set(owner, "flag", True)
    assert owner.flag is True and ls.scoped_get(owner, "flag") is True
    assert ls.scoped_get(owner, "missing", 7) == 7
    assert ls.scope_key() == "main"


def test_lane_gets_its_own_buffer_and_state():
    owner, persistent = Owner(), torch.zeros(4, 3, dtype=torch.int32)
    owner.flag = True
    lane = ls.RunnerScope(name="prefill_lane")

    def body():
        with ls.lane_scope(lane, lane_collectives=False):
            a = ls.scoped_buffer(owner, "buf", persistent)
            b = ls.scoped_buffer(owner, "buf", persistent)
            ls.scoped_set(owner, "flag", False)
            return a, b, ls.scoped_get(owner, "flag"), ls.in_lane(), ls.scope_key()

    a, b, flag, inside, key = _in_thread(body)
    assert a is b and a is not persistent
    assert a.shape == persistent.shape and a.dtype == persistent.dtype
    assert flag is False and owner.flag is True  # main copy untouched
    assert inside and key == "prefill_lane"
    assert not ls.in_lane()


def test_lane_scope_switches_and_restores_thread_state():
    main_ctx, lane_ctx = object(), object()
    main_ws = ws.WorkspaceManager(torch.device("cpu"))
    lane_ws = ws.WorkspaceManager(torch.device("cpu"), release_on_grow=False)
    prev = ws._manager
    ws._manager = main_ws
    lane = ls.RunnerScope(name="prefill_lane")
    try:
        with fc.override_forward_context(main_ctx):

            def body():
                with ls.lane_scope(
                    lane, workspace_manager=lane_ws, lane_collectives=False
                ):
                    assert not fc.is_forward_context_available()
                    with fc.override_forward_context(lane_ctx):
                        seen = fc.get_forward_context()
                    seen_ws = ws.current_workspace_manager()
                # after the scope the thread shares the module context again
                return (
                    seen,
                    seen_ws,
                    fc.get_forward_context(),
                    ws.current_workspace_manager(),
                )

            seen, seen_ws, after_ctx, after_ws = _in_thread(body)
            assert seen is lane_ctx and seen_ws is lane_ws
            assert after_ctx is main_ctx and after_ws is main_ws
            assert fc.get_forward_context() is main_ctx
    finally:
        ws._manager = prev


def test_lane_scope_routes_collectives():
    class FakeGroup:
        unique_name = "tp:0"

    main_group, lane_group = FakeGroup(), FakeGroup()
    prev = ps._TP, ps._TP_LANE
    ps._TP, ps._TP_LANE = main_group, lane_group
    try:

        def body():
            with ls.lane_scope(ls.RunnerScope(name="prefill_lane")):
                return ps.get_tp_group()

        assert _in_thread(body) is lane_group
        assert ps.get_tp_group() is main_group
    finally:
        ps._TP, ps._TP_LANE = prev


def test_lane_scopes_do_not_nest_and_main_scope_is_rejected():
    lane = ls.RunnerScope(name="prefill_lane")
    with (
        pytest.raises(AssertionError),
        ls.lane_scope(ls.MAIN_SCOPE, lane_collectives=False),
    ):
        pass
    with (
        ls.lane_scope(lane, lane_collectives=False),
        pytest.raises(AssertionError),
        ls.lane_scope(lane, lane_collectives=False),
    ):
        pass
    assert not ls.in_lane()


def test_lane_support_registry():
    class Base:
        pass

    class Model(Base):
        pass

    ok, reason = ls.lane_support(Model())
    assert not ok and "has not declared" in reason
    ls.register_lane_support(Base, ["Base.buf"])
    try:
        ok, reason = ls.lane_support(Model())
        assert ok and "1 scoped" in reason
    finally:
        ls._LANE_SUPPORT.pop(Base)


def test_frozen_scope_never_allocates():
    owner, persistent = Owner(), torch.zeros(8, 2)
    lane = ls.RunnerScope(name="prefill_lane")

    def body():
        with ls.lane_scope(lane, lane_collectives=False):
            warm = ls.scoped_buffer(owner, "buf", persistent)  # warm-up allocates
            lane.freeze()
            again = ls.scoped_buffer(owner, "buf", persistent)
            with pytest.raises(ls.LaneBufferNotReserved):
                ls.scoped_buffer(owner, "other", persistent)
            return warm, again

    warm, again = _in_thread(body)
    assert warm is again
    assert lane.reserved_bytes() == persistent.numel() * persistent.element_size()
