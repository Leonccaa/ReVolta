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


class FakeGroup:
    unique_name = "tp:0"


@pytest.fixture
def tp_groups():
    """Fake main and lane TP groups, as lane_scope always switches them."""
    main_group, lane_group = FakeGroup(), FakeGroup()
    prev = ps._TP, ps._TP_LANE
    ps._TP, ps._TP_LANE = main_group, lane_group
    yield main_group, lane_group
    ps._TP, ps._TP_LANE = prev


def _lane_ws() -> ws.WorkspaceManager:
    return ws.WorkspaceManager(torch.device("cpu"), release_on_grow=False)


def test_main_path_is_unchanged():
    owner, persistent = Owner(), torch.zeros(4, 3)
    assert not ls.in_lane() and ls.current_scope() is ls.MAIN_SCOPE
    assert ls.scoped_buffer(owner, "buf", persistent) is persistent
    ls.scoped_set(owner, "flag", True)
    assert owner.flag is True and ls.scoped_get(owner, "flag") is True
    assert ls.scoped_get(owner, "missing", 7) == 7
    assert ls.scope_key() == "main"


def test_lane_gets_its_own_buffer_and_state(tp_groups):
    owner, persistent = Owner(), torch.zeros(4, 3, dtype=torch.int32)
    owner.flag = True
    lane = ls.RunnerScope(name="prefill_lane")

    def body():
        with ls.lane_scope(lane, workspace_manager=_lane_ws()):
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


def test_lane_scope_switches_and_restores_thread_state(tp_groups):
    main_ctx, lane_ctx = object(), object()
    main_ws = ws.WorkspaceManager(torch.device("cpu"))
    lane_ws = ws.WorkspaceManager(torch.device("cpu"), release_on_grow=False)
    prev = ws._manager
    ws._manager = main_ws
    lane = ls.RunnerScope(name="prefill_lane")
    try:
        with fc.override_forward_context(main_ctx):

            def body():
                with ls.lane_scope(lane, workspace_manager=lane_ws):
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


def test_lane_scope_routes_collectives(tp_groups):
    main_group, lane_group = tp_groups

    def body():
        with ls.lane_scope(
            ls.RunnerScope(name="prefill_lane"), workspace_manager=_lane_ws()
        ):
            return ps.get_tp_group()

    assert _in_thread(body) is lane_group
    assert ps.get_tp_group() is main_group


def test_lane_support_registry():
    class Base:
        pass

    class Model(Base):
        pass

    reserved = []

    def reserve(model, max_tokens):
        reserved.append(max_tokens)

    ok, reason = ls.lane_support(Model())
    assert not ok and "has not declared" in reason
    assert ls.lane_reserve(Model()) is None
    ls.register_lane_support(Base, ["Base.buf"], reserve=reserve)
    try:
        ok, reason = ls.lane_support(Model())
        assert ok and "1 scoped" in reason
        assert ls.lane_reserve(Model()) is reserve
        ls.lane_reserve(Model())(Model(), 4096)
        assert reserved == [4096]
    finally:
        ls._LANE_SUPPORT.pop(Base)


def test_twin_scope_borrows_the_lenders_buffers_not_its_state(tp_groups):
    # prefill_lane_config.twin_pipeline: the twin runner uses the lane
    # runner's scratch (never live in both at once) but keeps its own state
    # and the buffers a forward keeps across a collective.
    owner = Owner()
    persistent = torch.zeros(8, 3)
    lane = ls.RunnerScope(name="prefill_lane", max_tokens=4)
    twin = ls.RunnerScope(name="prefill_lane_twin", max_tokens=4, lender=lane)

    def run(scope, fn):
        def body():
            with ls.lane_scope(scope, workspace_manager=_lane_ws()):
                return fn()

        return _in_thread(body)

    a = run(lane, lambda: ls.scoped_buffer(owner, "buf", persistent, per_token=True))
    b = run(twin, lambda: ls.scoped_buffer(owner, "buf", persistent, per_token=True))
    # Made for the lender when the twin asks first.
    c = run(twin, lambda: ls.scoped_buffer(owner, "other", persistent))
    assert a is b and a.shape == (4, 3)
    assert c is lane.buffers[(id(owner), "other")]
    assert twin.buffers == {} and twin.reserved_bytes() == 0
    assert lane.reserved_bytes() == 96 + 48
    kept = lambda: ls.scoped_buffer(  # noqa: E731
        owner, "kept", persistent, per_token=True, across_collectives=True
    )
    d, e = run(lane, kept), run(twin, kept)
    assert d is not e and twin.reserved_bytes() == 48
    run(twin, lambda: ls.scoped_set(owner, "flag", True))
    assert run(lane, lambda: ls.scoped_get(owner, "flag")) is None
    lane.freeze()
    with pytest.raises(RuntimeError, match="no reserved buffer 'new'"):
        run(twin, lambda: ls.scoped_buffer(owner, "new", persistent))
