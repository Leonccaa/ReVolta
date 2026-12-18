# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare a single active lane map to independent dense views, CPU Triton."""

from functools import partial

import pytest
import torch

from vllm.models.qwen4_exp.nvidia.host_kv.history import HostHistoryRunnerView
from vllm.v1.lane.prefill import PrefillLaneRunner

from .test_host_kv_forward import _cpu_kernels as _forward_cpu_kernels  # noqa: F401
from .test_host_kv_history import _bits, _interpreter_boolean_comparison  # noqa: F401
from .test_host_kv_lane_twin import JOB_STATE, _chunk, _warm_view
from .test_host_kv_lane_view import (  # noqa: F401
    LaneEngine,
    _assert_unchanged,
    _snapshot,
    pytestmark,
)
from .test_host_kv_shared_region import K, _shared_shape
from .test_host_kv_union import _history


def _compare(view, ref, pages, loan, addresses):
    # Derive expected compact rows and the ENTIRE partition from the input.
    s = view.shape
    mask = torch.zeros(s.num_blocks, dtype=torch.int8)
    mask[loan] = 1
    assert torch.equal(view.active.mask, mask)
    assert view.available_slots == len(loan) * K
    loc = torch.zeros(s.num_blocks, dtype=torch.int32)
    loc[pages] = torch.arange(1, len(pages) + 1, dtype=torch.int32)
    assert torch.equal(view.active.loc, loc)
    expected = torch.full_like(view.group_to_slot, -1).view(
        s.num_layers, -1, s.groups_per_block
    )
    expected[:, 1 : len(pages) + 1] = ref.group_to_slot.view(
        s.num_layers, -1, s.groups_per_block
    )[:, pages]
    assert torch.equal(view.group_to_slot, expected.flatten(1))
    assert (ref.group_to_slot >= 0).sum() == (expected >= 0).sum()
    live = mask.bool().repeat_interleave(K)
    for name in ("slot_owner", "age"):
        assert torch.equal(getattr(view, name)[:, live], getattr(ref, name)[:, live])
    for name in ("clock", "eviction_hand"):
        assert torch.equal(getattr(view, name), getattr(ref, name))
    for name in JOB_STATE:
        value = getattr(view, name)
        assert value.data_ptr() == addresses[name]
        for i, layer in enumerate(view.layers):
            assert getattr(layer, name).data_ptr() == value[i].data_ptr()
            assert layer.read_map.data_ptr() == view.group_to_slot[i].data_ptr()


def test_active_loan_switches():
    shape = _shared_shape(blocks=48, prefill_gather="union", staged_writethrough=True)
    actual, ref = LaneEngine(shape), LaneEngine(shape)
    primary = HostHistoryRunnerView(
        actual.main_store, shape.max_write_rows, active_rows=8
    )
    twin = primary.twin(actual.main_store)
    assert twin.active is primary.active
    assert primary.group_to_slot.shape == (shape.num_layers, 8 * shape.groups_per_block)
    addresses = {n: getattr(primary, n).data_ptr() for n in JOB_STATE}
    runner = object.__new__(PrefillLaneRunner)
    runner.host_history = primary
    runner._host_job, runner._host_saved = None, {}
    _warm_view(actual, primary)
    _warm_view(actual, twin)
    actual.main_store.reset_hot_state()
    loans: dict[str, list[int]] = {}
    ends = {"X": 112, "Y": 76, "Z": 24}
    for engine in (actual, ref):
        engine.gen.manual_seed(5)
        engine.rng.seed(5)
        _history(engine, reqs=("a", "X"), lengths=(9, 16))
        # One already committed prefix page, physically shared by X and Y.
        engine.blocks["Y"] = engine.blocks["X"].copy()
        engine.length["Y"] = 16
        engine.ensure_blocks("Z", ends["Z"])
        for name, count in (("X", 5), ("Y", 7)):
            ids = engine.admit(name, ends[name], count)
            assert loans.setdefault(name, ids) == ids
        engine.decode("a")
    loans["Z"] = loans["X"]
    main = _snapshot(actual.main_store)
    resident = actual.main_layer.slot_owner >= 0
    assert resident.any()
    main_kv = actual.main_layer.hot[resident]
    views = {}
    jobs = {"X": 1, "Y": 2, "Z": 3}
    begin = primary.begin_job
    evicted = overlap = False
    for name, paired in (
        ("X", True),
        ("Y", False),
        ("X", True),
        ("Y", True),
        ("X", True),
        ("X", True),
        ("Z", True),
        ("Y", True),
    ):
        ids, pages = loans[name], actual.blocks[name]
        if name not in views:
            views[name] = HostHistoryRunnerView(ref.main_store, shape.max_write_rows)
            views[name].begin_job(ids)
        expected = views[name]
        # Bind the proposed new argument only. Real runner owns save, resume and end.
        primary.begin_job = partial(begin, history_ids=pages)
        runner.enter_job(jobs[name], ids)
        _compare(primary, expected, pages, ids, addresses)
        if paired:
            twin.follow(primary)
            _compare(twin, expected, pages, ids, addresses)
        for frame in (primary, twin) if paired else (primary,):
            before = expected.slot_owner.clone()
            _chunk(actual, frame, name)
            _chunk(ref, expected, name)
            evicted |= bool(((before >= 0) & (before != expected.slot_owner)).any())
            _compare(frame, expected, pages, ids, addresses)
            m = int(expected.miss_count)
            assert m == int(frame.miss_count)
            assert torch.equal(frame.victim_slots[:m], expected.victim_slots[:m])
            _assert_unchanged(actual.main_store, main)
            assert torch.equal(actual.main_layer.hot[resident], main_kv)
            assert torch.equal(actual.main_store.ready, ref.main_store.ready)
            assert torch.equal(
                _bits(actual.main_store.host), _bits(ref.main_store.host)
            )
            if "Y" in views and actual.length["X"] < ends["X"]:
                prefix = actual.blocks["X"][0] * shape.groups_per_block
                owner = frame.layer("l1").slot_owner
                overlap |= any(
                    int((owner == gid).sum()) == 2 for gid in range(prefix, prefix + 4)
                )
            for job, other in views.items():
                if job == "X" and "Z" in views:
                    continue
                live = other.layer("l1").slot_owner >= 0
                assert torch.equal(
                    _bits(actual.main_layer.hot[live]), _bits(ref.main_layer.hot[live])
                )
        if actual.length[name] == ends[name]:
            runner.end_job(jobs[name])
    assert evicted and overlap
    assert {n: actual.length[n] for n in ends} == ends
    assert runner._host_job is None and not runner._host_saved


@pytest.mark.parametrize(
    ("dtype", "layout", "slots_per_block"),
    [(torch.int8, "int8", 7), (torch.float16, "auto", 2)],
)
def test_dcp_subpages(dtype, layout, slots_per_block):
    from vllm.models.qwen4_exp.nvidia.host_kv.history import HostHistoryStore

    from .test_host_kv_history import _shape

    def i32(data):
        return torch.tensor(data, dtype=torch.int32)

    for rank in (0, 1):
        s = _shape(
            blocks=12,
            requests=1,
            kernel_blocks_per_block=3,
            kernel_block_tokens=8,
            kv_heads=1,
            head_dim=256,
            dtype=dtype,
            dcp_world_size=2,
            dcp_rank=rank,
            interleave=2,
            layout_cache_dtype=layout,
            staged_writethrough=True,
            slots_per_block=slots_per_block,
            hot_slots=12 * slots_per_block,
        )
        engines = []
        for active in (False, True):
            hot = [
                torch.zeros(s.hot_shape(), dtype=s.dtype) for _ in range(s.num_layers)
            ]
            store = HostHistoryStore(s, ["l0", "l1"], device="cpu", hot_views=hot)
            store.host.zero_()
            store.begin_blocks([9, 2])
            v = HostHistoryRunnerView(
                store, s.max_write_rows, active_rows=3 if active else None
            )
            if v.active:
                tensors = [
                    store.host,
                    store.ready,
                    *hot,
                    v.active.mask,
                    v.active.loc,
                    v.group_to_slot,
                    v.slot_owner,
                    v.age,
                    v.clock,
                    v.eviction_hand,
                ]
                before = [t.clone() for t in tensors]
                v.indices[0].zero_()
                v.warmup_compact(i32([[0, 0, 0]]))
                assert (v.indices[0] == -1).all()
                assert v.write_plan is None and not v.write_plan_all_prefill
                assert all(torch.equal(t, old) for t, old in zip(tensors, before))
            v.begin_job([4, 6, 7, 8], [9, 2])
            engines.append(v)
        # Last local token of the first segment shares its hot group with
        # the first local token of the next. Exercise resident writes on resume.
        for lo, hi in [(0, 44), (44, 95)]:
            outputs = []
            for v in engines:
                if lo:
                    v.restore_job(v.save_job())
                slots = []
                for p in range(lo, hi):
                    local = (p % 48) // 4 * 2 + p % 2
                    slots.append(
                        [9, 2][p // 48] * 24 + local if p % 4 // 2 == rank else -1
                    )
                v.prepare_write(slots)
                key = (
                    torch.arange(lo * 256, hi * 256).reshape(-1, 1, 256) % 251
                ).half()
                layer = v.layers[1]
                layer.write(
                    key,
                    -key,
                    torch.tensor(slots),
                    layout,
                    torch.tensor(1.0),
                    torch.tensor(1.0),
                )
                nlocal = hi // 4 * 2 + min(max(hi % 4 - 2 * rank, 0), 2)
                outputs.append(
                    layer.gather(
                        i32([[0, 8, 16, 21, nlocal - 1, -1]]),
                        i32([0]),
                        i32([[27, 28, 29, 6, 7, 8]]),
                        i32([hi]),
                    ).clone()
                )
            assert torch.equal(*outputs)
            a, b = engines
            assert torch.equal(a.ready, b.ready)
            assert torch.equal(a.host, b.host)
            assert torch.equal(a.layers[1].hot, b.layers[1].hot)
            assert torch.equal(
                a.group_to_slot.view(2, 12, 6)[:, [9, 2]],
                b.group_to_slot.view(2, 3, 6)[:, 1:],
            )
