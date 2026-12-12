# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import uuid
from pathlib import Path

import pytest
import torch

import vllm.distributed.ec_transfer.ec_connector.cpu.scheduler as sched_mod
from tests.v1.ec_connector.unit.utils import create_ec_vllm_config, scheduler_step
from vllm.config.ec_transfer import ECRole
from vllm.distributed.ec_transfer.ec_connector.cpu.common import (
    ECCPUWorkerMetadata,
    create_ec_shared_region,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.ec_shared_region import (
    ECSharedRegion,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.scheduler import ECCPUScheduler
from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFieldElem,
    MultiModalKwargsItem,
)

_N = 16
_BS = 64


class _Pos:
    def __init__(self, offset, length):
        self.offset = offset
        self.length = length

    def get_num_embeds(self):
        return self.length


class _Feature:
    def __init__(self, mm_hash, length=1, identifier=None):
        self.mm_hash = mm_hash
        self.identifier = identifier if identifier is not None else mm_hash
        self.mm_position = _Pos(0, length)
        self.modality = "image"
        self.data = None


class _Request:
    _counter = 0

    def __init__(self, features, request_id=None):
        self.mm_features = features
        self.ec_transfer_params = None
        if request_id is None:
            _Request._counter += 1
            self.request_id = f"req_{_Request._counter}"
        else:
            self.request_id = request_id


class _WorkerOutput:
    """Stand-in for ECConnectorOutput carrying a completion report.

    `saves` are mm_hashes; `loads` are transfer ids. One entry per reporting
    rank, so a list holding the same id twice is two ranks reporting it.
    """

    def __init__(self, *, saves=None, loads=None):
        self.ec_connector_worker_meta = ECCPUWorkerMetadata(
            completed_saves=list(saves or []),
            completed_loads=list(loads or []),
        )


def _make_scheduler(
    monkeypatch,
    num_blocks=_N,
    *,
    ec_role: ECRole = "ec_both",
    tensor_parallel_size=1,
    encoder_output_widths=None,
) -> ECCPUScheduler:
    region = ECSharedRegion(
        engine_id=str(uuid.uuid4()),
        num_blocks=num_blocks,
        block_size_bytes=_BS,
    )
    monkeypatch.setattr(sched_mod, "create_ec_shared_region", lambda cfg: region)

    return ECCPUScheduler(
        create_ec_vllm_config(
            ec_role=ec_role,
            tensor_parallel_size=tensor_parallel_size,
            encoder_output_widths=encoder_output_widths,
        )
    )


def _load_ids(meta) -> list[int]:
    """Transfer ids the scheduler dispatched in this step's metadata."""
    return [transfer_id for transfer_id, _, _ in meta.loads.values()]


def _load_blocks(meta, mm_hash: str) -> list[int]:
    """Block ids the scheduler dispatched for one load."""
    return meta.loads[mm_hash][1]


def _seed_cached(s: ECCPUScheduler, mm_hash: str, n_blocks: int):
    """Pre-populate a ready cache entry backed by real blocks."""
    s._cache.alloc(mm_hash, n_blocks, (n_blocks, _BS // s._dtype.itemsize))
    s._cache.mark_ready(mm_hash)


def test_offload_reuse_cycle(monkeypatch):
    s = _make_scheduler(monkeypatch)
    # Two blocks, so the reload also pins down that every allocated block id
    # comes back in meta.loads, not just the first.
    req = _Request([_Feature("h1", length=2)])

    # Step A: first sight — allocate and save.
    assert s.has_cache_item("h1") is False
    assert s.ensure_cache_available(req, 0) is True
    s.update_state_after_alloc(req, 0)
    meta_a = s.build_connector_meta(scheduler_output=scheduler_step())
    assert "h1" in meta_a.saves
    assert meta_a.loads == {}
    # Not ready until the worker reports the save memcpy complete.
    assert s.has_cache_item("h1") is False

    # Worker reports the save copy finished → entry becomes ready.
    s.update_connector_output(_WorkerOutput(saves=["h1"]))
    assert s.has_cache_item("h1") is True

    # Step C: reload now works — entry is ready at update_state_after_alloc time.
    s.update_state_after_alloc(req, 0)
    meta_c = s.build_connector_meta(scheduler_output=scheduler_step())
    assert "h1" in meta_c.loads
    assert _load_blocks(meta_c, "h1") == meta_a.saves["h1"]

    s.shutdown()


def test_has_cache_item_false_when_not_consumer(monkeypatch):
    s = _make_scheduler(monkeypatch, ec_role="ec_producer")
    assert s.has_cache_item("anything") is False
    s.shutdown()


def test_connector_keys_on_identifier_not_mm_hash(monkeypatch):
    """The connector must key the encoder cache on feature.identifier (what
    has_cache_item is called with), NOT feature.mm_hash."""
    s = _make_scheduler(monkeypatch)
    req = _Request([_Feature("PROC_KEY", length=1, identifier="ENC_KEY")])
    s.update_state_after_alloc(req, 0)
    meta = s.build_connector_meta(scheduler_output=scheduler_step())
    assert "ENC_KEY" in meta.saves
    assert "PROC_KEY" not in meta.saves
    # Not ready until the completion report.
    assert s.has_cache_item("ENC_KEY") is False
    # After the report it becomes ready — keyed on identifier.
    s.update_connector_output(_WorkerOutput(saves=["ENC_KEY"]))
    assert s.has_cache_item("ENC_KEY") is True
    assert s.has_cache_item("PROC_KEY") is False
    s.shutdown()


def test_cpu_region_evicts_oldest_unused(monkeypatch):
    # Region holds exactly 2 one-block encodings.
    s = _make_scheduler(monkeypatch, num_blocks=2)

    # Fill with A and B, marking each ready via a completion report.
    for h in ("A", "B"):
        s.update_state_after_alloc(_Request([_Feature(h, length=1)]), 0)
        s.build_connector_meta(scheduler_output=scheduler_step())
        s.update_connector_output(_WorkerOutput(saves=[h]))
    assert s.has_cache_item("A") is True
    assert s.has_cache_item("B") is True

    # Allocate C: must evict A (oldest) to make room.
    s.update_state_after_alloc(_Request([_Feature("C", length=1)]), 0)
    s.build_connector_meta(scheduler_output=scheduler_step())
    assert s.has_cache_item("A") is False  # evicted
    assert s.has_cache_item("B") is True


def test_multiple_mm_items_per_request(monkeypatch):
    s = _make_scheduler(monkeypatch)
    req = _Request([_Feature("h1", length=1), _Feature("h2", length=1)])
    s.update_state_after_alloc(req, 0)
    s.update_state_after_alloc(req, 1)
    meta = s.build_connector_meta(scheduler_output=scheduler_step())
    assert set(meta.saves) == {"h1", "h2"}

    # Worker reports both saves complete.
    s.update_connector_output(_WorkerOutput(saves=["h1", "h2"]))
    assert s.has_cache_item("h1") is True
    assert s.has_cache_item("h2") is True

    # Now reload both.
    s.update_state_after_alloc(req, 0)
    s.update_state_after_alloc(req, 1)
    meta2 = s.build_connector_meta(scheduler_output=scheduler_step())
    assert set(meta2.loads) == {"h1", "h2"}
    s.shutdown()


def test_loads_only_serves_hashes_touched_this_step(monkeypatch):
    s = _make_scheduler(monkeypatch)
    _seed_cached(s, "a", n_blocks=2)
    _seed_cached(s, "b", n_blocks=2)

    s.update_state_after_alloc(_Request([_Feature("a")]), 0)
    meta = s.build_connector_meta(scheduler_output=scheduler_step())
    assert "a" in meta.loads
    assert "b" not in meta.loads
    s.shutdown()


def test_repeated_reload_same_step_loads_once(monkeypatch):
    """The same mm_hash requested twice in one step must appear in
    meta.loads exactly once."""
    s = _make_scheduler(monkeypatch)
    _seed_cached(s, "a", n_blocks=2)

    s.update_state_after_alloc(_Request([_Feature("a")]), 0)
    s.update_state_after_alloc(_Request([_Feature("a")]), 0)
    meta = s.build_connector_meta(scheduler_output=scheduler_step())
    assert list(meta.loads.keys()).count("a") == 1
    s.shutdown()


def test_load_not_emitted_for_uncached_entry(monkeypatch):
    """A feature that was never saved must not appear in meta.loads."""
    s = _make_scheduler(monkeypatch)
    s.update_state_after_alloc(_Request([_Feature("missing")]), 0)
    meta = s.build_connector_meta(scheduler_output=scheduler_step())
    assert meta.loads == {}
    s.shutdown()


def test_load_pin_protects_blocks_until_freed_and_released(monkeypatch):
    """Loaded blocks stay pinned while the GPU encoder cache holds the entry,
    since every prefill step copies rows from them, and until the worker
    reports the copies before the free finished. Observable: a save that needs
    eviction cannot reclaim a still-pinned loaded entry."""
    # 2 blocks, both occupied by "a" (ready).
    s = _make_scheduler(monkeypatch, num_blocks=2, ec_role="ec_consumer")
    _seed_cached(s, "a", n_blocks=2)

    # Load "a" — pins it.
    s.update_state_after_alloc(_Request([_Feature("a")]), 0)
    meta = s.build_connector_meta(scheduler_output=scheduler_step())
    assert "a" in meta.loads
    (transfer_id,) = _load_ids(meta)

    # Still resident: a report for it is not expected and must not unpin.
    s.update_connector_output(_WorkerOutput(loads=[transfer_id]))
    assert not _evictable(s, "a")

    # Freed: the release goes out, but the blocks hold until it is reported.
    meta = s.build_connector_meta(scheduler_output=scheduler_step(freed=("a",)))
    assert meta.releases == [transfer_id]
    assert not _evictable(s, "a")

    s.update_connector_output(_WorkerOutput(loads=[transfer_id]))
    assert _evictable(s, "a")
    s.shutdown()


def _evictable(s: ECCPUScheduler, mm_hash: str) -> bool:
    """Whether the region may reclaim the blocks of a consumer's entry."""
    return s._cache.get(mm_hash).evictable


def test_ec_both_load_stays_pinned_until_freed(monkeypatch):
    """An ec_both instance keeps loads host resident, as a consumer does:
    its copy report does not release the pin; freeing the entry from the GPU
    encoder cache and the release report do."""
    s = _make_scheduler(monkeypatch, num_blocks=2)
    _seed_cached(s, "a", n_blocks=2)
    s.update_state_after_alloc(_Request([_Feature("a")]), 0)
    meta = s.build_connector_meta(scheduler_output=scheduler_step())
    (transfer_id,) = _load_ids(meta)
    s.update_connector_output(_WorkerOutput(loads=[transfer_id]))
    assert _evictable(s, "a") is False

    assert _free(s, "a") == [transfer_id]
    s.update_connector_output(_WorkerOutput(loads=[transfer_id]))
    assert _evictable(s, "a") is True
    s.shutdown()


def _can_evict(s: ECCPUScheduler, mm_hash: str, n_blocks: int) -> bool:
    """Whether a new save of `mm_hash` can claim `n_blocks`, i.e. whether the
    blocks currently held by other entries are reclaimable."""
    s.update_state_after_alloc(_Request([_Feature(mm_hash, length=n_blocks)]), 0)
    meta = s.build_connector_meta(scheduler_output=scheduler_step())
    return mm_hash in meta.saves


def _free(s: ECCPUScheduler, *mm_hashes: str) -> list[int]:
    """Free entries from the GPU encoder cache; return the released ids."""
    return s.build_connector_meta(scheduler_output=scheduler_step(mm_hashes)).releases


def test_release_needs_every_participant_before_unpin(monkeypatch):
    """With two participating ranks, one report must not release the pin.

    This is the multi-rank case: each rank copies rows from the same CPU
    blocks, so the blocks stay in use until the last rank is done.
    """
    s = _make_scheduler(
        monkeypatch, num_blocks=2, tensor_parallel_size=2, ec_role="ec_consumer"
    )
    _seed_cached(s, "a", n_blocks=2)

    s.update_state_after_alloc(_Request([_Feature("a")]), 0)
    (transfer_id,) = _load_ids(s.build_connector_meta(scheduler_step()))
    assert s.has_pending_push_work() is False  # resident only
    assert _free(s, "a") == [transfer_id]
    assert s.has_pending_push_work() is True

    # First rank reports: still in use by the second, so "a" must hold.
    s.update_connector_output(_WorkerOutput(loads=[transfer_id]))
    assert not _evictable(s, "a")
    assert s.has_pending_push_work() is True

    # Second rank reports: now it is genuinely free.
    s.update_connector_output(_WorkerOutput(loads=[transfer_id]))
    assert s.has_pending_push_work() is False
    assert _evictable(s, "a")
    s.shutdown()


def test_late_report_does_not_release_a_later_load_of_same_hash(monkeypatch):
    """A straggling report from one dispatch must not release the pin taken by
    a subsequent dispatch of the same mm_hash.

    This is what the transfer id is for: mm_hash identifies a cache entry, not
    a transfer, so it cannot tell the two dispatches apart.
    """
    s = _make_scheduler(
        monkeypatch, num_blocks=2, tensor_parallel_size=2, ec_role="ec_consumer"
    )
    _seed_cached(s, "a", n_blocks=2)

    # First dispatch, freed and fully reported by both ranks → pin released.
    s.update_state_after_alloc(_Request([_Feature("a")]), 0)
    (first_id,) = _load_ids(s.build_connector_meta(scheduler_step()))
    _free(s, "a")
    s.update_connector_output(_WorkerOutput(loads=[first_id, first_id]))
    assert s.has_pending_push_work() is False

    # Second dispatch of the same hash takes a fresh pin.
    s.update_state_after_alloc(_Request([_Feature("a")]), 0)
    (second_id,) = _load_ids(s.build_connector_meta(scheduler_step()))
    assert second_id != first_id
    _free(s, "a")

    # A replayed report for the first dispatch must be ignored entirely.
    s.update_connector_output(_WorkerOutput(loads=[first_id, first_id]))
    assert s.has_pending_push_work() is True
    assert not _evictable(s, "a")
    s.shutdown()


def test_resident_load_survives_chunks_sharing_and_preemption(monkeypatch):
    """One pin per load the GPU encoder cache holds, whatever the requests do.

    Chunked prefill and other requests reusing the mm_hash hit the GPU encoder
    cache and never reach the connector. An entry the encoder cache evicts and
    allocates again in one pass is never freed on the worker, so it keeps its
    load. Preemption frees the entry; a recompute loads it again.
    """
    s = _make_scheduler(monkeypatch, num_blocks=2, ec_role="ec_consumer")
    _seed_cached(s, "a", n_blocks=2)
    req1, req2 = _Request([_Feature("a")]), _Request([_Feature("a")])

    s.update_state_after_alloc(req1, 0)
    (first_id,) = _load_ids(s.build_connector_meta(scheduler_step()))
    for _ in range(3):  # later chunks of req1, and req2 sharing the entry
        assert s.build_connector_meta(scheduler_step()).loads == {}
    assert s._cache.get("a")._pin_count == 1

    # Evicted and allocated again within one pass: not freed, no second load.
    s.update_state_after_alloc(req2, 0)
    meta = s.build_connector_meta(scheduler_step())
    assert meta.loads == {} and meta.releases == []
    assert s._cache.get("a")._pin_count == 1

    # Preempted and freed, then recomputed: a fresh load and pin.
    assert _free(s, "a") == [first_id]
    s.update_state_after_alloc(req1, 0)
    (second_id,) = _load_ids(s.build_connector_meta(scheduler_step()))
    assert s._cache.get("a")._pin_count == 2
    s.update_connector_output(_WorkerOutput(loads=[first_id]))
    assert s._cache.get("a")._pin_count == 1
    assert _free(s, "a") == [second_id]
    s.update_connector_output(_WorkerOutput(loads=[second_id]))
    assert s._cache.get("a").evictable
    s.shutdown()


def test_encoder_cache_reset_releases_resident_loads(monkeypatch):
    """A reset drops GPU encoder cache entries without freeing them; their
    loads are released, and the next allocation loads again."""
    s = _make_scheduler(monkeypatch, num_blocks=2, ec_role="ec_consumer")
    _seed_cached(s, "a", n_blocks=2)
    s.update_state_after_alloc(_Request([_Feature("a")]), 0)
    (first_id,) = _load_ids(s.build_connector_meta(scheduler_step()))

    s.reset_encoder_cache()
    s.update_state_after_alloc(_Request([_Feature("a")]), 0)
    meta = s.build_connector_meta(scheduler_step())
    assert meta.releases == [first_id]
    assert "a" in meta.loads
    s.shutdown()


def test_region_full_skips_save_and_never_blocks(monkeypatch):
    """When the region is fully occupied by pinned entries, new saves are
    silently skipped and ensure_cache_available never blocks."""
    s = _make_scheduler(monkeypatch, num_blocks=1)
    _seed_cached(s, "pinned", n_blocks=1)
    s._cache.pin("pinned")

    req = _Request([_Feature("new", length=1)])
    assert s.ensure_cache_available(req, 0) is True

    s.update_state_after_alloc(req, 0)
    meta = s.build_connector_meta(scheduler_output=scheduler_step())
    assert "new" not in meta.saves
    assert s.has_cache_item("new") is False

    s._cache.unpin("pinned")
    s.shutdown()


def test_producer_only_never_emits_loads(monkeypatch):
    """A producer-only scheduler must never populate meta.loads, even when
    entries are ready."""
    s = _make_scheduler(monkeypatch, ec_role="ec_producer")
    req = _Request([_Feature("h1", length=1)])

    s.update_state_after_alloc(req, 0)
    meta = s.build_connector_meta(scheduler_output=scheduler_step())
    assert "h1" in meta.saves
    assert meta.loads == {}

    s.update_connector_output(_WorkerOutput(saves=["h1"]))

    # Even if we re-encounter the same feature, no load.
    s.update_state_after_alloc(req, 0)
    meta2 = s.build_connector_meta(scheduler_output=scheduler_step())
    assert meta2.loads == {}
    s.shutdown()


def test_consumer_only_never_emits_saves(monkeypatch):
    """A consumer-only scheduler must never populate meta.saves."""
    s = _make_scheduler(monkeypatch, ec_role="ec_consumer")
    _seed_cached(s, "a", n_blocks=1)

    req = _Request([_Feature("a", length=1)])
    s.update_state_after_alloc(req, 0)
    meta = s.build_connector_meta(scheduler_output=scheduler_step())
    assert meta.saves == {}
    assert "a" in meta.loads
    s.shutdown()


def test_consumer_only_has_cache_item(monkeypatch):
    """Consumer-only: has_cache_item works normally for ready entries."""
    s = _make_scheduler(monkeypatch, ec_role="ec_consumer")
    assert s.has_cache_item("a") is False
    _seed_cached(s, "a", n_blocks=1)
    assert s.has_cache_item("a") is True
    s.shutdown()


def test_save_not_emitted_for_already_cached_entry(monkeypatch):
    """An entry already in the cache (from a prior save) must not trigger
    a second allocation or appear in meta.saves again."""
    s = _make_scheduler(monkeypatch)
    req = _Request([_Feature("h1", length=1)])

    # First encounter → save.
    s.update_state_after_alloc(req, 0)
    meta1 = s.build_connector_meta(scheduler_output=scheduler_step())
    assert "h1" in meta1.saves

    # Second encounter (same step or later) → no save.
    s.update_state_after_alloc(req, 0)
    meta2 = s.build_connector_meta(scheduler_output=scheduler_step())
    assert "h1" not in meta2.saves
    s.shutdown()


# ── completion reporting (update_connector_output) ──────────────────────────


def test_update_connector_output_ignores_foreign_meta(monkeypatch):
    """A worker output whose payload is not an ECCPUWorkerMetadata is a
    no-op — no cache mutation, no crash."""
    s = _make_scheduler(monkeypatch)
    _seed_cached(s, "a", n_blocks=1)

    class _Foreign:
        ec_connector_worker_meta = object()

    s.update_connector_output(_Foreign())  # must not raise
    assert s.has_cache_item("a") is True
    s.shutdown()


def test_update_connector_output_ignores_unknown_report(monkeypatch):
    """Reports for a never-seen save hash or a transfer id this scheduler never
    dispatched are dropped rather than mutating unrelated state."""
    s = _make_scheduler(monkeypatch)
    s.update_connector_output(_WorkerOutput(saves=["gone"], loads=[4242]))
    assert s.has_cache_item("gone") is False
    s.shutdown()


# ── has_pending_push_work ───────────────────────────────────────────────────


def test_has_pending_push_work_tracks_inflight_save(monkeypatch):
    """A dispatched-but-unconfirmed save keeps push work pending until the
    completion report marks it ready."""
    s = _make_scheduler(monkeypatch)
    assert s.has_pending_push_work() is False

    s.update_state_after_alloc(_Request([_Feature("h1", length=1)]), 0)
    s.build_connector_meta(scheduler_output=scheduler_step())
    assert s.has_pending_push_work() is True  # save not yet confirmed

    s.update_connector_output(_WorkerOutput(saves=["h1"]))
    assert s.has_pending_push_work() is False
    s.shutdown()


def test_has_pending_push_work_tracks_inflight_release(monkeypatch):
    """A resident load is idle work; a release keeps push work pending until
    its completion report unpins the entry."""
    s = _make_scheduler(monkeypatch, ec_role="ec_consumer")
    _seed_cached(s, "a", n_blocks=1)
    assert s.has_pending_push_work() is False  # ready + unpinned

    s.update_state_after_alloc(_Request([_Feature("a")]), 0)
    meta = s.build_connector_meta(scheduler_output=scheduler_step())
    assert s.has_pending_push_work() is False  # pinned while resident

    _free(s, "a")
    assert s.has_pending_push_work() is True  # awaiting the release report
    s.update_connector_output(_WorkerOutput(loads=_load_ids(meta)))
    assert s.has_pending_push_work() is False
    s.shutdown()


# ── shutdown ────────────────────────────────────────────────────────────────


def test_shutdown_disables_roles_and_cleans_region(monkeypatch):
    """After shutdown the scheduler serves no items and the region is
    cleaned up."""
    s = _make_scheduler(monkeypatch, num_blocks=2)
    _seed_cached(s, "a", n_blocks=2)
    assert s.has_cache_item("a") is True

    s.shutdown()
    assert s.has_cache_item("a") is False  # consumer role disabled


@pytest.mark.parametrize("keep_mapping", [False, True])
def test_scheduler_unlinks_region_created_by_worker(keep_mapping):
    config = create_ec_vllm_config()
    config.ec_transfer_config.ec_connector_extra_config["ec_cpu_bytes"] = _N * _BS
    worker_region = create_ec_shared_region(config)
    try:
        path = Path(worker_region._mmap_path)
        assert path.exists()
        scheduler = ECCPUScheduler(config)
        try:
            assert not path.exists()
            worker_region.blocks[0, 0] = 42
            assert scheduler._region.blocks[0, 0].item() == 42

            scheduler._region_in_use = keep_mapping
            scheduler.shutdown()

            assert not path.exists()
            assert worker_region.blocks[0, 0].item() == 42
            assert (scheduler._region._mmap_obj is not None) is keep_mapping
        finally:
            scheduler._region.cleanup()
    finally:
        worker_region.cleanup()


def _at(mm_hash, offset, length):
    feature = _Feature(mm_hash, length=length)
    feature.mm_position = _Pos(offset, length)
    return feature


def test_lane_loads_pin_what_the_job_reaches_until_every_rank_reports(monkeypatch):
    """A lane job loads, under ids of its own, the ready outputs of tokens
    [start, end] (end: the drafter's lookahead); the pins drop once every
    rank has reported."""
    s = _make_scheduler(monkeypatch, ec_role="ec_consumer", tensor_parallel_size=2)
    s._expected_load_reports = 2
    for h in ("before", "a", "late", "end", "after"):
        _seed_cached(s, h, 1)
    s._cache.alloc("pending", 1, (1, _BS // s._dtype.itemsize))  # not ready
    req = _Request(
        [
            _at("before", 0, 10),
            _at("a", 20, 10),
            _at("pending", 60, 10),
            _at("late", 90, 20),
            _at("end", 200, 10),
            _at("after", 201, 10),
        ]
    )

    meta = s.build_lane_meta(req, 15, 200)

    assert list(meta.loads) == ["a", "late", "end"]
    assert len(set(_load_ids(meta))) == 3
    assert not s._resident
    for h in meta.loads:
        assert not s._cache.get(h).evictable
    assert s._cache.get("before").evictable
    # The main runner loads the same output under its own id and pin.
    s.update_state_after_alloc(req, 1)
    main = s.build_connector_meta(scheduler_output=scheduler_step())
    assert _load_ids(main)[0] not in _load_ids(meta)

    lane_a = meta.loads["a"][0]
    s.update_connector_output(_WorkerOutput(loads=[lane_a]))
    assert lane_a in s._load_acks
    s.update_connector_output(_WorkerOutput(loads=[lane_a]))
    assert lane_a not in s._load_acks
    s.shutdown()


def test_lane_pins_its_loads_before_it_allocates_saves(monkeypatch):
    """An ec_both lane job loads the ready output it reaches even when the
    blocks for an output it encodes would evict it: loads are pinned first."""
    s = _make_scheduler(monkeypatch, num_blocks=1)
    _seed_cached(s, "b", 1)
    meta = s.build_lane_meta(_Request([_at("a", 0, 1), _at("b", 20, 1)]), 0, 100)
    assert list(meta.loads) == ["b"] and not meta.saves
    s.shutdown()


def test_lane_loads_nothing_without_a_consumer_or_a_ready_output(monkeypatch):
    producer = _make_scheduler(monkeypatch, ec_role="ec_producer")
    _seed_cached(producer, "a", 1)
    assert producer.build_lane_meta(_Request([_at("a", 0, 10)]), 0, 100) is None
    producer.shutdown()
    consumer = _make_scheduler(monkeypatch, ec_role="ec_consumer")
    assert consumer.build_lane_meta(_Request([_at("b", 0, 10)]), 0, 100) is None
    consumer.shutdown()


def _image(mm_hash, offset, length):
    feature = _Feature(mm_hash, length=length)
    feature.mm_position = _Pos(offset, length)
    return feature


def test_lru_eviction_keeps_the_entry_a_load_used(monkeypatch):
    """A and B are ready, A older; a load of A makes it the most recent, so
    a new save evicts B."""
    s = _make_scheduler(monkeypatch, num_blocks=2)
    for h in ("A", "B"):
        _seed_cached(s, h, n_blocks=1)
    s.update_state_after_alloc(_Request([_Feature("A")]), 0)
    (transfer_id,) = _load_ids(s.build_connector_meta(scheduler_step()))
    _free(s, "A")
    s.update_connector_output(_WorkerOutput(loads=[transfer_id]))

    assert _can_evict(s, "C", 1) is True
    assert s.has_cache_item("A") is True
    assert s.has_cache_item("B") is False
    s.shutdown()


def test_can_admit_counts_whole_entries_of_adjacent_images(monkeypatch):
    """Two adjacent images that one step reaches (the end of one, the start
    of the next) need both outputs whole: each fits the region alone, both
    do not, so the request waits instead of failing; it is admitted once a
    pin is released."""
    s = _make_scheduler(monkeypatch, num_blocks=8)
    _seed_cached(s, "held", n_blocks=3)
    s.update_state_after_alloc(_Request([_Feature("held")]), 0)
    (transfer_id,) = _load_ids(s.build_connector_meta(scheduler_step()))
    # Five blocks are available; the request needs 3 + 3, counted once for
    # the repeated image.
    req = _Request([_image("x", 0, 3), _image("y", 3, 3), _image("x", 6, 3)])
    assert s.can_admit(_Request([_image("x", 0, 3)]), 0) is True
    s.build_connector_meta(scheduler_step())  # A new step, no reservation.
    assert s.can_admit(req, 0) is False
    assert s.take_unavailable_requests() == set()
    s.build_connector_meta(scheduler_step())  # A new step, nothing refused.
    # From token 6 on only the repeated x remains.
    assert s.can_admit(req, 6) is True

    _free(s, "held")
    s.update_connector_output(_WorkerOutput(loads=[transfer_id]))
    assert s.can_admit(req, 0) is True
    s.shutdown()


def test_can_admit_counts_own_cached_entries_as_taken(monkeypatch):
    """An output already in the region needs no new blocks, but they are no
    longer free to evict for the request's other outputs; outputs being
    written are not available at all."""
    s = _make_scheduler(monkeypatch, num_blocks=8)
    _seed_cached(s, "x", n_blocks=4)
    s._cache.alloc("writing", 2, (2, _BS // s._dtype.itemsize))
    req = _Request([_image("x", 0, 4), _image("y", 4, 3)])
    assert s.can_admit(req, 0) is False
    s.build_connector_meta(scheduler_step())  # A new step, nothing refused.
    assert s.can_admit(_Request([_image("x", 0, 4), _image("y", 4, 2)]), 0) is True
    s.shutdown()


def test_save_is_not_readable_until_its_copy_completes(monkeypatch):
    """A saved output becomes ready only once the save rank reports its
    copy: before that a request reaching it loads nothing and the entry is
    not evicted."""
    s = _make_scheduler(monkeypatch, num_blocks=2)
    req = _Request([_Feature("a", length=2)])
    s.update_state_after_alloc(req, 0)
    assert "a" in s.build_connector_meta(scheduler_step()).saves

    s.update_state_after_alloc(_Request([_Feature("a", length=2)]), 0)
    assert s.build_connector_meta(scheduler_step()).loads == {}
    assert s.has_cache_item("a") is False
    assert _can_evict(s, "b", 2) is False

    s.update_connector_output(_WorkerOutput(saves=["a"]))
    s.update_state_after_alloc(_Request([_Feature("a", length=2)]), 0)
    assert "a" in s.build_connector_meta(scheduler_step()).loads
    s.shutdown()


def test_unmeasured_modality_embedding_is_cached_at_its_own_width(monkeypatch):
    """With video limited to 0 and --enable-mm-embeds, video embedding inputs
    are valid, but the producer measured no video width: the embedding the
    request carries sizes the save, as a measured modality's width does."""
    s = _make_scheduler(monkeypatch, encoder_output_widths={"image": 32})
    video = _Feature("v", length=2)
    video.modality = "video"
    video.data = MultiModalKwargsItem(
        {
            "video_embeds": MultiModalFieldElem(
                data=torch.zeros(2, 64), field=MultiModalBatchedField()
            )
        }
    )
    req = _Request([video, _image("i", 2, 2)])
    assert s.can_admit(req, 0) is True
    assert s.ensure_cache_available(req, 0) is True
    assert s.take_unavailable_requests() == set()
    s.update_state_after_alloc(req, 0)
    s.update_state_after_alloc(req, 1)
    assert set(s.build_connector_meta(scheduler_step()).saves) == {"v", "i"}
    assert s._cache.get("v").shape == (2, 64)
    s.shutdown()


def _held(s: ECCPUScheduler, n_blocks: int) -> None:
    """Pin ``n_blocks`` of the region under a load the encoder cache holds."""
    _seed_cached(s, "held", n_blocks=n_blocks)
    s.update_state_after_alloc(_Request([_Feature("held")]), 0)
    s.build_connector_meta(scheduler_step())


def test_can_admit_reserves_what_it_admits_for_the_step(monkeypatch):
    """Two requests each need 3 blocks and 4 are free: one step admits only
    the first. A request admitted but not scheduled gives its reservation
    back at the end of the step."""
    s = _make_scheduler(monkeypatch, num_blocks=8)
    _held(s, 4)
    first = _Request([_image("a", 0, 3)])
    second = _Request([_image("b", 0, 3)])
    assert s.can_admit(first, 0) is True
    assert s.can_admit(second, 0) is False
    s.build_connector_meta(scheduler_step())
    assert s.can_admit(second, 0) is True
    s.shutdown()


def test_admitted_save_turns_its_reservation_into_blocks(monkeypatch):
    """The main path's local encode allocates its save in
    update_state_after_alloc: the reservation becomes those blocks, counted
    once. The other request is judged on what is left, in the next step
    too, until the save is ready and evictable."""
    s = _make_scheduler(monkeypatch, num_blocks=8)
    _held(s, 4)
    first = _Request([_image("a", 0, 3)])
    assert s.can_admit(first, 0) is True
    s.update_state_after_alloc(first, 0)
    # One block is left, not reserved twice.
    assert s.can_admit(_Request([_image("c", 0, 1)]), 0) is True
    second = _Request([_image("b", 0, 3)])
    assert s.can_admit(second, 0) is False
    assert "a" in s.build_connector_meta(scheduler_step()).saves
    assert s.can_admit(second, 0) is False
    s.build_connector_meta(scheduler_step())
    s.update_connector_output(_WorkerOutput(saves=["a"]))
    assert s.can_admit(second, 0) is True
    s.shutdown()


def test_refused_request_holds_back_later_ones_needing_blocks(monkeypatch):
    """A large request does not fit: a later small one that would fit waits
    behind it for the step, and neither reserves anything. Requests needing
    no new blocks (text only, a region hit, a runner hit) are admitted."""
    s = _make_scheduler(monkeypatch, num_blocks=8)
    _held(s, 4)
    _seed_cached(s, "hit", n_blocks=1)
    s.bind_encoder_cache_query(
        lambda req, i: req.mm_features[i].mm_position.get_num_embeds()
        if req.mm_features[i].identifier == "runner"
        else None
    )
    large = _Request([_image("large", 0, 5)])
    small = _Request([_image("small", 0, 1)])
    assert s.can_admit(large, 0) is False
    assert s.can_admit(small, 0) is False
    assert s._reserved == {}
    assert s.can_admit(_Request([]), 0) is True
    assert s.can_admit(_Request([_image("hit", 0, 1)]), 0) is True
    assert s.can_admit(_Request([_image("runner", 0, 2)]), 0) is True
    s.build_connector_meta(scheduler_step())
    # The next step judges again from the head of the queue.
    assert s.can_admit(small, 0) is True
    s.shutdown()


def test_large_request_is_admitted_before_later_small_ones(monkeypatch):
    """Small requests cannot keep taking the room a large one waits for:
    once the pins are released, the large request is admitted first and
    the small one waits for what is left."""
    s = _make_scheduler(monkeypatch, num_blocks=8)
    _seed_cached(s, "held", n_blocks=4)
    s.update_state_after_alloc(_Request([_Feature("held")]), 0)
    (transfer_id,) = _load_ids(s.build_connector_meta(scheduler_step()))
    large = _Request([_image("large", 0, 7)])
    small = _Request([_image("small", 0, 2)])

    def step():
        """Judge the queue in arrival order; allocate what is admitted."""
        admitted = []
        for req in (large, small):
            if s.can_admit(req, 0):
                s.update_state_after_alloc(req, 0)
                admitted.append(req)
        s.build_connector_meta(scheduler_step())
        return admitted

    assert step() == []
    _free(s, "held")
    s.update_connector_output(_WorkerOutput(loads=[transfer_id]))
    assert step() == [large]
    s.shutdown()


def test_lane_save_turns_its_reservation_into_blocks(monkeypatch):
    s = _make_scheduler(monkeypatch, num_blocks=8)
    _held(s, 4)
    first = _Request([_image("a", 0, 3)])
    assert s.can_admit(first, 0) is True
    meta = s.build_lane_meta(first, 0, 3)
    assert meta is not None and "a" in meta.saves
    assert s.can_admit(_Request([_image("c", 0, 1)]), 0) is True
    s.shutdown()
