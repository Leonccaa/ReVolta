# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Domain reservations must preserve progress after asynchronous KV loads."""

from dataclasses import replace

import pytest

from tests.v1.core.long_context_kv_utils import production_specs
from tests.v1.core.test_async_kv_admission import HybridMockConnector, complete
from tests.v1.core.test_long_context_admission import (
    MAX_MODEL_LEN,
    SPAN,
    build,
    make_requests,
    recount,
    settings,
)
from tests.v1.core.test_scheduler_kv_capacity import make_config, make_scheduler
from tests.v1.kv_offload.test_host_page_ssd import LAYOUT, ROW, options
from tests.v1.kv_offload.test_unified_units import publish, store
from vllm.config import KVTransferConfig
from vllm.config.kernel import LongContextKVConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_kv_cache_configs, get_request_block_hasher
from vllm.v1.core.long_context_kv import HOST
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.kv_offload.base import make_offload_key
from vllm.v1.kv_offload.host.page_table import PageKind
from vllm.v1.kv_offload.host.persist import HostPageSsd
from vllm.v1.kv_offload.unified.units import VariantOffer
from vllm.v1.request import Request, RequestStatus

pytestmark = pytest.mark.cpu_test


def scheduler(
    *,
    enabled,
    full_isl,
    async_scheduling=False,
    matched=5 * SPAN,
    speculative_tokens=0,
):
    s = build(
        settings(
            host_pool_tokens=MAX_MODEL_LEN,
            hot_pool_gib=0.8 if speculative_tokens else 0.2,
        )
        if enabled
        else None,
        reserve_full_isl=full_isl,
        speculative_tokens=speculative_tokens,
    )
    if async_scheduling:
        s.vllm_config.scheduler_config.async_scheduling = True
        s = AsyncScheduler(
            vllm_config=s.vllm_config,
            kv_cache_config=s.kv_cache_config,
            structured_output_manager=s.structured_output_manager,
            block_size=16,
            hash_block_size=16,
        )
    cfg = s.vllm_config
    cfg.kv_transfer_config = KVTransferConfig(
        kv_connector="MockKVConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"matched_tokens": matched, "is_async": matched > 0},
    )
    s.connector = HybridMockConnector(cfg, KVConnectorRole.SCHEDULER, s.kv_cache_config)
    # Detach the real connector's host allocator and value policy.
    pool = s.host_history_pool
    if pool is not None and pool.host_pages.reservation_ledger is not None:
        table = pool.host_pages
        table.reservation_ledger = None
        table.value_policy = None
    return s


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("full_isl", [False, True])
@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("matched", [0, 5 * SPAN, 9 * SPAN])
@pytest.mark.parametrize("slack", [1, 8])
def test_dflash_single_request_fits_without_double_reservation(
    enabled, full_isl, async_scheduling, matched, slack
):
    """prefix regression. One legal request must fit, even with allocated draft
    lookahead.

    The host domain holds exactly ten pages. Both the full-ISL gate and the
    load's allocation can already cover the speculative successor. Clear the
    cache each wave so that later successes still exercise external loads.
    """
    s = scheduler(
        enabled=enabled,
        full_isl=full_isl,
        async_scheduling=async_scheduling,
        matched=matched,
        speculative_tokens=7,
    )
    ledger = s.kv_cache_manager.admission_ledger
    if ledger is not None:
        assert not ledger.plan.startup_problems()
    for wave in range(256):
        assert s.kv_cache_manager.reset_prefix_cache()
        request = make_requests(1, MAX_MODEL_LEN - slack, 1, tag=f"spec{wave}-")[0]
        s.add_request(request)
        for tick in range(128):
            output = s.schedule()
            received = {request.request_id} if tick % 4 == 3 else set()
            complete(s, output, received=received)
            if ledger is not None:
                assert ledger.in_use == recount(s)
                assert ledger.hot_used <= ledger.plan.hot_pool_groups
            if request.is_finished():
                break
        assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED
        check_drained(s)


@pytest.mark.parametrize("full_isl", [False, True])
def test_dflash_load_fits_minimal_state_pool(full_isl):
    s = build(
        settings(host_pool_tokens=40 * SPAN, hot_pool_gib=0.8),
        max_num_seqs=1,
        reserve_full_isl=full_isl,
        speculative_tokens=7,
    )
    cfg = s.vllm_config
    cfg.kv_transfer_config = KVTransferConfig(
        kv_connector="MockKVConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"matched_tokens": 5 * SPAN, "is_async": True},
    )
    s.connector = HybridMockConnector(cfg, KVConnectorRole.SCHEDULER, s.kv_cache_config)
    # Detach the real connector's host allocator and value policy.
    pool = s.host_history_pool
    if pool is not None and pool.host_pages.reservation_ledger is not None:
        table = pool.host_pages
        table.reservation_ledger = None
        table.value_policy = None
    assert not s.kv_cache_manager.admission_ledger.plan.startup_problems()
    request = make_requests(1, 8 * SPAN, 1)[0]
    s.add_request(request)
    for _ in range(128):
        output = s.schedule()
        complete(s, output, received={request.request_id})
        if request.is_finished():
            break
    assert request.is_finished()
    check_drained(s)


@pytest.mark.parametrize("dedup", [True, False], ids=["half-rows", "full-rows"])
def test_dflash_async_receive_reserves_both_main_batches(tmp_path, monkeypatch, dedup):
    config = make_config(dcp=1, max_model_len=3 * SPAN, speculative_tokens=7)
    config.model_config.model_arch_config = replace(
        config.model_config.model_arch_config, total_num_kv_heads=2
    )
    config.model_config.original_max_model_len = 3 * SPAN
    config.kernel_config.long_context_kv = LongContextKVConfig(
        enabled=True, host_kv_dedup_replicas=dedup, host_pool_tokens=100 * SPAN
    )
    config.speculative_config.method = "dflash"
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="OffloadingConnector", kv_role="kv_both"
    )
    specs = {
        name: replace(spec, block_size=SPAN)
        if type(spec) is FullAttentionSpec
        else spec
        for name, spec in production_specs().items()
    }
    (worker,) = get_kv_cache_configs(config, [specs], [3 << 30])
    s = make_scheduler(config, worker)
    connector = s.connector.connector_scheduler
    manager = connector.unified
    table = manager.table
    assert table.half_rows == dedup

    (request,) = make_requests(1, SPAN + 1, 1)
    s.add_request(request)
    status = connector._req_status[request.request_id]
    status.update_offload_keys()
    boundary = request.block_hashes[SPAN // 16 - 1]
    main = make_offload_key(boundary, manager.main_group)
    components = []
    for group, kind in manager.kind_by_group.items():
        if kind == PageKind.STATE:
            components.append(make_offload_key(boundary, group))
        elif kind == PageKind.DRAFT:
            width = connector._group_config_by_idx[group].offloaded_block_size
            components.extend(status.group_states[group].offload_keys[: SPAN // width])
    build = manager.begin_boundary("prior", boundary, components)
    assert build is not None
    store(manager, components, req="prior")
    publish(table, main)
    assert manager.units.register(VariantOffer(build.uid, build.gen, boundary, (main,)))

    # Both cached continuations share the prefix and its already pinned components.
    # Writing either continuation to SSD can pin one of the two remaining pages.
    for token in (11, 12):
        sibling = Request(
            request_id=f"sibling{token}",
            prompt_token_ids=request.prompt_token_ids[:SPAN] + [token] * SPAN,
            sampling_params=request.sampling_params,
            pooling_params=None,
            block_hasher=get_request_block_hasher(16, sha256),
        )
        end = sibling.block_hashes[-1]
        tail = make_offload_key(end, manager.main_group)
        publish(table, tail)
        assert manager.units.register(
            VariantOffer(build.uid, build.gen, end, (main, tail))
        )
    for key in components:
        table.pin(table.lookup(key), 901)
    while table.num_free():
        page = table.reserve(writeback=False)
        table.start_io(page, 902)

    assert s.connector.get_num_new_matched_tokens(request, 0) == (1_664, True)
    assert s.num_lookahead_tokens == 8
    assert table.available() == 2 and table.num_free() == 0

    backing = memoryview(bytearray(len(table.pages) * ROW)).cast(
        "B", shape=[len(table.pages), ROW]
    )
    spec, opts = options(tmp_path, write_delay_s=300)
    ssd = HostPageSsd(table, backing, spec, LAYOUT, opts)
    manager.attach_ssd(ssd)
    # Keep writeback leases live until after the scheduler has allocated both batches.
    monkeypatch.setattr(ssd.unit_store, "advance_writes", lambda: None)
    try:
        s.schedule()
        assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert len(s.host_history_pool.bindings) == 2
        assert ssd.unit_store.events["write_no_headroom"] > 0
        assert not ssd.unit_store.writes
    finally:
        ssd.close()


def check_drained(s):
    for pool in s.kv_cache_manager.coordinator.block_pools:
        assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1
    ledger = s.kv_cache_manager.admission_ledger
    if ledger is not None:
        assert ledger.in_use == [0, 0, 0]
        assert ledger.hot_used == 0
        assert not ledger._hot
    assert not s._inflight_prefills
    assert not s.finished_recving_kv_req_ids


@pytest.mark.parametrize("full_isl", [False, True])
@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("max_tokens", [1, 2])
def test_dflash_idle_peer_reserves_only_executable_successor(
    full_isl, async_scheduling, max_tokens
):
    """A. Pair cold/async paths with the same real ten-page host plan.

    A 3,320-token idle peer holds two pages. The target's 13,304-token
    prefill plus seven lookahead slots fits the remaining eight pages.
    With one output token it ends at prefill; with two, a speculative
    successor can execute and its ninth page must still be protected.
    """
    for matched in (0, 5 * SPAN) if max_tokens == 1 else (5 * SPAN,):
        s = scheduler(
            enabled=True,
            full_isl=full_isl,
            async_scheduling=async_scheduling,
            matched=matched,
            speculative_tokens=7,
        )
        ledger = s.kv_cache_manager.admission_ledger
        assert ledger.capacity[HOST] == 10
        assert not ledger.plan.startup_problems()
        peer = make_requests(1, 2 * SPAN - 8, 1, tag="idle")[0]
        peer.resumable = True
        # Use a different prefix so local caching cannot hide the async hit.
        target = make_requests(2, 8 * SPAN - 8, max_tokens, tag="target")[1]

        def get_matched(req, _, target=target, matched=matched):
            return (matched, matched > 0) if req is target else (0, False)

        s.connector.get_num_new_matched_tokens = get_matched
        s.add_request(peer)
        for _ in range(128):
            output = s.schedule()
            complete(s, output)
            if peer.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
                break
        assert peer.status == RequestStatus.WAITING_FOR_STREAMING_REQ
        assert ledger.in_use[HOST] == 2
        peer_blocks = s.kv_cache_manager.get_block_ids(peer.request_id)
        s.add_request(target)
        saw_load = False
        for _ in range(128):
            output = s.schedule()
            saw_load |= target.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            complete(s, output, received={target.request_id})
            assert ledger.in_use == recount(s)
            assert ledger.hot_used <= ledger.plan.hot_pool_groups
            assert peer.status == RequestStatus.WAITING_FOR_STREAMING_REQ
            if not (matched and max_tokens > 1):
                assert peer.num_preemptions == 0
                assert s.kv_cache_manager.get_block_ids(peer.request_id) == peer_blocks
            if target.is_finished():
                break
        if matched and max_tokens > 1:
            # A real possible spec step still needs nine pages, and no running
            # work can release the idle peer's two pages: the extended load regression
            # wait
            # exit  recomputes the idle session once, and the
            # target finishes instead of waiting forever.
            assert target.status == RequestStatus.FINISHED_LENGTH_CAPPED
            assert peer.num_preemptions == 1
            assert ledger.blocked[HOST] > 0
        else:
            assert target.status == RequestStatus.FINISHED_LENGTH_CAPPED
            assert saw_load == bool(matched)
            assert ledger.in_use[HOST] == 2
        s.finish_requests(peer.request_id, RequestStatus.FINISHED_ABORTED)
        for _ in range(128):
            if target.is_finished():
                break
            output = s.schedule()
            complete(s, output, received={target.request_id})
        assert target.status == RequestStatus.FINISHED_LENGTH_CAPPED
        check_drained(s)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("full_isl", [False, True])
def test_async_load_preserves_inflight_chunked_prefill(enabled, full_isl):
    s = scheduler(enabled=enabled, full_isl=full_isl)
    s.scheduler_config.long_prefill_token_threshold = SPAN
    requests = make_requests(2, 8 * SPAN, 1)
    s.connector.get_num_new_matched_tokens = lambda req, _: (
        (0, False) if req is requests[0] else (5 * SPAN, True)
    )
    for req in requests:
        s.add_request(req)
    for _ in range(128):
        output = s.schedule()
        if enabled and not requests[0].is_finished():
            assert requests[1].status == RequestStatus.WAITING
        complete(s, output, received={requests[1].request_id})
        if all(r.is_finished() for r in requests):
            break
    assert all(r.is_finished() for r in requests)
    assert requests[0].num_preemptions == 0
    check_drained(s)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("full_isl", [False, True])
@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("matched", [5 * SPAN, 8 * SPAN])
@pytest.mark.parametrize("speculative_tokens", [0, 7])
def test_two_loads_keep_progress(
    enabled, full_isl, async_scheduling, matched, speculative_tokens
):
    """The review's two-load counterexample over 512 waves with caches cleared.

    Unlike a fixed number of idle schedule calls, every wave must finish.
    Completion order alternates and caching cannot hide a later wave's load.
    """
    s = scheduler(
        enabled=enabled,
        full_isl=full_isl,
        async_scheduling=async_scheduling,
        matched=matched,
        speculative_tokens=speculative_tokens,
    )
    for wave in range(512):
        assert s.kv_cache_manager.reset_prefix_cache()
        requests = make_requests(2, 8 * SPAN, 1, tag=f"wave{wave}-")
        for req in requests:
            s.add_request(req)
        active_steps = 0
        for tick in range(128):
            output = s.schedule()
            active_steps += bool(output.num_scheduled_tokens)
            parked = [
                r.request_id
                for r in requests
                if r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
                and r.request_id not in s.finished_recving_kv_req_ids
            ]
            # Delay one completion while permitting reversed completion order.
            received = parked[wave % len(parked) :: 2] if parked else []
            if tick % 3 == 2:
                received = parked
            complete(s, output, received=received)
            ledger = s.kv_cache_manager.admission_ledger
            if ledger is not None:
                assert ledger.in_use == recount(s)
                assert ledger.hot_used <= ledger.plan.hot_pool_groups
            if all(r.is_finished() for r in requests):
                break
        assert all(r.status == RequestStatus.FINISHED_LENGTH_CAPPED for r in requests)
        assert active_steps >= 2
        check_drained(s)


@pytest.mark.parametrize("action", ["cancel", "fail"])
def test_parked_load_releases_domain_and_hot_reservations(action):
    s = scheduler(enabled=True, full_isl=False)
    requests = make_requests(2, 8 * SPAN, 1)
    for req in requests:
        s.add_request(req)
    output = s.schedule()
    assert requests[0].status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert requests[1].status == RequestStatus.WAITING
    if action == "cancel":
        s.finish_requests(requests[0].request_id, RequestStatus.FINISHED_ABORTED)
    else:
        requests[0].num_computed_tokens = 0
        s.failed_recving_kv_req_ids.add(requests[0].request_id)
        s.connector.get_num_new_matched_tokens = lambda req, _: (0, False)
    complete(s, output, received={requests[0].request_id})
    for _ in range(128):
        output = s.schedule()
        complete(s, output, received={r.request_id for r in requests})
        if all(r.is_finished() for r in requests):
            break
    assert all(r.is_finished() for r in requests)
    check_drained(s)
