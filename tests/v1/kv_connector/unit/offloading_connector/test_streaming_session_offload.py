# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A streaming session's next turn must reach the CPU tier under its own keys,
from its current GPU blocks.

The next input replaces the final sampled token of the previous turn. The core
rehashes the history from the retained length, and a session that kept its KV
is scheduled as a new request with its complete block table but no lookup.
"""

from types import SimpleNamespace

import pytest

from tests.v1.kv_connector.unit.offloading_connector.test_cpu_dependency_eviction import (  # noqa: E501
    make,
)
from tests.v1.kv_connector.unit.offloading_connector.test_cpu_draft_offload import (
    DRAFT,
    DRAFT_BLOCK,
    FULL,
    MAMBA,
    TARGET_BLOCK,
    _hashes,
    _output,
    _request,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    RequestOffloadState,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_offload.base import make_offload_key
from vllm.v1.request import Request, RequestStatus, StreamingUpdate

pytestmark = pytest.mark.cpu_test

OUTPUT_TOKEN = 11

# ---------------------------------------------------------------- key unit


@pytest.mark.parametrize("factor", [1, 4])
@pytest.mark.parametrize("kv", ["retained", "released", "kept_tokens"])
def test_snapshot_keys_follow_rewritten_history(factor, kv):
    """Keys derived between turns are dropped from the block holding the cut
    (retained history // offloaded block size); earlier keys are kept."""
    init_none_hash(sha256)
    hash_block = 16
    span = hash_block * factor
    # The sampled token completes the third offloaded block.
    prompt = list(range(3 * span - 1))
    new_input = [42] + [43] * (2 * span)

    def request(tokens, resumable=False):
        return Request(
            request_id="s",
            prompt_token_ids=list(tokens),
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
            block_hasher=get_request_block_hasher(hash_block, sha256),
            resumable=resumable,
        )

    def state_of(req):
        return RequestOffloadState(
            config=SimpleNamespace(
                num_kv_cache_groups=1,
                kv_group_configs=(
                    SimpleNamespace(group_idx=0, hash_block_size_factor=factor),
                ),
            ),
            req=req,
            req_context=SimpleNamespace(),
            offloading_context=None,
        )

    session = request(prompt, resumable=True)
    state = state_of(session)
    session.num_computed_tokens = len(prompt)
    session.append_output_token_ids(OUTPUT_TOKEN)
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    group = state.group_states[0]
    group.next_stored_block_idx = len(prompt) // span
    # A statistics / dependency snapshot while the session waits.
    state.update_offload_keys()
    snapshot = list(group.offload_keys)
    assert len(snapshot) == 3

    kept_tokens = None
    if kv == "released":
        session.num_computed_tokens = 0
    elif kv == "kept_tokens":
        session.num_computed_tokens = 0
        kept_tokens = len(prompt)
    core = SimpleNamespace(
        num_waiting_for_streaming_input=1,
        log_stats=False,
        use_eagle=False,
        kv_cache_manager=SimpleNamespace(hash_block_size=hash_block),
    )
    update = StreamingUpdate(
        None, new_input, 1, session.arrival_time, session.sampling_params
    )
    Scheduler._update_request_as_session(core, session, update, kept_tokens)

    state.update_offload_keys()
    fresh = state_of(request(prompt + new_input))
    fresh.update_offload_keys()
    assert group.offload_keys == fresh.group_states[0].offload_keys
    cut = len(prompt) // span
    assert group.offload_keys[:cut] == snapshot[:cut]
    assert snapshot[cut] not in group.offload_keys
    assert group.next_stored_block_idx == cut


# ---------------------------------------------- CPU tier end-to-end (DFlash)

HISTORY = 63  # the sampled token completes hash block 3 (target block 1)
TOTAL = 160
OLD3 = BlockHash(b"old3")
TRUE_HASHES = _hashes(HISTORY // DRAFT_BLOCK) + [
    BlockHash(f"n{i}".encode()) for i in range(HISTORY // DRAFT_BLOCK, 10)
]


def _ref_key(group_idx: int, block_idx: int):
    factor = (DRAFT_BLOCK if group_idx == DRAFT else TARGET_BLOCK) // DRAFT_BLOCK
    return make_offload_key(TRUE_HASHES[block_idx * factor + factor - 1], group_idx)


def _complete(scheduler, jobs):
    if jobs:
        scheduler.update_connector_output(
            SimpleNamespace(
                kv_connector_worker_meta=OffloadingWorkerMetadata(
                    completed_jobs={job_id: 1 for job_id in jobs}
                )
            )
        )


def _record_stores(meta, table, stored_from):
    """Check each store source against the current block table and record
    which logical block each CPU slot was written from."""
    for job in meta.store_jobs.values():
        src, dst = job.transfer_spec
        pos = 0
        for group_idx, size in enumerate(src.group_sizes):
            for k in range(size):
                block_idx = src.block_indices[group_idx] + k
                assert int(src.block_ids[pos]) == table[group_idx][block_idx], (
                    group_idx,
                    block_idx,
                )
                slot = int(dst.block_ids[pos])
                assert slot not in stored_from
                stored_from[slot] = (group_idx, block_idx)
                pos += 1
        assert pos == len(src.block_ids) == len(dst.block_ids)


def _step(scheduler, req, tokens, table, stored_from, *, new=False, boundary=None):
    meta = scheduler.build_connector_meta(
        _output(
            req,
            tokens,
            new=table if new else None,
            cached=not new,
            boundaries=() if boundary is None else (boundary,),
        )
    )
    _record_stores(meta, table, stored_from)
    _complete(scheduler, meta.store_jobs)
    req.num_computed_tokens += tokens


@pytest.mark.parametrize("snapshot", [None, "stats", "dependency"])
@pytest.mark.parametrize("kv", ["retained", "released"])
@pytest.mark.parametrize("mtp", [False, True], ids=["dflash", "mtp"])
def test_next_turn_store_sources_and_reload_slots(snapshot, kv, mtp):
    scheduler, (manager,) = make(eviction=False, stats=True, eagle=mtp)
    stored_from: dict[int, tuple[int, int]] = {}

    # Turn 1: HISTORY prompt tokens on GPU blocks 100.. / 300.., then one
    # sampled token that completes hash block 3.
    session = _request("s", HISTORY, hashes=list(TRUE_HASHES[:3]))
    session.resumable = True
    scheduler.on_new_request(session)
    assert scheduler.get_num_new_matched_tokens(session, 0)[0] == 0
    table1 = ([100, 101], [0, 0], [300, 301, 302, 303])
    _step(scheduler, session, HISTORY, table1, stored_from, new=True)
    session.num_tokens = HISTORY + 1
    session.block_hashes.append(OLD3)

    # Between turns other requests run: a residency sample (cpu.residency_stats)
    # or a dependency eviction derives keys for the waiting session.
    if snapshot == "stats":
        scheduler._residency_sampled_at = None
        assert scheduler.cpu_residency_snapshot() is not None
    elif snapshot == "dependency":
        assert _ref_key(FULL, 0) in scheduler._dependency_protected_keys()
    state = scheduler._req_status["s"]
    if snapshot is not None:
        assert state.group_states[FULL].offload_keys[1] == make_offload_key(OLD3, FULL)

    # Turn 2: the core rewrites the history from the retained length.
    del session.block_hashes[HISTORY // DRAFT_BLOCK :]
    session.block_hashes.extend(TRUE_HASHES[HISTORY // DRAFT_BLOCK :])
    session.num_tokens = session.num_prompt_tokens = TOTAL
    if kv == "retained":
        # Kept KV: scheduled as a new request with its complete table and no
        # lookup. Retained blocks keep their IDs.
        table2 = (
            [100, 101, 56, 52, 57, 58],
            [0, 0, 903, 904, 0, 0],
            [0, 301, 302, 303, 456, 457, 458, 459, 460, 461, 462],
        )
    else:
        # Idle reclamation freed the KV: the next input recomputes it all.
        session.num_computed_tokens = 0
        assert scheduler.get_num_new_matched_tokens(session, 0)[0] == 0
        table2 = (
            [200, 201, 202, 203, 204, 205],
            [0, 0, 903, 904, 0, 0],
            [400 + i for i in range(11)],
        )
    start = session.num_computed_tokens
    _step(scheduler, session, 96 - start, table2, stored_from, new=True, boundary=96)
    _step(scheduler, session, 32, table2, stored_from, boundary=128)
    _step(scheduler, session, 32, table2, stored_from)
    assert session.num_computed_tokens == TOTAL

    # Every CPU slot holds its logical block under that block's true key.
    for slot, (group_idx, block_idx) in stored_from.items():
        block = manager._policy.get(_ref_key(group_idx, block_idx))
        assert block is not None and block.block_id == slot
    for group_idx in (FULL, DRAFT):
        assert manager._policy.get(make_offload_key(OLD3, group_idx)) is None
    assert {b for g, b in stored_from.values() if g == FULL} == set(
        range(TOTAL // TARGET_BLOCK)
    )
    session.is_finished.return_value = True
    scheduler.request_finished(session)

    # A new request with the true history reloads exactly those slots.
    fresh = _request("fresh", TOTAL, hashes=list(TRUE_HASHES))
    scheduler.on_new_request(fresh)
    hit = scheduler.get_num_new_matched_tokens(fresh, 0)[0]
    assert hit == (96 if mtp else 128)
    window = hit // DRAFT_BLOCK - 3
    ids = (
        [700 + i for i in range(6)],
        [0] * 6,
        [0 if i < window else 800 + i for i in range(11)],
    )
    ids[MAMBA][hit // TARGET_BLOCK - 1] = 650
    null = KVCacheBlock(block_id=0, is_null=True)
    blocks = KVCacheBlocks(
        tuple(
            [null if bid == 0 else KVCacheBlock(block_id=bid) for bid in group]
            for group in ids
        )
    )
    scheduler.update_state_after_alloc(fresh, blocks, hit)
    fresh.num_computed_tokens = hit
    meta = scheduler.build_connector_meta(_output(fresh, 0, new=ids))
    (load,) = meta.load_jobs.values()
    src, dst = load.transfer_spec
    loaded = []
    pos = 0
    for group_idx, size in enumerate(dst.group_sizes):
        for k in range(size):
            block_idx = dst.block_indices[group_idx] + k
            assert int(dst.block_ids[pos]) == ids[group_idx][block_idx]
            assert stored_from[int(src.block_ids[pos])] == (group_idx, block_idx)
            loaded.append((group_idx, block_idx))
            pos += 1
    assert pos == len(src.block_ids)
    assert (FULL, 1) in loaded  # the block that held the replaced token


# ------------------------------------------------- unified Host KV preview


def test_unified_preview_replaces_mirror_with_new_request_table():
    """The Host KV source preview must read the complete table of a new
    request, not the previous turn's mirror followed by it."""
    from tests.v1.core.long_context_kv_utils import SPAN
    from tests.v1.kv_connector.unit.offloading_connector.test_host_receive_txn import (  # noqa: E501
        setup_receive,
    )
    from tests.v1.kv_offload.test_unified_units import publish
    from vllm.v1.core.sched.output import CachedRequestData
    from vllm.v1.kv_offload.unified.manager import UnifiedStoreManager

    scheduler, connector, request, _ = setup_receive(speculative_tokens=1)
    m = UnifiedStoreManager(
        SimpleNamespace(
            kv_cache_config=connector.kv_cache_config,
            extra_config={},
            cpu_page_size_per_worker=16,
        )
    )
    m.attach(scheduler.host_history_pool)
    connector.manager = connector.unified = m
    boundary = request.shared_prefix_boundary = 4 * SPAN
    status = connector._req_status[request.request_id]
    status.update_offload_keys()
    drafts = []
    for group in connector.config.kv_group_configs:
        end = boundary // group.offloaded_block_size
        keys = status.group_states[group.group_idx].offload_keys
        if group.requires_exact_boundary_source:
            publish(m.table, keys[end - 1], m.kind(keys[end - 1]))
        elif group.draft_window_tokens is not None:
            window = group.sliding_window_size_in_blocks
            for i in range(max(0, end - window), end):
                drafts.append((group, i))
                if i < end - 1:
                    publish(m.table, keys[i], m.kind(keys[i]))
    # The last draft block is not resident: only this step's table can be
    # its source. The previous turn's mirror did not hold it.
    group, index = drafts[-1]
    size = (index + 1) * connector.config.block_size_factor
    status.group_states[group.group_idx].block_ids[:] = [0] * size
    groups: list[list[int]] = [[] for _ in status.group_states]
    groups[group.group_idx] = [123] * size
    out = SimpleNamespace(
        num_scheduled_tokens={request.request_id: boundary},
        scheduled_new_reqs=[
            SimpleNamespace(req_id=request.request_id, block_ids=tuple(groups))
        ],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
    )
    connector._prepare_unified_boundaries(out)
    assert m.units.units
    assert not m.events["junction_host_b_unavailable"]
