# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""An SSD reservation during the external lookup must not reclaim the host
pages of the candidate's own local hits."""

from tests.v1.kv_offload.junction_utils import (
    SPAN,
    build,
    decode_step,
    host_settings,
    new_request,
)


def test_external_lookup_reclaim_keeps_local_hit_bindings():
    scheduler = build(host_settings(host_pool_tokens=64 * SPAN), with_connector=True)
    parent = new_request("parent", [11] * (2 * SPAN + 17), 1)
    scheduler.add_request(parent)
    for _ in range(SPAN):
        decode_step(scheduler)
        if parent.is_finished():
            break
    assert parent.is_finished()
    for _ in range(4):  # retire the parent's last accesses
        decode_step(scheduler)
    pool = scheduler.host_history_pool
    manager = scheduler.kv_cache_manager
    connector = scheduler.connector
    local_lookup = manager.get_computed_blocks
    lookup = connector.get_num_new_matched_tokens
    hits: list[int] = []
    unbound: list[int] = []

    def recording_local_lookup(request):
        blocks, num_hit = local_lookup(request)
        if request.request_id == "retry":
            hits[:] = [b.block_id for b in blocks.blocks[pool.host_group_id]]
        return blocks, num_hit

    def reclaiming_lookup(request, num_computed_tokens):
        # What a failed SSD reservation leaves behind: every retired cached
        # binding it was allowed to take is gone.
        while pool._reclaim_cached_page():
            pass
        if request.request_id == "retry":
            unbound[:] = [hid for hid in hits if hid not in pool.bindings]
        return lookup(request, num_computed_tokens)

    manager.get_computed_blocks = recording_local_lookup
    connector.get_num_new_matched_tokens = reclaiming_lookup
    retry = new_request("retry", parent.prompt_token_ids, 1)
    scheduler.add_request(retry)
    decode_step(scheduler)
    assert hits, "the retry must have local host hits"
    assert unbound == [], f"local hit pages {unbound} were reclaimed"
    for _ in range(100):
        if retry.is_finished():
            break
        decode_step(scheduler)
    assert retry.is_finished()
