# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A new streaming input replaces the last sampled token of the previous turn."""

import time

import pytest

from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.request import Request, RequestStatus

from .test_mm_prefix_cache_resume import OUTPUT_TOKEN, make_scheduler, run_until
from .test_scheduler_kv_capacity import SPAN
from .utils import EOS_TOKEN_ID

pytestmark = pytest.mark.cpu_test

# The prompt ends one token before the first 1632-token boundary, so the
# sampled token (OUTPUT_TOKEN) completes the last 8-token hash block.
PROMPT = list(range(SPAN - 1))
NEW_INPUT = [42] + [43] * (SPAN + 1)
SESSION_TOKENS = PROMPT + NEW_INPUT  # the sampled token is discarded
OLD_TOKENS = PROMPT + [OUTPUT_TOKEN] + NEW_INPUT[1:]


def make_request(
    request_id: str,
    prompt: list[int],
    hash_block_size: int | None,
    *,
    resumable: bool = False,
) -> Request:
    sampling_params = SamplingParams(max_tokens=1, ignore_eos=True)
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    return Request(
        request_id=request_id,
        prompt_token_ids=list(prompt),
        sampling_params=sampling_params,
        pooling_params=None,
        block_hasher=(
            None
            if hash_block_size is None
            else get_request_block_hasher(hash_block_size, sha256)
        ),
        resumable=resumable,
    )


def first_turn(scheduler, hash_block_size: int) -> Request:
    session = make_request("S", PROMPT, hash_block_size, resumable=True)
    scheduler.add_request(session)
    run_until(
        scheduler, lambda: session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    )
    assert list(session.all_token_ids) == PROMPT + [OUTPUT_TOKEN]
    # The sampled token completed the last hash block before the boundary.
    assert len(session.block_hashes) == SPAN // hash_block_size
    return session


@pytest.mark.parametrize("release_kv", [False, True])
def test_next_input_rehashes_block_of_discarded_token(release_kv):
    init_none_hash(sha256)
    scheduler, hash_block_size = make_scheduler()
    session = first_turn(scheduler, hash_block_size)
    if release_kv:
        # Idle-session reclamation: the next input recomputes all KV.
        scheduler._preempt_request(session, time.monotonic(), enqueue=False)
        assert session.num_computed_tokens == 0

    scheduler.add_request(make_request("S", NEW_INPUT, None, resumable=True))

    assert session.status == RequestStatus.WAITING
    assert list(session.all_token_ids) == SESSION_TOKENS
    fresh = make_request("fresh", SESSION_TOKENS, hash_block_size)
    assert session.block_hashes == fresh.block_hashes


def test_next_input_kv_is_cached_under_its_own_tokens():
    init_none_hash(sha256)
    scheduler, hash_block_size = make_scheduler()
    session = first_turn(scheduler, hash_block_size)

    # Second turn: the session computes the new input past the second
    # boundary (MTP drops one matched block, so a 1632-token hit needs two).
    scheduler.add_request(make_request("S", NEW_INPUT, None, resumable=True))
    run_until(
        scheduler, lambda: session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    )
    assert session.all_token_ids[: len(SESSION_TOKENS)] == SESSION_TOKENS
    assert session.num_computed_tokens >= 2 * SPAN

    lookup = scheduler.kv_cache_manager.get_computed_blocks
    _, stale_hit = lookup(make_request("old", OLD_TOKENS, hash_block_size))
    _, real_hit = lookup(make_request("new", SESSION_TOKENS, hash_block_size))
    assert (stale_hit, real_hit) == (0, SPAN)
