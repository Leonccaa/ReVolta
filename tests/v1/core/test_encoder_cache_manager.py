# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.v1.core.encoder_cache_manager import (
    EncoderCacheManager,
    EncoderDecoderCacheManager,
    compute_mm_encoder_budget,
)

pytestmark = pytest.mark.cpu_test


# ------------------ Mock Classes ------------------ #
class MockRequest:
    def __init__(self, request_id, mm_hashes, token_counts):
        self.request_id = request_id
        self._token_counts = token_counts
        self.mm_features = []
        for i, mm_hash in enumerate(mm_hashes):
            feature = MultiModalFeatureSpec(
                data=None,
                modality="image",
                identifier=mm_hash,
                mm_position=PlaceholderRange(offset=0, length=self._token_counts[i]),
            )
            self.mm_features.append(feature)

    def get_num_encoder_embeds(self, input_id: int) -> int:
        return self._token_counts[input_id]


# ------------------ Unit Tests ------------------ #
def test_basic_allocate_and_reuse():
    cache = EncoderCacheManager(cache_size=10)
    req = MockRequest("r1", ["imgA"], [4])

    assert not cache.check_and_update_cache(req, 0)
    assert cache.can_allocate(req, 0, int(1e9), 0)

    cache.allocate(req, 0)

    assert cache.check_and_update_cache(req, 0)
    assert "r1" in cache.cached["imgA"]
    assert cache.num_free_slots == 6

    # Free twice to bring refcount to 0.
    cache.free_encoder_input(req, 0)
    cache.free_encoder_input(req, 0)

    assert not cache.cached["imgA"]
    assert cache.get_cached_num_encoder_embeds(req, 0) == 4
    assert "imgA" in cache.freeable
    assert cache.num_freeable_slots == 10
    assert cache.num_free_slots == 6


def test_freeing_decreases_refcount_and_moves_to_freeable():
    manager = EncoderCacheManager(cache_size=10)
    req = MockRequest("req2", ["img3"], [5])

    assert manager.can_allocate(req, 0, int(1e9), 0)
    manager.allocate(req, 0)

    assert len(manager.cached["img3"]) == 1

    manager.free_encoder_input(req, 0)

    assert not manager.cached["img3"]
    assert "img3" in manager.freeable
    assert manager.num_freeable_slots == 10


def test_free_request_frees_all_inputs():
    manager = EncoderCacheManager(cache_size=10)
    req = MockRequest("req3", ["a", "b"], [2, 3])

    assert manager.can_allocate(req, 0, int(1e9), 0)
    manager.allocate(req, 0)

    assert manager.can_allocate(req, 1, int(1e9), 0)
    manager.allocate(req, 1)

    assert len(manager.cached["a"]) == 1
    assert len(manager.cached["b"]) == 1

    manager.free(req)

    assert not manager.cached["a"]
    assert not manager.cached["b"]
    assert "a" in manager.freeable
    assert "b" in manager.freeable
    assert manager.num_freeable_slots == 10


def test_eviction_when_cache_is_full():
    manager = EncoderCacheManager(cache_size=10)

    req1 = MockRequest("req1", ["x"], [6])
    req2 = MockRequest("req2", ["y"], [5])

    assert manager.can_allocate(req1, 0, int(1e9), 0)
    manager.allocate(req1, 0)
    manager.free_encoder_input(req1, 0)

    assert manager.can_allocate(req2, 0, int(1e9), 0)
    manager.allocate(req2, 0)

    # 'x' should have been evicted.
    assert "x" not in manager.cached
    assert manager.get_cached_num_encoder_embeds(req1, 0) is None
    assert "x" in manager.get_freed_mm_hashes()


def test_handover_evicts_freeable_entries_then_exceeds_capacity():
    """An output the prefill lane encoded for the main path is registered
    whatever the space: freeable entries make room first."""
    manager = EncoderCacheManager(cache_size=10)
    old = MockRequest("old", ["x", "y"], [3, 3])
    for input_id in (0, 1):
        assert manager.can_allocate(old, input_id, int(1e9), 0)
        manager.allocate(old, input_id)
    manager.free_encoder_input(old, 0)

    lane = MockRequest("lane", ["z"], [12])
    manager.take_handover(lane, 0)

    assert manager.cached["z"] == {"lane"}
    assert manager.get_freed_mm_hashes() == ["x"]
    assert manager.num_free_slots == 10 - 3 - 12
    # Freed once computed; the next allocation evicts it.
    manager.free_encoder_input(lane, 0)
    assert "z" in manager.freeable
    assert manager.can_allocate(MockRequest("next", ["w"], [4]), 0, int(1e9), 0)
    assert "z" in manager.get_freed_mm_hashes()


def test_handover_of_a_cached_output_adds_a_reference():
    manager = EncoderCacheManager(cache_size=10)
    first = MockRequest("first", ["x"], [4])
    manager.allocate(first, 0)
    lane = MockRequest("lane", ["x"], [4])
    manager.take_handover(lane, 0)
    assert manager.cached["x"] == {"first", "lane"}
    assert manager.num_free_slots == 6


def test_get_cached_input_ids():
    manager = EncoderCacheManager(cache_size=10)
    req = MockRequest("reqX", ["m", "n", "o"], [2, 4, 3])

    assert manager.can_allocate(req, 0, int(1e9), 0)
    manager.allocate(req, 0)

    assert manager.can_allocate(req, 2, int(1e9), 0)
    manager.allocate(req, 2)

    cached_ids = manager.get_cached_input_ids(req)
    assert cached_ids == {0, 2}


def test_has_cache_restores_from_freeable():
    manager = EncoderCacheManager(cache_size=10)
    req = MockRequest("reqY", ["imgZ"], [4])

    assert manager.can_allocate(req, 0, int(1e9), 0)
    manager.allocate(req, 0)

    manager.free_encoder_input(req, 0)

    # Should restore from freeable.
    assert manager.check_and_update_cache(req, 0)
    assert len(manager.cached["imgZ"]) == 1
    assert "imgZ" not in manager.freeable
    assert manager.num_freeable_slots == 6


def test_get_freed_mm_hashes_clears_freed_list():
    manager = EncoderCacheManager(cache_size=10)
    req1 = MockRequest("reqA", ["a"], [5])
    req2 = MockRequest("reqB", ["b"], [6])

    assert manager.can_allocate(req1, 0, int(1e9), 0)
    manager.allocate(req1, 0)
    manager.free_encoder_input(req1, 0)

    # Should trigger eviction of 'a'.
    assert manager.can_allocate(req2, 0, int(1e9), 0)
    manager.allocate(req2, 0)

    freed = manager.get_freed_mm_hashes()
    assert "a" in freed
    assert manager.get_freed_mm_hashes() == []


def test_reallocated_hash_is_not_reported_as_freed():
    manager = EncoderCacheManager(cache_size=8)
    req_a = MockRequest("reqA", ["a"], [4])
    req_b = MockRequest("reqB", ["b"], [4])
    req_c = MockRequest("reqC", ["c"], [4])

    manager.allocate(req_a, 0)
    manager.allocate(req_b, 0)
    manager.free(req_a)
    manager.free(req_b)

    assert manager.can_allocate(req_c, 0, int(1e9), 0)
    manager.allocate(req_c, 0)
    assert manager.can_allocate(req_a, 0, int(1e9), 0)
    manager.allocate(req_a, 0)

    assert manager.get_freed_mm_hashes() == ["b"]


def test_schedule_request_multi_images_respect_space_limit():
    manager = EncoderCacheManager(cache_size=10)
    req = MockRequest("reqA", ["a", "b"], [5, 6])
    compute_budget = 100

    num_tokens_to_schedule = 0
    assert manager.can_allocate(req, 0, compute_budget, num_tokens_to_schedule)
    num_tokens_to_schedule += req.get_num_encoder_embeds(0)
    compute_budget -= req.get_num_encoder_embeds(0)

    assert not manager.can_allocate(req, 1, compute_budget, num_tokens_to_schedule)


def test_schedule_request_multi_images_respect_compute_limit():
    manager = EncoderCacheManager(cache_size=100)
    req = MockRequest("reqA", ["a", "b"], [5, 6])
    compute_budget = 10
    num_tokens_to_schedule = 0
    assert manager.can_allocate(req, 0, compute_budget, num_tokens_to_schedule)
    num_tokens_to_schedule += req.get_num_encoder_embeds(0)
    compute_budget -= req.get_num_encoder_embeds(0)

    assert not manager.can_allocate(req, 1, compute_budget, num_tokens_to_schedule)


def test_encoder_cache_with_is_embed_mask():
    class MockRequestWithMask(MockRequest):
        def get_num_encoder_embeds(self, input_id: int) -> int:
            return self.mm_features[input_id].mm_position.get_num_embeds()

    is_embed = torch.zeros(100, dtype=torch.bool)
    is_embed[torch.tensor([5, 15, 25, 35, 45, 55, 65, 75])] = True

    request = MockRequestWithMask("r1", ["img1"], [100])
    request.mm_features[0] = MultiModalFeatureSpec(
        data=None,
        modality="image",
        identifier="img1",
        mm_position=PlaceholderRange(offset=0, length=100, is_embed=is_embed),
    )

    manager = EncoderCacheManager(cache_size=100)
    manager.allocate(request, 0)

    assert manager.num_free_slots == 92
    assert "img1" in manager.cached

    old_size = 100
    new_size = request.mm_features[0].mm_position.get_num_embeds()
    assert new_size == 8
    savings_ratio = old_size / new_size
    assert savings_ratio == 12.5


def test_encoder_cache_mask_based_retrieval():
    class MockRequestWithMask(MockRequest):
        def get_num_encoder_embeds(self, input_id: int) -> int:
            return self.mm_features[input_id].mm_position.get_num_embeds()

    is_embed = torch.tensor(
        [False, False, True, True, False, True, True, True, False, False]
    )

    request = MockRequestWithMask("r1", ["img1"], [10])
    request.mm_features[0] = MultiModalFeatureSpec(
        data=None,
        modality="image",
        identifier="img1",
        mm_position=PlaceholderRange(offset=0, length=10, is_embed=is_embed),
    )

    manager = EncoderCacheManager(cache_size=50)
    manager.allocate(request, 0)

    assert request.mm_features[0].mm_position.get_num_embeds() == 5

    start_idx = 2
    end_idx = 8
    num_embeds_before = is_embed[:start_idx].sum().item()
    num_embeds_in_range = is_embed[start_idx:end_idx].sum().item()

    assert num_embeds_before == 0
    assert num_embeds_in_range == 5

    start_idx = 0
    end_idx = 5
    num_embeds_before = is_embed[:start_idx].sum().item() if start_idx > 0 else 0
    num_embeds_in_range = is_embed[start_idx:end_idx].sum().item()

    assert num_embeds_before == 0
    assert num_embeds_in_range == 2


def test_reset_clears_all_state():
    """Test that reset() clears all cached entries and restores capacity."""
    manager = EncoderCacheManager(cache_size=20)

    req1 = MockRequest("req1", ["img1", "img2"], [5, 3])
    req2 = MockRequest("req2", ["img3"], [4])

    manager.allocate(req1, 0)
    manager.allocate(req1, 1)
    manager.allocate(req2, 0)
    manager.free_encoder_input(req1, 0)

    req3 = MockRequest("req3", ["img4"], [10])
    manager.free_encoder_input(req1, 1)
    manager.free_encoder_input(req2, 0)
    manager.can_allocate(req3, 0, int(1e9), 0)
    manager.allocate(req3, 0)

    assert len(manager.cached) > 0
    assert manager.num_free_slots < 20

    manager.reset()

    assert len(manager.cached) == 0
    assert manager.get_cached_num_encoder_embeds(req3, 0) is None
    assert len(manager.freeable) == 0
    assert len(manager.freed) == 0
    assert manager.num_free_slots == 20
    assert manager.num_freeable_slots == 20


def test_reset_allows_fresh_allocations():
    manager = EncoderCacheManager(cache_size=10)

    req1 = MockRequest("req1", ["img1"], [10])
    manager.allocate(req1, 0)
    assert manager.num_free_slots == 0

    manager.reset()

    req2 = MockRequest("req2", ["img2"], [8])
    assert manager.can_allocate(req2, 0, int(1e9), 0)
    manager.allocate(req2, 0)

    assert manager.num_free_slots == 2
    assert "img2" in manager.cached
    assert "img1" not in manager.cached


def test_encoder_decoder_cache_manager_reset():
    manager = EncoderDecoderCacheManager(cache_size=20)

    req1 = MockRequest("req1", ["img1"], [5])
    req2 = MockRequest("req2", ["img2"], [3])

    manager.allocate(req1, 0)
    manager.allocate(req2, 0)
    manager.free(req1)
    manager.get_freed_mm_hashes()

    assert manager.num_free_slots < 20

    manager.reset()

    assert len(manager.allocated) == 0
    assert len(manager.to_free) == 0
    assert manager.num_free_slots == 20


def test_encoder_decoder_cache_manager_reset_allows_fresh_allocations():
    manager = EncoderDecoderCacheManager(cache_size=10)

    req1 = MockRequest("req1", ["img1"], [10])
    manager.allocate(req1, 0)
    assert manager.num_free_slots == 0

    manager.reset()

    req2 = MockRequest("req2", ["img2"], [8])
    assert manager.can_allocate(req2, 0, int(1e9), 0)
    manager.allocate(req2, 0)

    assert manager.num_free_slots == 2
    assert "img2" in manager.allocated


# ------------- Repeated items within one request (upstream #54284) ------------- #
class PositionedMockRequest(MockRequest):
    """MockRequest with placeholder offsets and a computed-token cursor."""

    def __init__(self, request_id, mm_hashes, offsets, token_counts):
        super().__init__(request_id, mm_hashes, token_counts)
        for feature, offset, length in zip(self.mm_features, offsets, token_counts):
            feature.mm_position = PlaceholderRange(offset=offset, length=length)
        self.num_computed_tokens = 0


def test_duplicate_mm_hash_stays_referenced_while_next_occurrence_runs():
    """`cached` holds one reference per request, not per occurrence, so
    freeing the first of two occurrences must not release the entry while
    the second one is still being computed."""
    manager = EncoderCacheManager(cache_size=20)
    req = PositionedMockRequest("r1", ["imgA", "imgA"], [0, 10], [4, 4])

    manager.allocate(req, 0)
    req.num_computed_tokens = 12  # first consumed, second half computed
    manager.free_encoder_input(req, 0)
    assert manager.cached["imgA"] == {"r1"}
    assert "imgA" not in manager.freeable
    assert manager.num_freeable_slots == 16

    assert manager.check_and_update_cache(req, 1)
    req.num_computed_tokens = 14  # both occurrences consumed
    manager.free_encoder_input(req, 0)
    manager.free_encoder_input(req, 1)
    assert not manager.cached["imgA"]
    assert manager.freeable["imgA"] == 4
    assert manager.num_freeable_slots == 20


def test_duplicate_mm_hash_is_not_evicted_before_last_use():
    """An item repeated within one request must not become reclaimable
    capacity while an occurrence is still being spliced in, or the encoder
    recomputes it."""
    manager = EncoderCacheManager(cache_size=8)
    req = PositionedMockRequest("r1", ["imgA", "imgA"], [0, 10], [4, 4])
    other = MockRequest("r2", ["imgB"], [8])

    manager.allocate(req, 0)
    req.num_computed_tokens = 10  # the second occurrence starts next
    manager.free_encoder_input(req, 0)

    assert not manager.can_allocate(other, 0, int(1e9), 0)
    assert manager.check_and_update_cache(req, 1)
    assert manager.get_freed_mm_hashes() == []


def test_duplicate_mm_hash_not_started_does_not_pin_the_entry():
    """The reference is not held across a gap: the request may need the space
    for a different item first (e.g. images A, C, A that do not all fit)."""
    manager = EncoderCacheManager(cache_size=8)
    req = PositionedMockRequest("r1", ["imgA", "imgC", "imgA"], [0, 6, 14], [4, 6, 4])

    manager.allocate(req, 0)
    req.num_computed_tokens = 4
    manager.free_encoder_input(req, 0)
    assert not manager.cached["imgA"]
    assert manager.can_allocate(req, 1, int(1e9), 0)
    assert manager.get_freed_mm_hashes() == ["imgA"]


def test_free_request_releases_duplicate_in_progress():
    """Finishing, aborting or preempting a request (`free`) releases its
    reference even while a repeated item is being computed."""
    manager = EncoderCacheManager(cache_size=20)
    req = PositionedMockRequest("r1", ["imgA", "imgB", "imgA"], [0, 6, 12], [4, 2, 4])

    manager.allocate(req, 0)
    manager.allocate(req, 1)
    req.num_computed_tokens = 13
    manager.free_encoder_input(req, 0)
    manager.free_encoder_input(req, 1)
    assert manager.cached["imgA"] == {"r1"}

    manager.free(req)
    assert not manager.cached["imgA"]
    assert not manager.cached["imgB"]
    assert manager.num_freeable_slots == 20
    manager.free(req)  # idempotent
    assert manager.num_freeable_slots == 20


# ------------------ encoder_cache_size configuration ------------------ #
def _scheduler_config(**kwargs):
    from vllm.config.scheduler import SchedulerConfig

    return SchedulerConfig(max_model_len=16384, is_encoder_decoder=False, **kwargs)


def test_encoder_cache_size_defaults_to_max_num_batched_tokens():
    config = _scheduler_config(max_num_batched_tokens=16384)
    assert config.encoder_cache_size == 16384

    compute_budget, cache_size = compute_mm_encoder_budget(config, {"image": 2048})
    assert (compute_budget, cache_size) == (16384, 16384)


def test_encoder_cache_size_is_independent_of_the_compute_budget():
    config = _scheduler_config(max_num_batched_tokens=16384, encoder_cache_size=65536)

    compute_budget, cache_size = compute_mm_encoder_budget(config, {"image": 2048})
    # The per-step compute budget must not move with the cache capacity.
    assert compute_budget == 16384
    assert cache_size == 65536


def test_encoder_cache_size_is_floored_to_the_largest_item():
    config = _scheduler_config(max_num_batched_tokens=16384, encoder_cache_size=100)

    _, cache_size = compute_mm_encoder_budget(config, {"image": 2048, "video": 512})
    # Otherwise a single item could never be admitted.
    assert cache_size == 2048


def test_encoder_cache_size_rejects_non_positive_values():
    with pytest.raises(ValueError):
        _scheduler_config(max_num_batched_tokens=16384, encoder_cache_size=0)


def test_capacity_decides_whether_reuse_survives_another_request():
    """One item's encoder output is reusable by a later request only while it fits."""
    req_a = MockRequest("r1", ["imgA"], [4])
    req_b = MockRequest("r2", ["imgB"], [4])
    req_a_again = MockRequest("r3", ["imgA"], [4])

    # Room for both items: imgA survives imgB and the third request reuses it.
    roomy = EncoderCacheManager(cache_size=8)
    for req in (req_a, req_b):
        assert roomy.can_allocate(req, 0, int(1e9), 0)
        roomy.allocate(req, 0)
        roomy.free_encoder_input(req, 0)
    assert roomy.check_and_update_cache(req_a_again, 0)

    # Room for one: admitting imgB evicts imgA, so the third request must re-encode.
    tight = EncoderCacheManager(cache_size=4)
    tight.allocate(req_a, 0)
    tight.free_encoder_input(req_a, 0)
    assert tight.can_allocate(req_b, 0, int(1e9), 0)
    tight.allocate(req_b, 0)
    tight.free_encoder_input(req_b, 0)
    assert not tight.check_and_update_cache(req_a_again, 0)
