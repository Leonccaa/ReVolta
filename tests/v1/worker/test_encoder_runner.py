# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.v1.worker.utils import reserve_encoder_cache_residency

pytestmark = pytest.mark.cpu_test


# ------------------ encoder cache residency profiling ------------------ #
def _dummy_outputs(num_items: int, tokens: int, hidden: int = 16):
    return [torch.zeros(tokens, hidden, dtype=torch.bfloat16) for _ in range(num_items)]


def test_residency_reservation_covers_the_cache_shortfall():
    """The dummy batch only covers the compute budget; the cache may hold more."""
    cache: dict[str, torch.Tensor] = {}
    outputs = _dummy_outputs(num_items=2, tokens=100)

    cache_bytes = reserve_encoder_cache_residency(cache, outputs, 1000)

    # 1000 tokens of capacity, 200 already resident in the dummy outputs.
    assert cache["tmp_residency"].shape == (800, 16)
    assert cache["tmp_residency"].dtype == torch.bfloat16
    assert cache_bytes == 1000 * 16 * 2


def test_residency_reservation_is_a_noop_when_the_batch_already_fills_the_cache():
    cache: dict[str, torch.Tensor] = {}
    outputs = _dummy_outputs(num_items=2, tokens=100)

    cache_bytes = reserve_encoder_cache_residency(cache, outputs, 200)

    assert cache == {}
    assert cache_bytes == 200 * 16 * 2


def test_residency_reservation_tolerates_no_dummy_outputs():
    cache: dict[str, torch.Tensor] = {}
    assert reserve_encoder_cache_residency(cache, [], 1000) == 0
    assert cache == {}
