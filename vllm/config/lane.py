# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

from pydantic import Field

from vllm.config.utils import config
from vllm.v1.lane.jobs import MIN_LANE_CHUNK_TOKENS

# Used where neither the user nor the model profile sets a value.
_BUILTIN_DEFAULTS = {
    "min_prompt_tokens": 4096,
    "lane_sms": 48,
    "chunk_tokens": 2048,
    # None: max_num_batched_tokens.
    "chunk_tokens_full": None,
}


@config
class PrefillLaneConfig:
    """Configuration for the same-GPU prefill lane.

    The scheduler hands the prefill of a long prompt to a second model runner
    on a side thread of the same worker. It shares the model, the drafter and
    the KV cache with the main runner. Before each chunk the lane picks an SM
    tier from the main path's load: the whole GPU while the main path is
    idle, a subset of the SMs while it runs requests, so the decodes keep
    their full-GPU steps.
    """

    enabled: bool = False
    """Hand long prompts to the prefill lane."""

    min_prompt_tokens: int | None = Field(default=None, ge=MIN_LANE_CHUNK_TOKENS)
    """Smallest number of prompt tokens left to compute, after the prefix
    cache hit, for which a request takes the lane. None takes the model
    profile's value, else 4096."""

    lane_sms: int | None = Field(default=None, ge=1)
    """Streaming multiprocessors of the default restricted tier (see
    ``sm_tiers``). None takes the model profile's value, else 48."""

    sm_tiers: list[int] | None = None
    """SM counts of the restricted tiers, used while the main path runs
    requests; each is rounded to the device's partition granularity. With n
    requests on the main path the lane uses the n-th largest tier (the
    smallest once n exceeds the number of tiers). The full-GPU tier, used
    while the main path is idle, always exists. None takes the model
    profile's value, else ``[lane_sms]``."""

    chunk_tokens: int | None = Field(default=None, ge=MIN_LANE_CHUNK_TOKENS)
    """Largest number of tokens the lane runs in one forward on a restricted
    tier. None takes the model profile's value, else 2048."""

    chunk_tokens_full: int | None = Field(default=None, ge=MIN_LANE_CHUNK_TOKENS)
    """Largest number of tokens the lane runs in one forward on the full-GPU
    tier (at least ``chunk_tokens``); lane memory is reserved for it. None
    takes the model profile's value, else max_num_batched_tokens."""

    max_jobs: int = Field(default=1, ge=1)
    """Lane jobs in flight at the same time."""

    post_kv_reserve_mib: int = Field(default=1024, ge=0)
    """GPU memory set aside before the KV cache is sized, for what the lane
    needs only once the KV cache exists: its attention metadata builders and
    block tables, and the peak of a full forward with attention. If the lane
    needs more at startup, it is disabled on every rank and the log gives the
    measured amount to set here."""

    def resolve(self, profile_defaults: dict[str, Any]) -> None:
        """Fill the unset fields from the model profile, then the built-in
        defaults. Explicit values are kept."""
        for name, default in _BUILTIN_DEFAULTS.items():
            if getattr(self, name) is None:
                setattr(self, name, profile_defaults.get(name, default))
        if self.sm_tiers is None:
            self.sm_tiers = profile_defaults.get("sm_tiers", [self.lane_sms])
