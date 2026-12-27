# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
from dataclasses import dataclass, field

import numpy as np
import prometheus_client

from vllm.config import SpeculativeConfig
from vllm.logger import init_logger
from vllm.sampling_params import SamplingParams
from vllm.v1.metrics.utils import create_metric_per_engine

logger = init_logger(__name__)


def has_hard_token_mask(
    sampling_params: SamplingParams | None, num_output_tokens: int
) -> bool:
    """Whether sampling params hard-mask target tokens right now.

    The draft path (MTP / DFlash2 argmax over the draft logits) never sees
    the target-side masks, so bad words, an allowed-token allowlist, or an
    unmet min_tokens (EOS/stop still masked) make rejection of a masked
    draft token certain. Penalties only lower acceptance probability and
    are not counted here. Evaluated per verification round from the
    request's current sampling params and its output length so far.
    """
    if sampling_params is None:
        return False
    if sampling_params.bad_words_token_ids or sampling_params.allowed_token_ids:
        return True
    return sampling_params.min_tokens > num_output_tokens


@dataclass
class SpecDecodingStats:
    """Per-step iteration decoding stats from scheduler.

    Each scheduler step, statistics on spec decoding performance are
    aggregated across requests by the scheduler and returned to the
    frontend in EngineCoreOutputs->SchedulerStats.
    """

    num_spec_tokens: int
    num_drafts: int = 0
    num_draft_tokens: int = 0
    # Like vLLM, count verification for live request rounds, including padding.
    # Discarded async results are not a measure of device utilization.
    num_verified_tokens: int = 0
    num_accepted_tokens: int = 0
    num_accepted_tokens_per_pos: list[int] = field(default_factory=list)
    num_draft_tokens_per_pos: list[int] = field(default_factory=list)
    num_verified_tokens_per_pos: list[int] = field(default_factory=list)
    # Rejected positions whose stable FP32 residual max(p - q, 0) was empty
    # and were redrawn from a fallback tier.
    num_rejection_fallbacks: int = 0
    # Subset of the token totals above, for verification rounds whose
    # sampling params hard-mask target tokens (see has_hard_token_mask).
    num_hard_constrained_draft_tokens: int = 0
    num_hard_constrained_accepted_tokens: int = 0

    @classmethod
    def new(cls, num_spec_tokens: int) -> "SpecDecodingStats":
        return cls(
            num_spec_tokens=num_spec_tokens,
            num_accepted_tokens_per_pos=[0] * num_spec_tokens,
            num_draft_tokens_per_pos=[0] * num_spec_tokens,
            num_verified_tokens_per_pos=[0] * num_spec_tokens,
        )

    def observe_draft(
        self,
        num_draft_tokens: int,
        num_accepted_tokens: int,
        hard_constrained: bool = False,
        *,
        num_verified_tokens: int | None = None,
    ):
        if num_verified_tokens is None:
            num_verified_tokens = num_draft_tokens
        self.num_drafts += 1
        self.num_verified_tokens += num_verified_tokens
        for i in range(num_verified_tokens):
            self.num_verified_tokens_per_pos[i] += 1
        for i in range(num_draft_tokens):
            self.num_draft_tokens_per_pos[i] += 1
        self.num_draft_tokens += num_draft_tokens
        self.num_accepted_tokens += num_accepted_tokens
        if hard_constrained:
            self.num_hard_constrained_draft_tokens += num_draft_tokens
            self.num_hard_constrained_accepted_tokens += num_accepted_tokens
        assert num_accepted_tokens <= self.num_spec_tokens
        for i in range(num_accepted_tokens):
            self.num_accepted_tokens_per_pos[i] += 1


class SpecDecodingLogging:
    """Aggregate and log spec decoding metrics.

    LoggingStatLogger aggregates per-iteration metrics over a set
    time interval using observe() and then logs them using log()
    before resetting to zero.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.num_drafts: list[int] = []
        self.num_draft_tokens: list[int] = []
        self.num_accepted_tokens: list[int] = []
        self.accepted_tokens_per_pos_lists: list[list[int]] = []
        self.last_log_time = time.monotonic()

    def observe(self, spec_decoding_stats: SpecDecodingStats):
        self.num_drafts.append(spec_decoding_stats.num_drafts)
        self.num_draft_tokens.append(spec_decoding_stats.num_draft_tokens)
        self.num_accepted_tokens.append(spec_decoding_stats.num_accepted_tokens)
        self.accepted_tokens_per_pos_lists.append(
            spec_decoding_stats.num_accepted_tokens_per_pos
        )

    def log(self, log_fn=logger.info):
        if not self.num_drafts:
            return
        num_drafts = np.sum(self.num_drafts)
        num_draft_tokens = np.sum(self.num_draft_tokens)
        num_accepted_tokens = np.sum(self.num_accepted_tokens)
        draft_throughput = 0
        accepted_throughput = 0

        elapsed_time = time.monotonic() - self.last_log_time
        if elapsed_time > 0:
            draft_throughput = num_draft_tokens / elapsed_time
            accepted_throughput = num_accepted_tokens / elapsed_time

        draft_acceptance_rate = (
            num_accepted_tokens / num_draft_tokens * 100
            if num_draft_tokens > 0
            else float("nan")
        )

        # Conventionally, mean acceptance length includes the bonus token
        mean_acceptance_length = 1 + (num_accepted_tokens / num_drafts)

        pos_matrix = np.array(self.accepted_tokens_per_pos_lists)
        acceptance_rates = np.sum(pos_matrix, axis=0) / num_drafts
        rates_str = ", ".join(f"{p:.3f}" for p in acceptance_rates)

        log_fn(
            "SpecDecoding metrics: "
            "Mean acceptance length: %.2f, "
            "Accepted throughput: %.2f tokens/s, "
            "Drafted throughput: %.2f tokens/s, "
            "Accepted: %d tokens, "
            "Drafted: %d tokens, "
            "Per-position acceptance rate: %s, "
            "Avg Draft acceptance rate: %.1f%%",
            mean_acceptance_length,
            accepted_throughput,
            draft_throughput,
            num_accepted_tokens,
            num_draft_tokens,
            rates_str,
            draft_acceptance_rate,
        )
        self.reset()


class SpecDecodingProm:
    """Record spec decoding metrics in Prometheus.

    The acceptance rate can be calculated using a PromQL query:

      rate(vllm:spec_decode_num_accepted_tokens_total[$interval]) /
      rate(vllm:spec_decode_num_draft_tokens_total[$interval])

    The mean acceptance length (conventionally including bonus tokens)
    can be calculated using:

      1 + (
      rate(vllm:spec_decode_num_accepted_tokens_total[$interval]) /
      rate(vllm:spec_decode_num_drafts[$interval]))

    A per-position acceptance rate vector can be computed using

      vllm:spec_decode_num_accepted_tokens_per_pos[$interval] /
      vllm:spec_decode_num_drafts[$interval]
    """

    _counter_cls = prometheus_client.Counter

    def __init__(
        self,
        speculative_config: SpeculativeConfig | None,
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ):
        self.spec_decoding_enabled = speculative_config is not None
        if not self.spec_decoding_enabled:
            return

        counter_drafts = self._counter_cls(
            name="vllm:spec_decode_num_drafts",
            documentation="Number of spec decoding drafts.",
            labelnames=labelnames,
        )
        self.counter_spec_decode_num_drafts = create_metric_per_engine(
            counter_drafts, per_engine_labelvalues
        )

        counter_draft_tokens = self._counter_cls(
            name="vllm:spec_decode_num_draft_tokens",
            documentation="Number of draft tokens.",
            labelnames=labelnames,
        )
        self.counter_spec_decode_num_draft_tokens = create_metric_per_engine(
            counter_draft_tokens, per_engine_labelvalues
        )

        self.counter_spec_decode_num_verified_tokens = create_metric_per_engine(
            self._counter_cls(
                name="vllm:spec_decode_num_verified_tokens",
                documentation="Verified draft positions including padding.",
                labelnames=labelnames,
            ),
            per_engine_labelvalues,
        )

        counter_accepted_tokens = self._counter_cls(
            name="vllm:spec_decode_num_accepted_tokens",
            documentation="Number of accepted tokens.",
            labelnames=labelnames,
        )
        self.counter_spec_decode_num_accepted_tokens = create_metric_per_engine(
            counter_accepted_tokens, per_engine_labelvalues
        )

        counter_rejection_fallbacks = self._counter_cls(
            name="vllm:spec_decode_num_rejection_fallbacks",
            documentation=(
                "Rejected draft positions redrawn from a fallback tier "
                "because the stable FP32 residual was empty."
            ),
            labelnames=labelnames,
        )
        self.counter_spec_decode_num_rejection_fallbacks = create_metric_per_engine(
            counter_rejection_fallbacks, per_engine_labelvalues
        )

        counter_hard_draft_tokens = self._counter_cls(
            name="vllm:spec_decode_hard_constrained_draft_tokens",
            documentation="Number of draft tokens for hard-constrained requests.",
            labelnames=labelnames,
        )
        self.counter_spec_decode_hard_constrained_draft_tokens = (
            create_metric_per_engine(counter_hard_draft_tokens, per_engine_labelvalues)
        )

        counter_hard_accepted_tokens = self._counter_cls(
            name="vllm:spec_decode_hard_constrained_accepted_tokens",
            documentation="Number of accepted tokens for hard-constrained requests.",
            labelnames=labelnames,
        )
        self.counter_spec_decode_hard_constrained_accepted_tokens = (
            create_metric_per_engine(
                counter_hard_accepted_tokens, per_engine_labelvalues
            )
        )

        assert speculative_config is not None
        num_spec_tokens = (
            speculative_config.num_speculative_tokens
            if self.spec_decoding_enabled
            else 0
        )
        pos_labelnames = labelnames + ["position"]

        def position_counters(name: str, description: str):
            counter = self._counter_cls(
                name=name, documentation=description, labelnames=pos_labelnames
            )
            return {
                idx: [counter.labels(*lv, str(pos)) for pos in range(num_spec_tokens)]
                for idx, lv in per_engine_labelvalues.items()
            }

        self.counter_spec_decode_num_accepted_tokens_per_pos = position_counters(
            "vllm:spec_decode_num_accepted_tokens_per_pos",
            "Accepted tokens per draft position.",
        )
        self.counter_spec_decode_num_verified_tokens_per_pos = position_counters(
            "vllm:spec_decode_num_verified_tokens_per_pos",
            "Verified tokens per draft position.",
        )

    def observe(self, spec_decoding_stats: SpecDecodingStats, engine_idx: int = 0):
        if not self.spec_decoding_enabled:
            return
        self.counter_spec_decode_num_drafts[engine_idx].inc(
            spec_decoding_stats.num_drafts
        )
        self.counter_spec_decode_num_draft_tokens[engine_idx].inc(
            spec_decoding_stats.num_draft_tokens
        )
        self.counter_spec_decode_num_verified_tokens[engine_idx].inc(
            spec_decoding_stats.num_verified_tokens
        )
        self.counter_spec_decode_num_accepted_tokens[engine_idx].inc(
            spec_decoding_stats.num_accepted_tokens
        )
        if spec_decoding_stats.num_rejection_fallbacks:
            self.counter_spec_decode_num_rejection_fallbacks[engine_idx].inc(
                spec_decoding_stats.num_rejection_fallbacks
            )
        self.counter_spec_decode_hard_constrained_draft_tokens[engine_idx].inc(
            spec_decoding_stats.num_hard_constrained_draft_tokens
        )
        self.counter_spec_decode_hard_constrained_accepted_tokens[engine_idx].inc(
            spec_decoding_stats.num_hard_constrained_accepted_tokens
        )
        for pos, counter in enumerate(
            self.counter_spec_decode_num_accepted_tokens_per_pos[engine_idx]
        ):
            counter.inc(spec_decoding_stats.num_accepted_tokens_per_pos[pos])
        for pos, counter in enumerate(
            self.counter_spec_decode_num_verified_tokens_per_pos[engine_idx]
        ):
            counter.inc(spec_decoding_stats.num_verified_tokens_per_pos[pos])
