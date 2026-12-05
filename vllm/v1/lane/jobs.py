# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Messages between the scheduler and the lanes on the workers.

The scheduler hands a request's prompt prefill to the prefill lane as a
``LaneJob`` carried in ``SchedulerOutput.lane_jobs``. Every worker of the TP
group receives the same jobs in the same order and runs them on its lane
thread. Workers report back with ``LaneReport`` in
``ModelRunnerOutput.lane_report``; the scheduler acts on a job only once every
rank has reported it (finished or failed).

Invariants (see the design doc, sections 3 and 7):

* The request's KV blocks (and GDN state slots) are allocated by the
  scheduler on the normal path before the job is issued; the main runner
  zeroes new blocks at the head of that step, and the lane waits for that.
* While a job runs, the request is not scheduled on the main path.
* Lane chunks never go below ``MIN_LANE_CHUNK_TOKENS`` rows: smaller batches
  take decode-style kernels whose scratch is shared with the main runner.
* On failure the scheduler returns the request to the normal path and
  recomputes from its prefix-cache hit; nothing the lane wrote is relied on.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from vllm.v1.core.sched.output import NewRequestData

# Above the shared-experts aux-stream threshold (256 rows), the small-row
# NVFP4 raw-scale paths (<= 64 rows) and the decode attention kernels.
MIN_LANE_CHUNK_TOKENS = 257


@dataclass
class LaneJob:
    """Prefill tokens [new_req.num_computed_tokens, end) of one request."""

    job_id: int
    new_req: NewRequestData
    # Exclusive end. The last prompt token is left to the main path, which
    # samples the first output token as usual.
    end: int
    # New blocks the main runner zeroes at the head of the issuing step.
    zero_block_ids: list[int] = field(default_factory=list)
    # Host KV: history IDs lent to this job for its hot slots (design doc 7).
    host_hot_ids: list[int] | None = None


@dataclass
class LaneReport:
    """Jobs that completed on this rank since the last report."""

    finished: set[int] = field(default_factory=set)
    failed: set[int] = field(default_factory=set)

    def __bool__(self) -> bool:
        return bool(self.finished or self.failed)
