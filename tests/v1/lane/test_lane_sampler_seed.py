# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The lane runner adds its requests on the lane thread while the main thread
adds new requests. Unseeded requests draw their seed from NumPy's
process-wide state, which starts equal on every rank (the engine seeds it), so
a draw on the lane thread must not shift the main path's draws."""

from types import SimpleNamespace

import numpy as np

from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.lane.prefill import PrefillLaneRunner
from vllm.v1.worker.gpu.sample.states import SamplingStates


def _new_req(req_id: str) -> NewRequestData:
    return NewRequestData(
        req_id=req_id,
        prompt_token_ids=list(range(16)),
        mm_features=[],
        sampling_params=SamplingParams(temperature=0.7),
        pooling_params=None,
        block_ids=([0],),
        num_computed_tokens=0,
        lora_request=None,
    )


class _Rank:
    """One rank's sampler seeds and its NumPy global state, swapped in while
    the rank runs."""

    def __init__(self) -> None:
        self.np_state = np.random.RandomState(0).get_state()
        n = 4
        self.states = SimpleNamespace(
            vocab_size=32,
            temperature=SimpleNamespace(np=np.zeros(n, np.float32)),
            top_p=SimpleNamespace(np=np.zeros(n, np.float32)),
            top_k=SimpleNamespace(np=np.zeros(n, np.int32)),
            min_p=SimpleNamespace(np=np.zeros(n, np.float32)),
            seeds=SimpleNamespace(np=np.zeros(n, np.int64)),
            num_logprobs=np.zeros(n, np.int32),
        )
        self.slots: dict[str, int] = {}
        runner = object.__new__(PrefillLaneRunner)
        runner.execute_model = self._add  # type: ignore[method-assign]
        runner.sample_tokens = lambda grammar_output: None  # type: ignore[method-assign]
        self.lane = runner

    def _add(self, scheduler_output) -> None:
        # GPUModelRunner.add_requests, as far as the sampler goes.
        for new_req in scheduler_output.scheduled_new_reqs:
            self.main(new_req)

    def main(self, new_req: NewRequestData) -> None:
        slot = self.slots.setdefault(new_req.req_id, len(self.slots))
        SamplingStates.add_request(self.states, slot, new_req.sampling_params)

    def seed(self, req_id: str) -> int:
        return int(self.states.seeds.np[self.slots[req_id]])

    def run(self, fn, *args) -> None:
        np.random.set_state(self.np_state)
        fn(*args)
        self.np_state = np.random.get_state()


def test_lane_registration_leaves_main_path_seeds_equal_across_ranks():
    saved = np.random.get_state()
    try:
        a, b = _new_req("lane"), _new_req("main")
        r0, r1 = _Rank(), _Rank()
        # The lane thread adds A before the main thread adds B on rank 0,
        # after it on rank 1.
        r0.run(r0.lane.run_chunk, a, 0, 8)
        r0.run(r0.main, b)
        r1.run(r1.main, b)
        r1.run(r1.lane.run_chunk, a, 0, 8)
    finally:
        np.random.set_state(saved)

    assert r0.seed("main") == r1.seed("main")
    # The main path's request is not changed.
    assert a.sampling_params.seed is None


def test_lane_keeps_a_seed_the_request_gives():
    rank = _Rank()
    a = _new_req("lane")
    a.sampling_params.seed = 1234
    rank.lane.run_chunk(a, 0, 8)
    assert rank.seed("lane") == 1234


def test_fresh_lane_registration_draws_nothing():
    # prefill_lane_config.twin_pipeline: after the other runner's forward,
    # the lane runner adds the request anew.
    rank = _Rank()
    before = rank.np_state
    rank.run(rank.lane.run_chunk, _new_req("lane"), 4896, 9792, True)
    assert rank.seed("lane") == 0
    assert rank.np_state[2] == before[2]
    assert np.array_equal(rank.np_state[1], before[1])
