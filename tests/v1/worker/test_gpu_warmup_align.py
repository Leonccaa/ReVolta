# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import (
    KVBlockSegments,
    MambaSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.worker.gpu.warmup import warmup_kernels


@pytest.mark.parametrize("spec_tail", [0, 2])
def test_align_warmup_skips_logical_state_blocks(
    monkeypatch: pytest.MonkeyPatch, spec_tail: int
) -> None:
    span = 1568
    state_slots = 7 * (2 + spec_tail) + 1
    spec = MambaSpec(
        block_size=span,
        shapes=((1,),),
        dtypes=(torch.float16,),
        mamba_cache_mode="align",
        num_speculative_blocks=spec_tail,
    )
    uniform_spec = UniformTypeKVCacheSpecs(
        block_size=span,
        kv_cache_specs={"a": spec, "b": replace(spec, page_size_padded=4)},
    )
    runner = SimpleNamespace(
        dcp_size=1,
        num_speculative_steps=spec_tail,
        scheduler_config=SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=8192),
        max_model_len=8192,
        compilation_config=SimpleNamespace(
            static_forward_context={
                "profile": SimpleNamespace(
                    kernel_warmup_prefill_token_counts=(4097, 3 * span)
                )
            }
        ),
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(kv_cache_spec=group_spec)
                for group_spec in [uniform_spec, *([spec] * 6)]
            ],
            num_blocks=state_slots,
            block_segments=KVBlockSegments(
                names=("state", "history"),
                num_blocks=(state_slots, 64),
                group_segments=(0,) * 7,
                primary=1,
            ),
        ),
        vllm_config=SimpleNamespace(num_lookahead_tokens=spec_tail),
        model_state=SimpleNamespace(max_encoder_len=0),
        is_encoder_only=False,
        is_pooling_model=False,
        is_last_pp_rank=False,
        kv_connector=SimpleNamespace(set_disabled=lambda disabled: None),
    )
    executions: list[Any] = []
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    warmup_kernels(runner, executions.append, lambda _: None)

    for index, prompt_len in ((3, 4097), (6, 3 * span)):
        prefill, decode = executions[index : index + 2]
        assert prefill.total_num_scheduled_tokens == prompt_len
        groups = prefill.scheduled_new_reqs[0].block_ids
        skipped = cdiv(prompt_len, span) - 1
        assert all(ids[:skipped] == [0] * skipped for ids in groups)
        assert all(len(ids[skipped:]) == 1 + spec_tail for ids in groups)
        active = [block for ids in groups for block in ids[skipped:]]
        assert len(active) == 7 * (1 + spec_tail)
        assert len(set(active)) == len(active)
        assert all(0 < block < state_slots for block in active)
        new_ids = decode.scheduled_cached_reqs.new_block_ids[0]
        if prompt_len == 3 * span:
            assert new_ids is not None
            assert all(len(ids) == 1 for ids in new_ids)
            appended = [block for ids in new_ids for block in ids]
            assert len(appended) == 7
            assert len(set(active + appended)) == len(active + appended)
            assert all(0 < block < state_slots for block in appended)
        else:
            assert new_ids is None

    if spec_tail == 0:
        # The serving-shaped profile fits two requests by physical state
        # count, even though each row has three logical columns per group.
        runner.max_model_len = 4098
        runner.scheduler_config.max_num_seqs = 4
        runner.scheduler_config.max_num_batched_tokens = 12291
        runner.hc_sp_min_tokens = 1
        executions.clear()
        warmup_kernels(runner, executions.append, lambda _: None)
        prefill = executions[-3]
        assert prefill.total_num_scheduled_tokens == 2 * 4097
        groups = [ids for req in prefill.scheduled_new_reqs for ids in req.block_ids]
        assert all(ids[:2] == [0, 0] for ids in groups)
        active = [ids[2] for ids in groups]
        assert len(set(active)) == 14
        assert all(0 < block < state_slots for block in active)
