# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Glimmer defaults: fill what is unset, keep what is explicit."""

import os
from types import SimpleNamespace

import pytest

from vllm.config.sm70_dflash2 import Sm70DFlash2Config
from vllm.revolta_profiles import RevoltaProfileContext, get_revolta_model_profile

SCHEDULE = "num_speculative_tokens_per_batch_size"
GRAPH_MEM = "VLLM_V2_CUDAGRAPH_MEM_MIB"
ENV = "VLLM_SM70_DFLASH2_QUANT_LM_HEAD"
NAMES = ("OMP_NUM_THREADS", "TOKENIZERS_PARALLELISM", "VLLM_SM70_CAR_VMM_SAFE")


@pytest.fixture
def profile(monkeypatch):
    from vllm import revolta_profile

    for name in ("_PROFILE_VALUES", "_INITIAL_ENV", "_INHERITED_PROVENANCE"):
        monkeypatch.setattr(revolta_profile, name, {})
    for name in (*NAMES, ENV, GRAPH_MEM, "VLLM_REVOLTA_PROFILE_PROVENANCE"):
        # setenv first, so that teardown also removes what the profile writes.
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    return get_revolta_model_profile(
        SimpleNamespace(architectures=["MuseGlimmerForConditionalGeneration"])
    )


def context(*, serving=True, tp=4, mode="pex_p2p"):
    return RevoltaProfileContext(
        is_sm70=True,
        admitted=True,
        interconnect_mode=mode,
        serving=serving,
        tensor_parallel_size=tp,
    )


def engine_args(**values):
    defaults = dict.fromkeys(
        (
            "enable_prefix_caching",
            "max_num_seqs",
            "max_num_batched_tokens",
            "enable_chunked_prefill",
            "speculative_config",
        )
    )
    return SimpleNamespace(**(defaults | values))


def limits(args):
    return args.enable_prefix_caching, args.max_num_seqs, args.max_num_batched_tokens


@pytest.mark.parametrize(
    "given,serving,expected",
    [
        ({}, True, (True, 8, 2048)),
        ({}, False, (None, None, None)),
        ({"enable_chunked_prefill": False}, True, (True, 8, None)),
        (
            {
                "enable_prefix_caching": False,
                "max_num_seqs": 32,
                "max_num_batched_tokens": 4096,
            },
            True,
            (False, 32, 4096),
        ),
    ],
)
def test_serving_limits(profile, given, serving, expected):
    args = engine_args(**given)
    profile.apply_engine_defaults(args, None, context(serving=serving))
    assert limits(args) == expected


@pytest.mark.parametrize(
    "tp,mode,allocator",
    [(4, "pex_p2p", "1"), (4, "no_p2p", None), (1, "pex_p2p", None)],
)
def test_environment(profile, tp, mode, allocator):
    profile.apply_engine_defaults(engine_args(), None, context(tp=tp, mode=mode))
    assert [os.environ.get(name) for name in NAMES] == ["4", "false", allocator]


def test_admitted_layouts(profile):
    assert [tp for tp in range(1, 9) if profile.admits_parallel(tp, 1)] == [1, 2, 4]
    assert not profile.admits_parallel(4, 4)


@pytest.mark.parametrize(
    "method,field,env,expected",
    [
        ("dflash", None, None, True),
        ("dflash", False, None, False),
        ("dflash", None, "0", False),
        ("mtp", None, None, False),
    ],
)
def test_draft_uses_the_quantized_lm_head(
    profile, monkeypatch, method, field, env, expected
):
    if env is not None:
        monkeypatch.setenv(ENV, env)
    policy = Sm70DFlash2Config(quant_lm_head=field)
    spec = SimpleNamespace(sm70_dflash2=policy, use_dflash=lambda: method == "dflash")
    profile.refine_config(SimpleNamespace(speculative_config=spec), context())
    policy.resolve(qualified=False)
    assert policy.quant_lm_head is expected


@pytest.mark.parametrize(
    "given,serving,expected",
    [
        ({"method": "dflash"}, True, "profile"),
        ({"method": "dflash", SCHEDULE: None}, True, None),
        ({"method": "dflash", SCHEDULE: [(1, 8, 5)]}, True, [(1, 8, 5)]),
        ({"method": "dflash"}, False, "unset"),
        ({"method": "dflash", "ngram_assist": True}, True, "unset"),
        ({"method": "ngram"}, True, "unset"),
    ],
)
def test_draft_schedule(profile, given, serving, expected):
    args = engine_args(speculative_config=given)
    profile.apply_engine_defaults(args, None, context(serving=serving))
    if expected == "profile":
        expected = profile.DFLASH2_SCHEDULE
    assert args.speculative_config.get(SCHEDULE, "unset") == expected
    drafts = serving and given["method"] == "dflash"
    assert os.environ.get(GRAPH_MEM) == ("1000" if drafts else None)


def test_without_speculation(profile):
    profile.refine_config(SimpleNamespace(speculative_config=None), context())


def test_images_by_default_and_video_on_request(profile):
    assert profile.mm_limits_default() == {"image": 16, "video": 0}
