# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The VLLM_SM70_* switches promoted from REVOLTA_* research names.

0.2.0rc5 promotions kept the promoted default (off); 0.2.0rc12 promotions
turned their switches on by default. The old names were removed in 0.3.0.
"""

import warnings

import pytest

from vllm import envs

# old name -> (new name, default when unset)
FLAGS = {
    "REVOLTA_QSA_GROUPED_LPT": ("VLLM_SM70_QSA_GROUPED_LPT", False),
    "REVOLTA_SKINNY_MPLAN": ("VLLM_SM70_GDN_SKINNY_MPLAN", False),
    "REVOLTA_RESEARCH_HOST_DECODE_FAST": ("VLLM_SM70_HOST_DECODE_FAST", True),
    "REVOLTA_RESEARCH_QSA_LOCAL_INPUTS_FUSED": (
        "VLLM_SM70_QSA_LOCAL_INPUTS_FUSED",
        True,
    ),
    "REVOLTA_RESEARCH_CHECKPOINT_CACHE_DROP": (
        "VLLM_SM70_CHECKPOINT_CACHE_DROP",
        True,
    ),
}
ALL = {k: v[0] for k, v in FLAGS.items()}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for old, new in ALL.items():
        monkeypatch.delenv(old, raising=False)
        monkeypatch.delenv(new, raising=False)
    envs.disable_envs_cache()
    yield
    envs.disable_envs_cache()


@pytest.mark.parametrize("old,new_default", FLAGS.items())
def test_default_follows_the_promoted_value(old, new_default):
    new, default = new_default
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert getattr(envs, new) is default


@pytest.mark.parametrize("old,new_default", FLAGS.items())
@pytest.mark.parametrize("raw", ["1", "0"])
def test_new_name_explicit_values_win(monkeypatch, old, new_default, raw):
    new, _ = new_default
    monkeypatch.setenv(new, raw)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert getattr(envs, new) is (raw == "1")


@pytest.mark.parametrize("old,new_default", FLAGS.items())
def test_old_name_is_removed(monkeypatch, old, new_default):
    new, default = new_default
    assert old not in envs.environment_variables
    monkeypatch.setenv(old, "0" if default else "1")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert getattr(envs, new) is default


def test_switches_do_not_change_the_compile_cache_key(monkeypatch):
    base = envs.compile_factors()
    for new in ALL.values():
        monkeypatch.setenv(new, "1")
    envs.disable_envs_cache()
    assert envs.compile_factors() == base
