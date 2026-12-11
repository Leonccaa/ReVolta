# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""0.3.0 removed the DDTree switches and the two glm5next debug switches;
the ngram_assist lookup knobs are documented as experimental."""

from pathlib import Path

from tools.pre_commit.check_env_metadata import read_metadata
from vllm import envs

ROOT = Path(__file__).resolve().parents[1]
META, _ = read_metadata((ROOT / "vllm/envs.py").read_text())


def test_ddtree_switches_are_removed():
    assert not [n for n in envs.environment_variables if "_DDTREE_" in n]
    assert "VLLM_DFLASH_DEBUG_COORD_TRACE" not in envs.environment_variables
    assert "VLLM_DFLASH_DEBUG_PP_AUX_DUMP_LIMIT" not in envs.environment_variables


def test_lookup_knobs_are_experimental():
    lookup = [n for n in META if n.startswith("VLLM_DFLASH2_LOOKUP_")]
    assert len(lookup) == 9
    for name in lookup:
        assert META[name]["category"] == "experimental"
        assert "ngram_assist" in META[name]["description"]
