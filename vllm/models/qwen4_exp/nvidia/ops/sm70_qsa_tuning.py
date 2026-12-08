# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measured SM70 QSA tuning; legacy overrides expire after one released cycle."""

from vllm import envs
from vllm.config.kernel import Sm70QsaTuningConfig
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger

logger = init_logger(__name__)

# Keep the qualified SM70 indexer defaults and the conservative 64-row XQA
# crossover. These constants do not change the scorer, selection or precision.
# Historical benchmark overrides remain replayable during the compatibility
# cycle, including its former 4096-row XQA policy.
SM70_QSA_TUNING = Sm70QsaTuningConfig()

_LEGACY_ENVS = {
    "score_tile_mb": "VLLM_SM70_QSA_INDEXER_SCORE_TILE_MB",
    "cublas_min_rows": "VLLM_SM70_QSA_INDEXER_CUBLAS_MIN_ROWS",
    "cublas_min_score_elements": "VLLM_SM70_QSA_INDEXER_CUBLAS_MIN_SCORE_ELEMENTS",
    "xqa_page4_min_rows": "VLLM_SM70_QSA_XQA_PAGE4_MIN_ROWS",
}


def legacy_qsa_tuning(name: str, default: int) -> int:
    value = getattr(envs, name)
    if value is None:
        return default
    logger.warning_once(
        "%s is deprecated and will be removed after one released compatibility "
        "cycle. SM70 QSA selects measured tuning from SM70_QSA_TUNING; "
        "the legacy override is honored for this cycle.",
        name,
    )
    return int(value)


def _configured_tuning() -> Sm70QsaTuningConfig | None:
    if is_forward_context_available():
        return get_forward_context().sm70_qsa_tuning
    return None


def sm70_qsa_tuning() -> Sm70QsaTuningConfig:
    return _configured_tuning() or SM70_QSA_TUNING


def sm70_qsa_tuning_value(
    member: str, default: int, tuning: Sm70QsaTuningConfig | None = None
) -> int:
    """Read a threshold that also has a legacy environment override."""
    tuning = tuning or _configured_tuning()
    if tuning is None:
        return default
    return legacy_qsa_tuning(_LEGACY_ENVS[member], getattr(tuning, member))
