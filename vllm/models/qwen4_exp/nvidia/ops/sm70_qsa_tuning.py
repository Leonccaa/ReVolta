# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resolve SM70 QSA tuning and its temporary legacy overrides."""

from copy import copy

from vllm import envs
from vllm.config.kernel import Sm70QsaTuningConfig
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger

logger = init_logger(__name__)

_DEFAULT_TUNING = Sm70QsaTuningConfig()
_LEGACY_ENVS = {
    "score_tile_mb": "VLLM_SM70_QSA_INDEXER_SCORE_TILE_MB",
    "cublas_min_rows": "VLLM_SM70_QSA_INDEXER_CUBLAS_MIN_ROWS",
    "cublas_min_score_elements": "VLLM_SM70_QSA_INDEXER_CUBLAS_MIN_SCORE_ELEMENTS",
    "xqa_page4_min_rows": "VLLM_SM70_QSA_XQA_PAGE4_MIN_ROWS",
}


def sm70_qsa_tuning(tuning: Sm70QsaTuningConfig | None = None) -> Sm70QsaTuningConfig:
    if tuning is None and is_forward_context_available():
        tuning = get_forward_context().sm70_qsa_tuning
    tuning = tuning or _DEFAULT_TUNING
    resolved = tuning
    for field, name in _LEGACY_ENVS.items():
        value = getattr(envs, name)
        if value is not None:
            logger.warning_once(
                "%s is deprecated and will be removed after one released compatibility "
                "cycle. The legacy override is honored for this cycle.",
                name,
            )
            # Preserve legacy integer parsing, including zero and negative values.
            if resolved is tuning:
                resolved = copy(tuning)
            setattr(resolved, field, int(value))
    return resolved
