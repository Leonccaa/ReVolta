# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ReVolta out-of-the-box defaults, one class per model.

Looked up by architecture name, as vLLM's MODELS_CONFIG_MAP. Models not
registered here still take their defaults from vllm.revolta_profile.
"""

from typing import Any

from vllm.revolta_profiles.base import (
    RevoltaModelProfile,
    RevoltaProfileContext,
    revolta_profile_context,
)
from vllm.revolta_profiles.hy4_flash import Hy4FlashProfile

REVOLTA_MODEL_PROFILES: dict[str, type[RevoltaModelProfile]] = {
    "HYV4FlashForCausalLM": Hy4FlashProfile,
    "HYV4FlashVLForConditionalGeneration": Hy4FlashProfile,
}


def get_revolta_model_profile(model_config: Any) -> type[RevoltaModelProfile] | None:
    # The architecture list, as the per-model checks in VllmConfig use.
    for architecture in getattr(model_config, "architectures", None) or ():
        profile = REVOLTA_MODEL_PROFILES.get(architecture)
        if profile is not None:
            return profile
    return None


__all__ = [
    "REVOLTA_MODEL_PROFILES",
    "RevoltaModelProfile",
    "RevoltaProfileContext",
    "get_revolta_model_profile",
    "revolta_profile_context",
]
