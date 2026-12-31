# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ReVolta out-of-the-box defaults, one class per model.

Looked up by architecture name, as vLLM's MODELS_CONFIG_MAP. Models not
registered here take no ReVolta defaults.
"""

from typing import Any

from vllm.revolta_profiles.base import (
    RevoltaModelProfile,
    RevoltaProfileContext,
    revolta_profile_context,
)
from vllm.revolta_profiles.hy4_flash import Hy4FlashProfile
from vllm.revolta_profiles.muse_glimmer import MuseGlimmerProfile
from vllm.revolta_profiles.qwen4_35b_a3b import Qwen4_35BA3BProfile
from vllm.revolta_profiles.qwen38_flash_next import Qwen38FlashNextProfile

REVOLTA_MODEL_PROFILES: dict[str, type[RevoltaModelProfile]] = {
    "HYV4FlashForCausalLM": Hy4FlashProfile,
    "HYV4FlashVLForConditionalGeneration": Hy4FlashProfile,
    "MuseGlimmerForCausalLM": MuseGlimmerProfile,
    "MuseGlimmerForConditionalGeneration": MuseGlimmerProfile,
    "Qwen4ExpForCausalLM": Qwen38FlashNextProfile,
    "Qwen4ExpForConditionalGeneration": Qwen38FlashNextProfile,
    "Qwen4MoeForConditionalGeneration": Qwen4_35BA3BProfile,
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
