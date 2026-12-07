# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Base class for the per-model ReVolta defaults and the facts they read.

Imported by vllm.revolta_profile before torch; keep module imports light.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm.config.cache import CacheDType
    from vllm.config.vllm import VllmConfig
    from vllm.engine.arg_utils import EngineArgs
    from vllm.revolta_profile import InterconnectMode


# The lane thread and the main thread share the GIL. With the default 5 ms
# switch interval the peer-copy lane's collectives waited about 2 ms per round
# and the main path's steps grew from 59 to 86 ms; 1e-4 brought both back
# (V100 NVLink, Qwen4 FP8 TP4, 12-06), in the NCCL mode as well.
LANE_GIL_SWITCH_S = 1e-4

# PCIe with P2P: a GPU pulling from three peers at once got about 6 GiB/s,
# against about 10 GiB/s from one peer. Pairwise exchange halved 8-64 MiB
# all-reduces and all-gathers (four V100s; the switch is between 0.5 and
# 1 MiB) and took an idle 64K-token Qwen4 lane prefill from 13.87 to
# 10.97 s, against 10.85 s with NCCL. Not measured on NVLink, where every
# pair has its own link and the doubled rounds would only add waits.
LANE_PCIE_PAIRWISE_MIN_KIB = 1024


def lane_comm_defaults(ctx: "RevoltaProfileContext") -> dict[str, Any]:
    """Prefill lane communication defaults shared by the model profiles."""
    defaults: dict[str, Any] = {"gil_switch_interval_s": LANE_GIL_SWITCH_S}
    if ctx.interconnect_mode == "pex_p2p":
        defaults["peer_copy_pairwise_min_kib"] = LANE_PCIE_PAIRWISE_MIN_KIB
    return defaults


@dataclass(frozen=True)
class RevoltaProfileContext:
    """What a profile class may read; built by revolta_profile_context().

    EngineArgs builds one before VllmConfig exists, without device IDs for
    the interconnect query. VllmConfig builds its own with the local TP4
    device IDs. Profile classes read these fields and never probe again.
    """

    is_sm70: bool
    # The common gate: SM70, a TP the model class admits, FP16 and QSA metadata.
    admitted: bool
    interconnect_mode: "InterconnectMode"
    # EngineArgs: the OpenAI API server. VllmConfig only knows serving from
    # the flags EngineArgs passes, which already include admission.
    serving: bool


def revolta_profile_context(
    model_config: Any,
    tensor_parallel_size: int,
    *,
    disable_custom_all_reduce: bool,
    serving: bool,
    device_ids: tuple[int, ...] = (),
    decode_context_parallel_size: int = 1,
) -> RevoltaProfileContext:
    import torch

    from vllm import revolta_profile
    from vllm.revolta_profiles import get_revolta_model_profile

    is_sm70 = revolta_profile.all_visible_devices_sm70()
    model_profile = get_revolta_model_profile(model_config) or RevoltaModelProfile
    return RevoltaProfileContext(
        is_sm70=is_sm70,
        admitted=(
            is_sm70
            and model_profile.admits_parallel(
                tensor_parallel_size, decode_context_parallel_size
            )
            and revolta_profile.has_qsa_capability(model_config)
            and getattr(model_config, "dtype", None) == torch.float16
        ),
        interconnect_mode=revolta_profile.frontend_interconnect_mode(
            disable_custom_all_reduce=disable_custom_all_reduce,
            device_ids=device_ids,
        ),
        serving=serving,
    )


class RevoltaModelProfile:
    """Out-of-the-box defaults of one model, registered by architecture name.

    apply_engine_defaults() and refine_config() run only for an admitted
    context. Explicit environment values and arguments always win.
    """

    # Takes the Qwen QSA serving policy that EngineArgs and VllmConfig apply
    # (hybrid serving, kernel config and NVLink defaults) and its hooks below.
    QWEN_QSA_POLICY = False

    @classmethod
    def admits_parallel(
        cls, tensor_parallel_size: int, decode_context_parallel_size: int
    ) -> bool:
        """The TP part of the common gate; a model class that supports
        another TP size overrides it."""
        return tensor_parallel_size == 4

    @classmethod
    def has_qsa_capability(cls, model_config: Any) -> bool:
        """The structure check of the common gate."""
        raise NotImplementedError

    @classmethod
    def apply_engine_defaults(
        cls, engine_args: "EngineArgs", model_config: Any, ctx: RevoltaProfileContext
    ) -> None:
        """In EngineArgs, before VllmConfig and the native module imports."""

    @classmethod
    def refine_config(
        cls, vllm_config: "VllmConfig", ctx: RevoltaProfileContext
    ) -> None:
        """In VllmConfig, with the device-specific context."""

    @classmethod
    def refine_resolved_config(
        cls, vllm_config: "VllmConfig", ctx: RevoltaProfileContext
    ) -> None:
        """In VllmConfig, once the KV dtype and draft schedule are resolved."""

    @classmethod
    def speculative_config_defaults(
        cls, engine_args: "EngineArgs", spec: Any, lookup_source: Any
    ) -> dict[str, Any]:
        """Unset --speculative-config keys for Qwen QSA hybrid serving."""
        return {}

    @classmethod
    def nvlink_auto_profile(cls, model_config: Any, mode: "InterconnectMode") -> bool:
        """Whether the automatic NVLink profile covers this checkpoint."""
        return False

    @classmethod
    def skinny_moe_default(cls, vllm_config: "VllmConfig") -> bool:
        """kernel_config.sm70_skinny_moe for NVFP4 experts on the auto backend."""
        return False

    @classmethod
    def prefill_lane_defaults(cls, ctx: RevoltaProfileContext) -> dict[str, Any]:
        """PrefillLaneConfig fields the profile fills when unset, by
        ctx.interconnect_mode (min_prompt_tokens, sm_tiers,
        chunk_tokens, chunk_tokens_full, post_kv_reserve_mib, hang_timeout_s,
        main_reserved_sms, main_coresident_sms, gil_switch_interval_s)."""
        return {}

    @classmethod
    def kernel_config_defaults(cls, vllm_config: "VllmConfig") -> dict[str, Any]:
        """Kernel config fields the profile fills when unset."""
        return {}

    @classmethod
    def apply_late_defaults(
        cls, vllm_config: "VllmConfig", device_ids: tuple[int, ...]
    ) -> bool:
        """Once the KV connector is known; reports whether it applied."""
        return False

    @classmethod
    def audited_names(cls, model_config: Any) -> tuple[str, ...]:
        """Environment names audited for this model besides the common ones."""
        return ()

    @classmethod
    def kv_cache_dtype_default(cls, vllm_config: "VllmConfig") -> "CacheDType | None":
        """KV cache dtype for an admitted config; None keeps the resolved one."""
        return None

    @classmethod
    def mm_limits_default(cls) -> dict[str, int] | None:
        """Per-prompt counts for omitted modalities; None leaves them unset."""
        return None
