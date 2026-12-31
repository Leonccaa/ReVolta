# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Base class for the per-model ReVolta defaults and the facts they read.

Imported by vllm.revolta_profile before torch; keep module imports light.
"""

from argparse import Namespace
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm.config.cache import CacheDType
    from vllm.config.vllm import VllmConfig
    from vllm.engine.arg_utils import EngineArgs
    from vllm.revolta_profile import InterconnectMode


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
    tensor_parallel_size: int


def revolta_profile_context(
    model_config: Any,
    tensor_parallel_size: int,
    *,
    disable_custom_all_reduce: bool,
    serving: bool,
    topology_mode: "InterconnectMode | None" = None,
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
        interconnect_mode=topology_mode
        or revolta_profile.frontend_interconnect_mode(
            tensor_parallel_size=tensor_parallel_size,
            disable_custom_all_reduce=disable_custom_all_reduce,
        ),
        serving=serving,
        tensor_parallel_size=tensor_parallel_size,
    )


def is_awq_g32(model_config: Any) -> bool:
    """Match the selected AWQ loader's field precedence."""
    quant = model_config.model_arch_config.quantization_config or {}
    bits, group = quant.get("bits"), quant.get("group_size")
    if model_config.quantization == "awq":
        # Native AWQ prefers the legacy names. Marlin uses only standard fields.
        bits = quant.get("w_bit", bits)
        group = quant.get("q_group_size", group)
    return quant.get("quant_method") == "awq" and bits == 4 and group == 32


class RevoltaModelProfile:
    """Out-of-the-box defaults of one model, registered by architecture name.

    apply_engine_defaults() and refine_config() run only for an admitted
    context. Explicit environment values and arguments always win.
    """

    # Takes the Qwen QSA serving policy that EngineArgs and VllmConfig apply
    # (hybrid serving, kernel config and NVLink defaults) and its hooks below.
    QWEN_QSA_POLICY = False
    # Video frames to sample unless --media-io-kwargs sets num_frames; None
    # keeps the video loader's default.
    MM_VIDEO_NUM_FRAMES: int | None = None
    # Models with a dedicated Python renderer can override HF format detection.
    RUST_STRING_CHAT_FORMAT = False
    # Enable only for models that use the HF renderer in automatic mode.
    RUST_HF_SANITIZE = False
    # Opt in only for processors that can resize and encode images independently.
    RUST_IMAGE_MAX_PIXELS: int | None = None
    RUST_VIDEO_MAX_PIXELS: int | None = None
    RUST_VIDEO_MAX_FRAMES: int | None = None
    # Keep encoder outputs in an ECCPUConnector host region (ec_both, no
    # NIXL) unless --ec-transfer-config is given; see _apply_default_ec_cache.
    EC_CPU_CACHE_DEFAULT = False

    @classmethod
    def check_rust_auto(cls, model_config: Any, args: Namespace, *, epd: bool) -> None:
        """Narrow automatic selection to tested launches. Forced Rust bypasses this."""
        raise ValueError("Auto is not enabled for this model")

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
        """Whether the automatic NVLink profile covers this checkpoint.

        The mode is nvlink for a detected mesh as well as for a declared one
        (VLLM_SM70_INTERCONNECT=nvlink, for a host whose NVML cannot report
        the links); each NVLink path still admits itself on the workers.
        """
        return False

    @classmethod
    def hc_sp_default(cls, model_config: Any, mode: "InterconnectMode | None") -> bool:
        """parallel_config.enable_hc_sp when unset, for MTP or DFlash serving.
        mode is None when the frontend does not see the placement."""
        return mode is not None and cls.nvlink_auto_profile(model_config, mode)

    @classmethod
    def skinny_moe_default(cls, vllm_config: "VllmConfig") -> bool:
        """kernel_config.sm70_skinny_moe for NVFP4 experts on the auto backend."""
        return False

    @classmethod
    def lane_graph_node_bytes(cls, model_config: Any) -> int:
        """Estimated bytes outside the pool per full-tier graph node on V100."""
        return 4900

    @classmethod
    def prefill_lane_defaults(cls, ctx: RevoltaProfileContext) -> dict[str, Any]:
        """PrefillLaneConfig fields the profile fills when unset, by
        ctx.interconnect_mode (min_prompt_tokens, sm_tiers,
        chunk_tokens, chunk_tokens_full, post_kv_reserve_mib, hang_timeout_s,
        main_reserved_sms, main_coresident_sms, gil_switch_interval_s,
        peer_copy_staging_mib, cuda_graphs)."""
        return {}

    @classmethod
    def skinny_prefill_default(cls, vllm_config: "VllmConfig") -> bool:
        return False

    @classmethod
    def kernel_config_defaults(cls, vllm_config: "VllmConfig") -> dict[str, Any]:
        """Kernel config fields the profile fills when unset."""
        return {}

    @classmethod
    def mtp_prefill_graph_token_sizes(
        cls, vllm_config: "VllmConfig"
    ) -> tuple[int, ...]:
        """Token sizes added to the default MTP capture sizes so that steps
        with prefill rows replay piecewise graphs; none by default."""
        return ()

    @classmethod
    def apply_late_defaults(
        cls, vllm_config: "VllmConfig", topology_mode: "InterconnectMode | None"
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
