# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Common tools of the FP16 QSA SM70 TP4 serving profiles.

Audit and provenance, the interconnect query and the shared writers; the
per-model defaults live in vllm.revolta_profiles. Imported before
env_override imports torch, solely to remember environment provenance.
apply_revolta_allocator_default() sets the allocator later, once the KV
connector is known and before workers start. Operator admission remains
upstream.
"""

import json
import os
from dataclasses import asdict
from typing import TYPE_CHECKING, Any, Literal

from vllm import envs
from vllm.logger import init_logger
from vllm.revolta_profiles import get_revolta_model_profile, qwen_qsa
from vllm.revolta_profiles.hy4_flash import Hy4FlashProfile
from vllm.revolta_profiles.qwen4_35b_a3b import Qwen4_35BA3BProfile
from vllm.revolta_profiles.qwen38_flash_next import Qwen38FlashNextProfile

if TYPE_CHECKING:
    from vllm.config.parallel import ParallelConfig
    from vllm.config.vllm import VllmConfig
    from vllm.platforms.sm70_interconnect import _InterconnectDecision

logger = init_logger(__name__)

InterconnectMode = Literal["pex_p2p", "no_p2p", "nvlink"]

CUSTOM_AR_DEFAULTS = {"VLLM_SM70_CAR_VMM_SAFE": "1"}


def drop_custom_ar_graph_reserve(defaults: dict[str, str]) -> None:
    """The reserve tiers assume the custom all-reduce; see the profile
    INVENTORY.md. Without it, leave the reserve to profiling."""
    defaults.pop("VLLM_V2_CUDAGRAPH_MEM_MIB", None)


def withdraw_custom_ar_defaults() -> None:
    """Under no_p2p, take back the custom all-reduce defaults and the graph
    reserve that an earlier stage wrote: EngineArgs applies the defaults
    before the placement is known, under the PCIe fallback. Explicit values
    stay, recorded as such. The caller then applies its defaults, which
    exports the provenance."""
    for name in (*CUSTOM_AR_DEFAULTS, "VLLM_V2_CUDAGRAPH_MEM_MIB"):
        value = os.environ.get(name)
        if value is None:
            continue
        if _PROFILE_VALUES.get(name) == value:
            del os.environ[name], _PROFILE_VALUES[name]
        elif name not in _PROFILE_VALUES and name not in _INHERITED_PROVENANCE:
            _INITIAL_ENV.setdefault(name, value)


# Config defaults have their own audit namespace; never add them to the W9
# environment inventory or use environment provenance to resolve them.
KERNEL_DEFAULTS = {"ple_disk_cascade": False}


def sm70_tp4_push_defaults(interconnect: str) -> tuple[int, int]:
    """Return the ordinary and sum2 caps for an admitted SM70 TP4 group."""
    if interconnect == "pex_p2p":
        # Four PCIe V100s crossed over between 240 and 260 KiB on 12-06.
        return 240 * 1024, 240 * 1024
    # Four NVLink V100s (all six pairs NV2) on 12-06: push beat custom pull
    # and NCCL, and fused sum2 beat a local add plus push, at every size up
    # to the 320 KiB slot. The limit is the slot, not a measured crossover.
    return 320 * 1024, 320 * 1024


# Include the entire deployment inventory in the audit, even entries whose
# defaults remain upstream. In particular, never write the three FP16 flags.
UPSTREAM_AND_DEPLOYMENT = (
    "VLLM_SM70_NVLINK_HC",
    "VLLM_SM70_AWQ_TURBOMIND",
    "VLLM_SM70_AWQ_WARMUP",
    "VLLM_SM70_AUX_KERNEL_WARMUP",
    "VLLM_SM70_AWQ_MOE_COMPACT_METADATA",
    "VLLM_SM70_AWQ_QWEN38_MOE_COMPACT_GROUPED_DECODE",
    "VLLM_SM70_QSA_INDEXER_CUBLAS",
    "VLLM_SM70_QWEN38_FP16_GEMV",
    "VLLM_SM70_QWEN38_FUSED_GDN_INPUT_FP16",
    "VLLM_SM70_QWEN38_FUSED_HC_FP16",
    "VLLM_LOGGING_LEVEL",
    "VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD",
    "VLLM_1CAT_ENABLE_SM70_MTP_DEFAULTS",
    "VLLM_SM70_DISABLE_QWEN3NEXT_SHARED_MOE_OVERLAP",
    "VLLM_SM70_QWEN4_EXP_ONLINE_QPN8",
    "VLLM_SM70_FLASH_V100_0DOT3_COMPILE_GRAPH",
    "NCCL_GRAPH_REGISTER",
    "PYTORCH_CUDA_ALLOC_CONF",
    "PYTORCH_ALLOC_CONF",
    "VLLM_SM70_AWQ_MOE_INT4_ZERO",
    "VLLM_QWEN4EXP_PLE_HOST_GIB",
    "VLLM_PLE_OFFLOAD_READY_TIMEOUT",
    "VLLM_CACHE_ROOT",
)
AUDITED_NAMES = tuple(
    sorted(
        set(qwen_qsa.COMMON_DEFAULTS)
        | set(Qwen38FlashNextProfile.AWQ_DEFAULTS)
        | set(CUSTOM_AR_DEFAULTS)
        | set(qwen_qsa.HYBRID_SERVING_DEFAULTS)
        | set(qwen_qsa.DFLASH_SERVING_DEFAULTS)
        | set(Hy4FlashProfile.SERVING_ENV_DEFAULTS)
        | set(UPSTREAM_AND_DEPLOYMENT)
    )
)
# Include NVFP4-only entries in NVFP4 audits and provenance transport.
# VLLM_SM70_FP8_TURBOMIND is no longer written (its unset default is already 1;
# kernel_config.sm70_fp8.enabled replaces it for FP8 linear layers) but stays
# audited for NVFP4 mixed checkpoints, whose MoE consumers still read it.
_ALL_AUDITED_NAMES = tuple(
    sorted(
        set(AUDITED_NAMES) | set(qwen_qsa.NVFP4_DEFAULTS) | {"VLLM_SM70_FP8_TURBOMIND"}
    )
)
_TRANSPORTED_NAMES = tuple(
    sorted(set(_ALL_AUDITED_NAMES) | set(Qwen4_35BA3BProfile.QWEN4_35B_AUDITED_NAMES))
)
# Diagnostic transport only: never use it to resolve an operator setting.
# The VLLM_ prefix also carries it through worker environment propagation.
_PROVENANCE_ENV = "VLLM_REVOLTA_PROFILE_PROVENANCE"


def _inherited_provenance() -> dict[str, dict[str, Any]]:
    try:
        payload = json.loads(os.environ.get(_PROVENANCE_ENV, "{}"))
        if payload.get("version") != 1:
            return {}
        rows = payload["values"]
        return {
            name: row
            for name, row in rows.items()
            if name in _TRANSPORTED_NAMES
            and row["source"] in ("profile", "environment", "upstream_default")
            and isinstance(row["value"], str)
        }
    except (ValueError, TypeError, KeyError, AttributeError):
        # A stale or malformed diagnostic must not affect serving defaults.
        return {}


_INHERITED_PROVENANCE = _inherited_provenance()
_INITIAL_ENV = {
    name: os.environ[name] for name in _TRANSPORTED_NAMES if name in os.environ
}
_PROFILE_VALUES: dict[str, str] = {}


def _source(name: str) -> str:
    current = os.environ.get(name)
    if name in _PROFILE_VALUES and current == _PROFILE_VALUES[name]:
        return "profile"
    inherited = _INHERITED_PROVENANCE.get(name)
    if inherited is not None and current == inherited["value"]:
        return inherited["source"]
    if name in _INITIAL_ENV or (
        current is not None
        and (
            inherited is not None
            or name in _PROFILE_VALUES
            or (not name.startswith("VLLM_") and name != "NCCL_GRAPH_REGISTER")
        )
    ):
        return "environment"
    return "upstream_default"


def value_source(name: str) -> str:
    """Audit provenance of an audited variable: profile, environment or
    upstream_default. Diagnostics only; never resolve a setting from it."""
    return _source(name)


def _export_provenance() -> None:
    # Refresh at the final audit too, after upstream materializes its defaults.
    os.environ[_PROVENANCE_ENV] = json.dumps(
        {
            "version": 1,
            "values": {
                name: {"value": os.environ.get(name), "source": _source(name)}
                for name in _TRANSPORTED_NAMES
                if name in os.environ
            },
        },
        sort_keys=True,
    )


def has_qsa_capability(model_config: Any) -> bool:
    """The structure check of the registered model class, if any."""
    profile = get_revolta_model_profile(model_config)
    return profile is not None and profile.has_qsa_capability(model_config)


def all_visible_devices_sm70() -> bool:
    """Conservative early check, before EngineArgs applies its MTP defaults.

    Unknown/mixed visible devices retain upstream defaults; worker topology
    discovery belongs to the interconnect resolver. The supported NVIDIA
    platform uses NVML for capability queries before CUDA initialization.
    """
    from vllm.platforms import current_platform

    if not current_platform.is_cuda():
        return False
    count = current_platform.device_count()
    return count > 0 and all(
        current_platform.is_device_capability((7, 0), device_id=i) for i in range(count)
    )


def frontend_interconnect_mode(
    *,
    tensor_parallel_size: int,
    disable_custom_all_reduce: bool = False,
    device_ids: tuple[int, ...] = (),
) -> InterconnectMode:
    """Select frontend defaults from topology before worker P2P admission."""
    return (
        probe_frontend_interconnect(
            tensor_parallel_size=tensor_parallel_size,
            disable_custom_all_reduce=disable_custom_all_reduce,
            device_ids=device_ids,
        )
        or "pex_p2p"
    )


def probe_frontend_interconnect(
    *,
    tensor_parallel_size: int,
    disable_custom_all_reduce: bool = False,
    device_ids: tuple[int, ...] = (),
) -> InterconnectMode | None:
    """Leave a failed topology probe distinct from the PCIe profile fallback."""
    if disable_custom_all_reduce:
        return "no_p2p"
    requested = os.environ.get("VLLM_SM70_INTERCONNECT", "auto").strip().lower()
    if requested == "nccl" and tensor_parallel_size == 4:
        # Workers honor the override on TP4 only; elsewhere they still use the
        # custom all-reduce where the topology allows it.
        return "no_p2p"
    if requested == "nvlink" and device_ids:
        # A declared mesh takes the NVLink profile where auto could detect
        # one: local, single-replica TP4.
        return "nvlink"
    if requested == "auto" and device_ids:
        try:
            decision = _select_sm70_interconnect(device_ids, disable_custom_all_reduce)
        except Exception as error:
            # A failed NVLink probe cannot override an explicit PCIe opt-out.
            pcie_disabled = envs.VLLM_SM70_PCIE_SWITCH_CUSTOM_AR == "0"
            logger.warning_once(
                "SM70 frontend topology query failed (%s: %s). Using %s "
                "defaults. On hosts with more than four GPUs, set "
                "CUDA_DEVICE_ORDER=PCI_BUS_ID or select the intended GPUs "
                "with CUDA_VISIBLE_DEVICES.",
                type(error).__name__,
                str(error),
                "no_p2p" if pcie_disabled else "PCIe (pex_p2p)",
            )
            return "no_p2p" if pcie_disabled else None
        if decision.mode == "nvlink":
            return "nvlink"
        logger.warning_once(
            "Selected SM70 TP4 CUDA devices %s do not form a 6/6 direct NVLink "
            "mesh. Check CUDA_VISIBLE_DEVICES and nvidia-smi topo -m if NVLink "
            "was intended.",
            device_ids,
        )
        if decision.mode == "no_p2p":
            # Workers make the same choice and only ever narrow pex_p2p to
            # no_p2p, so this one is final.
            return "no_p2p"
        if (
            decision.mode == "pex_p2p"
            and envs.VLLM_SM70_PCIE_SWITCH_CUSTOM_AR == "auto"
        ):
            return "pex_p2p"
    # An explicit PEX override selects the communication policy but skips
    # the switch probe. Keep the lane at its standard size in that case.
    return None


def local_tp4_device_ids(parallel: "ParallelConfig") -> tuple[int, ...]:
    """Only local, single-replica TP4 has known placement in the frontend."""
    from vllm.platforms import current_platform

    if (
        parallel.tensor_parallel_size == 4
        and parallel.pipeline_parallel_size == 1
        and parallel.data_parallel_size == 1
        and parallel.nnodes == 1
        and parallel.distributed_executor_backend in (None, "mp")
        and current_platform.is_cuda()
        and current_platform.device_count() >= 4
        and all(
            current_platform.is_device_capability((7, 0), device_id=i) for i in range(4)
        )
    ):
        return (0, 1, 2, 3)
    return ()


def _select_sm70_interconnect(
    device_ids: tuple[int, ...], disable_custom_all_reduce: bool
) -> "_InterconnectDecision":
    from vllm.platforms import current_platform
    from vllm.platforms.interface import DeviceCapability
    from vllm.platforms.sm70_interconnect import _select_interconnect, _tp4_nvml_ids

    physical_ids = [
        current_platform.device_id_to_physical_device_id(i) for i in device_ids
    ]
    physical_ids = _tp4_nvml_ids(physical_ids)
    return _select_interconnect(
        len(physical_ids),
        DeviceCapability(7, 0),
        physical_ids,
        disable_custom_all_reduce,
    )


def _logged_interconnect_mode(
    mode: InterconnectMode, policy: str, disable_custom_all_reduce: bool = False
) -> str:
    """Distinguish the frontend NVLink candidate from worker admission, and
    say where a frontend no_p2p came from: the frontend never checks P2P."""
    requested = policy.strip().lower()
    if mode == "nvlink" and requested == "auto":
        return "nvlink (pending worker admission)"
    if mode == "no_p2p":
        if disable_custom_all_reduce:
            return "no_p2p (custom all-reduce disabled; P2P not checked)"
        if requested == "nccl":
            return "no_p2p (VLLM_SM70_INTERCONNECT=nccl; P2P not checked)"
        return "no_p2p (topology; P2P not checked)"
    if mode != "pex_p2p":
        return mode
    if requested == "pex":
        return mode
    if requested == "auto":
        return "auto (resolved by workers)"
    return "pending (resolved by workers)"


def has_nvfp4_weights(model_config: Any) -> bool:
    """Resolve ModelOpt formats from metadata, independent of checkpoint names."""
    method = getattr(model_config, "quantization", None)
    if method == "modelopt_fp4":
        return True
    if method != "modelopt_mixed":
        return False
    for owner in ("hf_config", "hf_text_config", "model_arch_config"):
        config = getattr(
            getattr(model_config, owner, None), "quantization_config", None
        )
        if not isinstance(config, dict):
            continue
        quant = config.get("quantization", config)
        if not isinstance(quant, dict):
            continue
        if str(quant.get("quant_algo", "")).upper() in ("NVFP4", "W4A16_NVFP4"):
            return True
        layers = quant.get("quantized_layers", {})
        if isinstance(layers, dict) and any(
            isinstance(info, dict)
            and str(info.get("quant_algo", "")).upper() in ("NVFP4", "W4A16_NVFP4")
            for info in layers.values()
        ):
            return True
    return False


def _apply_profile_defaults(defaults: dict[str, str]) -> None:
    for name, value in defaults.items():
        if name not in os.environ or _PROFILE_VALUES.get(name) == os.environ[name]:
            os.environ[name] = value
            _PROFILE_VALUES[name] = value
        elif name not in _PROFILE_VALUES and name not in _INHERITED_PROVENANCE:
            # Also recognize programmatic overrides supplied after import vllm
            # but before EngineArgs/VllmConfig construction.
            _INITIAL_ENV.setdefault(name, os.environ[name])
    _export_provenance()


def apply_revolta_allocator_default() -> None:
    """Set the allocator after connector selection and before worker startup."""
    from vllm.env_override import _default_nccl_graph_register

    names = ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")
    if any(name in os.environ for name in names):
        return
    for name in names:
        os.environ[name] = _PROFILE_VALUES[name] = "expandable_segments:True"
    _default_nccl_graph_register(os.environ)
    _export_provenance()


def apply_revolta_kernel_profile(kernel_config: Any, *, enabled: bool) -> None:
    """Apply only to unset fields; the config carries provenance to workers."""
    value = kernel_config.ple_disk_cascade
    source = kernel_config.ple_disk_cascade_source
    default = KERNEL_DEFAULTS["ple_disk_cascade"]
    if (source == "profile" and value != default) or (
        source == "upstream_default" and value is not True
    ):
        # Also recognize a programmatic override of a resolved config.
        kernel_config.ple_disk_cascade_source = "explicit"
    elif value is None or (enabled and source == "upstream_default"):
        kernel_config.ple_disk_cascade = default if enabled else True
        kernel_config.ple_disk_cascade_source = (
            "profile" if enabled else "upstream_default"
        )


def apply_revolta_int8_qsa_profile(
    config: "VllmConfig", *, enabled: bool
) -> dict[str, Any]:
    """Resolve the shared PCIe and NVLink INT8 reader default."""
    kernel = config.kernel_config
    value = kernel.sm70_qsa_paged_int8_h12
    if value is not None:
        return {"value": value, "source": "explicit"}
    value = (
        enabled
        and config.cache_config.cache_dtype == "int8"
        and config.parallel_config.decode_context_parallel_size == 2
        and config.use_v2_model_runner
    )
    kernel.sm70_qsa_paged_int8_h12 = value
    return {"value": value, "source": "profile" if value else "upstream_default"}


def apply_revolta_skinny_moe_profile(
    config: "VllmConfig", *, enabled: bool, skinny_moe: bool = False
) -> dict[str, Any]:
    """Keep NVFP4 experts on TurboMind, which NVFP4_DEFAULTS tunes, unless
    the model class asks for Skinny (skinny_moe)."""
    kernel = config.kernel_config
    value = kernel.sm70_skinny_moe
    if value is not None and "sm70_skinny_moe" not in kernel._profile_applied:
        return {"value": value, "source": "explicit"}
    # An explicitly selected backend keeps the kernels it asks for.
    if (
        enabled
        and kernel.moe_backend == "auto"
        and has_nvfp4_weights(config.model_config)
    ):
        kernel.sm70_skinny_moe = skinny_moe
        kernel._profile_applied = tuple(
            sorted({*kernel._profile_applied, "sm70_skinny_moe"})
        )
        return {"value": kernel.sm70_skinny_moe, "source": "profile"}
    return {"value": True, "source": "upstream_default"}


def _profile_filled(kernel: Any, name: str, value: Any) -> bool:
    if name not in kernel._profile_values:
        return False
    filled = kernel._profile_values[name]
    return type(filled) is type(value) and filled == value


def apply_kernel_defaults(
    kernel: Any, defaults: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    values = {}
    applied = set(kernel._profile_applied)
    for name, default in defaults.items():
        value = getattr(kernel, name)
        # None means not set. A value an earlier resolution of this config
        # filled in, and nobody changed since, is not the user's either.
        explicit = value is not None and not _profile_filled(kernel, name, value)
        if not explicit:
            setattr(kernel, name, default)
            applied.add(name)
            kernel._profile_values[name] = default
        values[name] = {
            "value": value if explicit else default,
            "source": (
                "explicit" if explicit else "profile" if default else "upstream_default"
            ),
        }
    kernel._profile_applied = tuple(sorted(applied))
    return values


PROFILE_KERNEL_FIELDS = (
    "sm70_hc_ll_async",
    "sm70_sparse_target_sampling",
    "sm70_qsa_device_history",
    "sm70_qsa_input_batch",
    "sm70_hc_down_fixed_order",
    "sm70_hc_single_copy",
    "sm70_qsa_paged_h6_dcp1",
    "sm70_qsa_prefill_page4",
)
"""Tri-state kernel fields that profiles fill through apply_kernel_defaults."""


def resolve_unset_kernel_fields(kernel: Any) -> None:
    """Turn the profile kernel fields that no profile set to False.

    A field whose value differs from what an earlier resolution filled in now
    holds the user's value: drop that record, so a later assignment that
    happens to equal the old filled value is still the user's."""
    applied = set(kernel._profile_applied)
    for name in PROFILE_KERNEL_FIELDS:
        value = getattr(kernel, name)
        if value is None:
            setattr(kernel, name, False)
            applied.add(name)
            kernel._profile_values[name] = False
        elif name in kernel._profile_values and not _profile_filled(
            kernel, name, value
        ):
            del kernel._profile_values[name]
            applied.discard(name)
    kernel._profile_applied = tuple(sorted(applied))


def apply_revolta_nvlink_kernel_profile(
    config: "VllmConfig",
) -> dict[str, dict[str, Any]]:
    return apply_kernel_defaults(config.kernel_config, {"sm70_hc_ll_async": True})


def apply_revolta_mtp_kernel_profile(
    config: "VllmConfig",
) -> dict[str, dict[str, Any]]:
    """Compact MTP target sampling, on every interconnect."""
    return apply_kernel_defaults(
        config.kernel_config, {"sm70_sparse_target_sampling": "device_top64"}
    )


def profile_audit(
    *,
    enabled: bool,
    interconnect_mode: InterconnectMode = "pex_p2p",
    disable_custom_all_reduce: bool = False,
    quantization: str | None = None,
    kernel_config: Any = None,
    config_values: dict[str, dict[str, Any]] | None = None,
    model_config: Any = None,
) -> str:
    """One JSON line, after upstream config policy has resolved its defaults."""

    values = {}
    names = (
        _ALL_AUDITED_NAMES
        if quantization in ("modelopt_fp4", "modelopt_mixed")
        else AUDITED_NAMES
    )
    profile = get_revolta_model_profile(model_config)
    if profile is not None and profile.audited_names(model_config):
        names = tuple(sorted(set(names) | set(profile.audited_names(model_config))))
    for name in names:
        value: str | None
        if name in os.environ:
            value = os.environ[name]
        elif name == "VLLM_SM70_QSA_INDEXER_CUBLAS":
            # The consumer's import-time default differs from envs' raw getter.
            value = "1"
        elif name in envs.environment_variables:
            raw = envs.environment_variables[name]()
            if isinstance(raw, bool):
                value = str(int(raw))
            else:
                value = str(raw) if raw is not None else None
        else:
            value = None
        values[name] = {"value": value, "source": _source(name)}
    _export_provenance()
    policy = os.environ.get("VLLM_SM70_INTERCONNECT", "auto")
    return json.dumps(
        {
            "enabled": enabled,
            "interconnect_mode": _logged_interconnect_mode(
                interconnect_mode, policy, disable_custom_all_reduce
            ),
            "interconnect_policy": policy,
            "quantization": quantization,
            "values": values,
            "kernel_config": (
                {
                    "ple_disk_cascade": {
                        "value": kernel_config.ple_disk_cascade,
                        "source": kernel_config.ple_disk_cascade_source,
                    }
                }
                if kernel_config is not None
                else {}
            ),
            **({"config_values": config_values} if config_values else {}),
        },
        default=asdict,
        sort_keys=True,
    )
