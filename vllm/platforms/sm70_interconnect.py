# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM70 interconnect policy shared by the frontend and workers."""

import os
from dataclasses import dataclass

from vllm import envs
from vllm.config.kernel import sm70_pcie_custom_ar_limits
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability

logger = init_logger(__name__)


def _tp4_nvml_ids(
    physical_ids: list[int], *, visible_ids: list[int] | None = None
) -> list[int]:
    """Resolve numeric subsets by PCI. Only workers have a visible ID table."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    order = os.environ.get("CUDA_DEVICE_ORDER")
    if order == "PCI_BUS_ID" or all(v.strip().startswith("GPU-") for v in visible):
        return physical_ids
    numeric = not order and all(v.strip().isdigit() for v in visible)
    if visible_ids is not None and not numeric:
        return physical_ids
    pci_by_id = current_platform.get_all_gpu_pci_bus_ids()
    if sorted(physical_ids) == sorted(pci_by_id):
        return physical_ids
    if not numeric:
        raise RuntimeError("cannot match unordered CUDA ordinals to NVML")

    from vllm.platforms.cuda_pci import cuda_pci_bus_ids, probe_cuda_pci_bus_ids
    from vllm.v1.executor.vllm_net_devices import normalize_pci

    if visible_ids is None:
        # The frontend knows placement only for local single-replica TP4.
        buses = probe_cuda_pci_bus_ids(list(range(len(physical_ids))))
    else:
        buses = cuda_pci_bus_ids([visible_ids.index(i) for i in physical_ids])
    nvml = {normalize_pci(bus): i for i, bus in pci_by_id.items()}
    indices = [nvml[normalize_pci(bus)] for bus in buses]
    if len(indices) != len(physical_ids) or len(set(indices)) != len(physical_ids):
        raise RuntimeError("CUDA ordinals did not map to distinct NVML devices")
    return indices


def _sm70_pcie_switch_tp4_mode(
    world_size: int,
    device_capability: DeviceCapability | None,
    physical_device_ids: list[int],
) -> bool:
    """Whether to treat four SM70 GPUs under one PCIe switch as fully connected.

    Upstream enables custom all-reduce for more than two GPUs only over an
    NVLink mesh. Four V100s whose every pair meets below a PCIe switch
    (nvidia-smi PIX/PXB) have working P2P, and there the SM70 TP4 push kernels
    beat NCCL for small graph-captured payloads. Other topologies, world sizes
    and architectures keep the upstream rule.
    """
    mode = envs.VLLM_SM70_PCIE_SWITCH_CUSTOM_AR
    if mode not in ("auto", "0", "1"):
        raise ValueError(
            f"VLLM_SM70_PCIE_SWITCH_CUSTOM_AR must be auto, 0 or 1, got {mode!r}"
        )
    if mode == "0":
        return False
    if (
        not current_platform.is_cuda()
        or world_size != 4
        or device_capability is None
        or (device_capability.major, device_capability.minor) != (7, 0)
    ):
        return False
    if mode == "1":
        return True
    return current_platform.is_pcie_switch_connected(physical_device_ids)


@dataclass(frozen=True)
class _InterconnectDecision:
    mode: str
    fully_connected: bool = False
    source: str = "upstream"
    nvml: str = "not queried"
    p2p: str = "not checked"
    reason: str = ""
    max_bytes: int = 0
    graph_only: bool = False
    hc_ll_requested: bool = False


def _select_interconnect(
    world_size: int,
    capability: DeviceCapability | None,
    physical_device_ids: list[int],
    disable_custom_all_reduce: bool,
) -> _InterconnectDecision:
    """Select a candidate policy; only _resolve_interconnect confirms P2P."""
    requested = envs.VLLM_SM70_INTERCONNECT
    if requested not in ("auto", "pex", "nccl", "nvlink"):
        raise ValueError(
            "VLLM_SM70_INTERCONNECT must be auto, pex, nccl or nvlink, "
            f"got {requested!r}"
        )
    scoped = (
        current_platform.is_cuda()
        and world_size == 4
        and capability == DeviceCapability(7, 0)
    )
    if scoped and (disable_custom_all_reduce or requested == "nccl"):
        return _InterconnectDecision(
            "no_p2p",
            source="disable-custom-all-reduce"
            if disable_custom_all_reduce
            else "env:nccl",
            reason="custom AR disabled by policy",
        )
    try:
        fully_connected = current_platform.is_fully_connected(physical_device_ids)
        nvml = f"NVLink={fully_connected}"
    except Exception as error:
        # A platform without NVML (CPU preflight, CI, a container that hides the
        # driver) cannot answer the query. Treat the group as not fully
        # connected, so no NVLink-only default is selected automatically; an
        # explicit pex/nvlink request still resolves below, where P2P stays
        # mandatory.
        fully_connected = False
        nvml = (
            "NVLink=query failed (explicit override)"
            if scoped and requested in ("pex", "nvlink")
            else "NVLink=query failed (assumed not connected)"
        )
        logger.info(
            "SM70 interconnect: the NVLink availability query failed (%s); "
            "assuming the GPUs are not fully connected.",
            type(error).__name__,
        )
    source = f"env:{requested}" if scoped and requested != "auto" else "auto"
    if scoped and requested == "nvlink":
        # Explicit escape hatch for unavailable NVML. P2P is still mandatory.
        return _InterconnectDecision("nvlink", True, source, nvml)
    if fully_connected and not (scoped and requested == "pex"):
        return _InterconnectDecision("nvlink", True, source, nvml)
    if (
        world_size == 2
        and capability == DeviceCapability(7, 0)
        and current_platform.is_cuda()
    ):
        if (
            not disable_custom_all_reduce
            and requested in ("auto", "pex")
            and (requested == "pex" or envs.VLLM_SM70_PCIE_SWITCH_CUSTOM_AR != "0")
            and envs.VLLM_SM70_TP4_PUSH_ALLREDUCE
        ):
            pex = current_platform.is_pcie_switch_connected(physical_device_ids)
            nvml += f"; PIX/PXB={pex}"
            if pex:
                return _InterconnectDecision(
                    "tp2_pex_p2p",
                    True,
                    f"env:{requested}" if requested != "auto" else "auto",
                    nvml,
                    max_bytes=sm70_pcie_custom_ar_limits()[0],
                    graph_only=True,
                )
        return _InterconnectDecision(
            "no_p2p",
            source=source,
            nvml=nvml,
            reason="TP2 PCIe push requires an enabled SM70 PIX/PXB pair",
        )
    if scoped:
        pex = requested == "pex" or _sm70_pcie_switch_tp4_mode(
            world_size, capability, physical_device_ids
        )
        if requested == "pex" or envs.VLLM_SM70_PCIE_SWITCH_CUSTOM_AR == "1":
            nvml += "; PIX/PXB=bypassed"
        elif envs.VLLM_SM70_PCIE_SWITCH_CUSTOM_AR == "0":
            nvml += "; PIX/PXB=disabled"
        else:
            nvml += f"; PIX/PXB={pex}"
        if pex:
            max_bytes, graph_only = sm70_pcie_custom_ar_limits()
            return _InterconnectDecision(
                "pex_p2p",
                True,
                source,
                nvml,
                max_bytes=max_bytes,
                graph_only=graph_only,
            )
    if (
        world_size == 8
        and capability == DeviceCapability(7, 0)
        and envs.VLLM_SM70_TP8_HIERARCHICAL_CUSTOM_AR
    ):
        return _InterconnectDecision("tp8_hierarchical", False, "upstream", nvml)
    if world_size == 2 and capability is not None and capability.major == 7:
        return _InterconnectDecision(
            "no_p2p",
            source=source,
            nvml=nvml,
            reason="custom AR is not used on two PCIe-only SM70 GPUs",
        )
    if world_size <= 2:
        return _InterconnectDecision("upstream", False, "upstream", nvml)
    return _InterconnectDecision(
        "no_p2p",
        source=source,
        nvml=nvml,
        reason="upstream excludes more than two PCIe-only GPUs",
    )
