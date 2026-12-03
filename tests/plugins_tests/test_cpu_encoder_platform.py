# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import Mock

import vllm.platforms as platforms
from vllm.config import CUDAGraphMode, DeviceConfig, ECTransferConfig, VllmConfig
from vllm.platforms.cpu import CpuPlatform
from vllm.utils.import_utils import resolve_obj_by_qualname

CPU = "vllm.platforms.cpu.CpuPlatform"
CUDA = "vllm.platforms.cuda.CudaPlatform"


def test_empty_wheel_without_accelerators_selects_cpu(monkeypatch):
    monkeypatch.delenv("VLLM_TARGET_DEVICE", raising=False)
    monkeypatch.setattr(platforms, "load_plugins_by_group", lambda _: {})
    monkeypatch.setattr(platforms, "builtin_platform_plugins", {})
    monkeypatch.setattr(
        platforms,
        "vllm_version_matches_substr",
        lambda fragment: fragment in "0.2.2+empty",
    )

    assert platforms.resolve_current_platform_cls_qualname() == CPU


def test_cpu_target_overrides_cuda_detection(monkeypatch):
    probe_cuda = Mock(return_value=CUDA)
    monkeypatch.delenv("VLLM_TARGET_DEVICE", raising=False)
    monkeypatch.setattr(platforms, "_is_amd_zen_cpu", lambda: False)
    monkeypatch.setattr(platforms, "load_plugins_by_group", lambda _: {})
    monkeypatch.setattr(
        platforms,
        "builtin_platform_plugins",
        {"cuda": probe_cuda},
    )
    monkeypatch.setattr(platforms, "vllm_version_matches_substr", lambda _: False)
    assert platforms.resolve_current_platform_cls_qualname() == CUDA

    probe_cuda.reset_mock()
    monkeypatch.setenv("VLLM_TARGET_DEVICE", "cpu")
    assert platforms.resolve_current_platform_cls_qualname() == CPU
    probe_cuda.assert_not_called()


def test_cpu_encoder_selects_native_free_worker(monkeypatch):
    monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
    monkeypatch.setattr(platforms, "_current_platform", CpuPlatform())
    config = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        ec_transfer_config=ECTransferConfig(
            ec_connector="ECExampleConnector", ec_role="ec_producer"
        ),
    )
    worker_cls = resolve_obj_by_qualname(config.parallel_config.worker_cls)
    assert worker_cls.__name__ == "CPUEncoderWorker"
    assert config.use_v2_model_runner
    assert not config.scheduler_config.async_scheduling
    assert config.compilation_config.cudagraph_mode == CUDAGraphMode.NONE
