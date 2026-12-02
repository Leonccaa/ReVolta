# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ViT attention backend choice when the FA2 library is SM70-only."""

import sys
import types
from unittest.mock import MagicMock, patch

import pytest
import torch

# CUDA platform module imports the compiled extension; stub it on CPU hosts.
sys.modules.setdefault("vllm._C", types.ModuleType("vllm._C"))

from vllm.platforms.cuda import CudaPlatform  # noqa: E402
from vllm.platforms.interface import DeviceCapability  # noqa: E402
from vllm.v1.attention.backends.registry import AttentionBackendEnum  # noqa: E402

INTERFACE = "vllm.vllm_flash_attn.flash_attn_interface"


def _select(monkeypatch, cc, sm70_only, explicit=None):
    helper = MagicMock(return_value=sm70_only)
    # The flash-attn package cannot be imported on a CPU host; fake it.
    interface = types.SimpleNamespace(fa2_library_is_sm70_only=helper)
    package = types.ModuleType("vllm.vllm_flash_attn")
    monkeypatch.setitem(sys.modules, "vllm.vllm_flash_attn", package)
    monkeypatch.setitem(sys.modules, INTERFACE, interface)
    with patch.object(
        CudaPlatform, "get_device_capability", return_value=DeviceCapability(*cc)
    ):
        backend = CudaPlatform.get_vit_attn_backend(72, torch.float16, backend=explicit)
    return backend, helper


@pytest.mark.parametrize("cc", [(8, 6), (12, 0)])
def test_non_sm70_card_with_sm70_only_fa2_uses_sdpa(monkeypatch, cc):
    backend, _ = _select(monkeypatch, cc, sm70_only=True)
    assert backend == AttentionBackendEnum.TORCH_SDPA


@pytest.mark.parametrize("cc", [(8, 6), (12, 0)])
def test_non_sm70_card_with_covering_fa2_keeps_flash_attn(monkeypatch, cc):
    # Reverse check: a library built for this card is not replaced.
    backend, _ = _select(monkeypatch, cc, sm70_only=False)
    assert backend == AttentionBackendEnum.FLASH_ATTN


def test_v100_unchanged(monkeypatch):
    backend, helper = _select(monkeypatch, (7, 0), sm70_only=True)
    assert backend == AttentionBackendEnum.TORCH_SDPA
    helper.assert_not_called()


def test_explicit_backend_unchanged(monkeypatch):
    backend, helper = _select(
        monkeypatch, (8, 6), sm70_only=True, explicit=AttentionBackendEnum.FLASH_ATTN
    )
    assert backend == AttentionBackendEnum.FLASH_ATTN
    helper.assert_not_called()
