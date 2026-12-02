# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ViT attention backend choice when the FA2 library does not suit the card."""

import importlib.machinery
import sys
import types
from unittest.mock import patch

import pytest
import torch

# CUDA platform module imports the compiled extension; stub it on CPU hosts.
sys.modules.setdefault("vllm._C", types.ModuleType("vllm._C"))

# Likewise a placeholder FA2 library, so the flash-attn package imports.
_fa2 = types.ModuleType("vllm.vllm_flash_attn._vllm_fa2_C")
_fa2.__spec__ = importlib.machinery.ModuleSpec(_fa2.__name__, None, origin="/fake")
sys.modules.setdefault(_fa2.__name__, _fa2)

from vllm.platforms import current_platform  # noqa: E402
from vllm.platforms.cuda import CudaPlatform  # noqa: E402
from vllm.platforms.interface import DeviceCapability  # noqa: E402
from vllm.v1.attention.backends.registry import AttentionBackendEnum  # noqa: E402
from vllm.vllm_flash_attn import flash_attn_interface as fa  # noqa: E402

# What the FA2 library on disk is, as seen at the library loading boundary.
SM70_FORK = "sm70_fork"  # library registers the SM70 fork operator
UPSTREAM = "upstream"  # library without that operator (upstream / sm75 build)
MISSING = "missing"  # no library installed for this card


def _select(cc, library, explicit=None):
    ops = types.SimpleNamespace()
    if library == SM70_FORK:
        setattr(ops, fa._FA2_SM70_FORK_OP, object())
    path = None if library == MISSING else "/fake/_vllm_fa2_C.so"
    capability = DeviceCapability(*cc)
    with (
        patch.object(CudaPlatform, "get_device_capability", return_value=capability),
        patch.object(fa, "FA2_AVAILABLE", True),
        patch.object(fa, "_fa2_library_path", return_value=path),
        patch.object(fa, "_fa2_loaded_capability", cc),  # already loaded
        patch.object(
            current_platform, "has_device_capability", return_value=cc >= (7, 5)
        ),
        patch.object(
            current_platform, "get_device_capability", return_value=capability
        ),
        patch.object(torch.accelerator, "current_device_index", return_value=0),
        patch.object(torch.ops, "_vllm_fa2_C", ops, create=True),
    ):
        return CudaPlatform.get_vit_attn_backend(72, torch.float16, backend=explicit)


@pytest.mark.parametrize(
    "cc,library",
    [((8, 6), SM70_FORK), ((7, 5), MISSING)],
)
def test_fa2_unsuitable_uses_sdpa(cc, library):
    assert _select(cc, library) == AttentionBackendEnum.TORCH_SDPA


@pytest.mark.parametrize(
    "cc,library",
    [((8, 6), UPSTREAM), ((7, 5), UPSTREAM)],
)
def test_fa2_suitable_keeps_flash_attn(cc, library):
    # Reverse check: a library built for this card is not replaced.
    assert _select(cc, library) == AttentionBackendEnum.FLASH_ATTN


def test_v100_uses_sdpa():
    assert _select((7, 0), SM70_FORK) == AttentionBackendEnum.TORCH_SDPA


def test_explicit_backend_kept():
    backend = _select((8, 6), SM70_FORK, explicit=AttentionBackendEnum.FLASH_ATTN)
    assert backend == AttentionBackendEnum.FLASH_ATTN
