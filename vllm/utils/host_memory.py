# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host memory registration for CUDA DMA transfers.

The register/unregister helpers follow vLLM #70550: a failed
``cudaHostRegister`` or ``cudaHostUnregister`` leaves its error pending on
the thread, and the next unrelated kernel launch check raises it as its own
failure. Every caller goes through these helpers so that the error is cleared
in one place. ReVolta clears it through the CUDA runtime PyTorch has loaded
(``clear_torch_cuda_last_error``), the same runtime ``torch.cuda.cudart()``
registers with.
"""

import torch

from vllm.distributed.device_communicators.cuda_wrapper import (
    clear_torch_cuda_last_error,
)


def register_host_range(ptr: int, nbytes: int, flags: int = 0) -> int:
    """Register a host range; return the error code, clearing it on failure
    so the next kernel launch check does not raise it."""
    err = torch.cuda.cudart().cudaHostRegister(ptr, nbytes, flags).value
    if err != 0:
        clear_torch_cuda_last_error()
    return err


def unregister_host_range(ptr: int) -> int:
    """Unregister a range from register_host_range; return the error code."""
    err = torch.cuda.cudart().cudaHostUnregister(ptr).value
    if err != 0:
        clear_torch_cuda_last_error()
    return err
