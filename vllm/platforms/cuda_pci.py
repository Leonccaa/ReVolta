# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read PCI addresses in CUDA order. Also run standalone before workers fork."""

import ctypes
import subprocess
import sys


def cuda_pci_bus_ids(ordinals: list[int]) -> list[str]:
    driver = ctypes.CDLL("libcuda.so.1")
    if status := driver.cuInit(0):
        raise RuntimeError(f"cuInit failed with CUDA error {status}")
    buses = []
    device = ctypes.c_int()
    bus = ctypes.create_string_buffer(32)
    for ordinal in ordinals:
        if status := driver.cuDeviceGet(ctypes.byref(device), ordinal):
            raise RuntimeError(f"cuDeviceGet failed with CUDA error {status}")
        if status := driver.cuDeviceGetPCIBusId(bus, len(bus), device):
            raise RuntimeError(f"cuDeviceGetPCIBusId failed with CUDA error {status}")
        buses.append(bus.value.decode("ascii"))
    return buses


def probe_cuda_pci_bus_ids(ordinals: list[int]) -> list[str]:
    # Inherit CUDA visibility and ordering without initializing the parent.
    result = subprocess.run(
        [sys.executable, __file__, *map(str, ordinals)],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if result.returncode:
        reason = result.stderr.strip().splitlines()
        raise RuntimeError(
            reason[-1] if reason else f"probe exited {result.returncode}"
        )
    return result.stdout.split()


if __name__ == "__main__":
    print(*cuda_pci_bus_ids([int(arg) for arg in sys.argv[1:]]))
