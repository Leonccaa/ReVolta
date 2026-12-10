# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from vllm.utils.system_utils import (
    _maybe_force_spawn,
    set_malloc_mmap_threshold,
    unique_filepath,
)


def test_unique_filepath():
    temp_dir = tempfile.mkdtemp()
    path_fn = lambda i: Path(temp_dir) / f"file_{i}.txt"
    paths = set()
    for i in range(10):
        path = unique_filepath(path_fn)
        path.write_text("test")
        paths.add(path)
    assert len(paths) == 10
    assert len(list(Path(temp_dir).glob("*.txt"))) == 10


def test_numa_bind_forces_spawn(monkeypatch):
    monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
    monkeypatch.setattr("sys.argv", ["vllm", "serve", "--numa-bind"])
    _maybe_force_spawn()
    assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"


def test_malloc_mmap_threshold_keeps_zero_and_operator_settings(monkeypatch):
    monkeypatch.delenv("MALLOC_MMAP_THRESHOLD_", raising=False)
    assert not set_malloc_mmap_threshold(0)
    monkeypatch.setenv("MALLOC_MMAP_THRESHOLD_", "131072")
    assert not set_malloc_mmap_threshold(1 << 20)


_MMAP_PROBE = """
import ctypes, sys
from vllm.utils.system_utils import set_malloc_mmap_threshold

class Info(ctypes.Structure):
    _fields_ = [(n, ctypes.c_size_t) for n in (
        "arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks", "fsmblks",
        "uordblks", "fordblks", "keepcost")]

libc = ctypes.CDLL("libc.so.6")
libc.mallinfo2.restype = Info
libc.malloc.restype = ctypes.c_void_p
assert set_malloc_mmap_threshold(1 << 20)
before = libc.mallinfo2().hblks
small = libc.malloc(512 << 10)
after_small = libc.mallinfo2().hblks
large = libc.malloc(2 << 20)
after_large = libc.mallinfo2().hblks
print(after_small - before, after_large - after_small)
"""


def _glibc_version() -> tuple[int, ...]:
    try:
        name = os.confstr("CS_GNU_LIBC_VERSION") or ""
    except (AttributeError, OSError, ValueError):  # not glibc (musl, macOS)
        return ()
    _, _, version = name.partition(" ")
    try:
        return tuple(int(part) for part in version.split("."))
    except ValueError:
        return ()


@pytest.mark.skipif(_glibc_version() < (2, 33), reason="glibc 2.33+ (mallinfo2)")
def test_malloc_mmap_threshold_maps_large_allocations():
    """Above the threshold an allocation gets its own mapping (returned to
    the system when freed); below it, it stays in the heap."""
    env = {k: v for k, v in os.environ.items() if k != "MALLOC_MMAP_THRESHOLD_"}
    out = subprocess.run(
        [sys.executable, "-c", _MMAP_PROBE],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert out == ["0", "1"]
