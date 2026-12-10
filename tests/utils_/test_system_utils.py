# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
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


def test_malloc_mmap_threshold_refuses_what_a_c_int_cannot_hold(monkeypatch):
    monkeypatch.delenv("MALLOC_MMAP_THRESHOLD_", raising=False)
    with pytest.raises(ValueError, match="VLLM_WORKER_MALLOC_MMAP_THRESHOLD"):
        set_malloc_mmap_threshold(1 << 32)
