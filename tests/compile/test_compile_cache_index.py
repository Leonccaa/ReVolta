# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The compile cache index (vllm_compile_cache.py) must survive a crash.

A process killed while writing the index used to leave a truncated file,
and the next start failed in ast.literal_eval.
"""

import os
import pathlib
from typing import Any

import pytest

from vllm.compilation.backends import CompilerManager
from vllm.config.utils import Range


class _NoopCompiler:
    name = "noop"

    def initialize_cache(self, **_: Any) -> None:
        pass


def _manager() -> CompilerManager:
    # Bypass __init__ so the test does not need a full CompilationConfig.
    mgr = CompilerManager.__new__(CompilerManager)
    mgr.cache = {}
    mgr.is_cache_updated = False
    mgr.compiler = _NoopCompiler()  # type: ignore[assignment]
    mgr.loaded_artifacts = {}
    return mgr


def test_index_round_trip(tmp_path):
    mgr = _manager()
    mgr.initialize_cache(str(tmp_path))
    mgr.cache[(Range(start=1, end=8), 0, "noop")] = "artifact_0"
    mgr.is_cache_updated = True
    mgr.save_to_file()

    assert sorted(os.listdir(tmp_path)) == ["vllm_compile_cache.py"]

    reloaded = _manager()
    reloaded.initialize_cache(str(tmp_path))
    assert reloaded.cache == {(Range(start=1, end=8), 0, "noop"): "artifact_0"}


def test_failed_write_keeps_previous_index(tmp_path, monkeypatch):
    mgr = _manager()
    mgr.initialize_cache(str(tmp_path))
    mgr.cache[(Range(start=1, end=8), 0, "noop")] = "old"
    mgr.is_cache_updated = True
    mgr.save_to_file()
    index = tmp_path / "vllm_compile_cache.py"
    before = index.read_text()

    # Interrupt the write after the data is on disk but before it is renamed
    # into place. A plain open(..., "w") would already have truncated the
    # index at this point.
    def fail_rename(self, target):
        raise KeyboardInterrupt

    monkeypatch.setattr(pathlib.Path, "rename", fail_rename)
    mgr.cache[(Range(start=1, end=8), 0, "noop")] = "new"
    with pytest.raises(KeyboardInterrupt):
        mgr.save_to_file()

    assert index.read_text() == before


def test_truncated_index_is_ignored(tmp_path):
    (tmp_path / "vllm_compile_cache.py").write_text("{   ((1, 8), 0, 'noop'): 'arti")
    mgr = _manager()
    mgr.initialize_cache(str(tmp_path))
    assert mgr.cache == {}
