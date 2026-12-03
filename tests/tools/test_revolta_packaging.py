# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regressions for distribution identity and lossless debug splitting."""

import ast
import importlib.util
import os
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import regex as re

ROOT = Path(os.getenv("REVOLTA_SOURCE_ROOT") or Path(__file__).resolve().parents[2])


def load_setup_function(name, *dependencies, **scope):
    tree = ast.parse((ROOT / "setup.py").read_text())
    nodes: list[ast.stmt] = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in (name, *dependencies)
    ]
    assert nodes, f"setup.py is missing {name}"
    exec(compile(ast.Module(nodes, type_ignores=[]), "setup.py", "exec"), scope)
    return scope[name]


@pytest.mark.parametrize(
    ("override", "skip_suffix", "no_device", "expected"),
    [
        (None, True, False, "0.2.0"),
        (None, False, False, "0.2.0+precompiled"),
        ("0.2.0rc15+local.g0123456789", True, False, "0.2.0rc15+local.g0123456789"),
        (None, True, True, "0.2.0"),
    ],
)
def test_release_version_and_generated_stamp_agree(
    monkeypatch, tmp_path, override, skip_suffix, no_device, expected
):
    from setuptools_scm import get_version

    monkeypatch.chdir(tmp_path)
    (tmp_path / "vllm").mkdir()
    monkeypatch.delenv("SETUPTOOLS_SCM_PRETEND_VERSION", raising=False)
    monkeypatch.delenv("SETUPTOOLS_SCM_PRETEND_VERSION_FOR_REVOLTA", raising=False)
    monkeypatch.delenv("VLLM_VERSION_OVERRIDE", raising=False)
    commit = "0123456789abcdef0123456789abcdef01234567"
    monkeypatch.setenv("VLLM_BUILD_COMMIT", commit)
    if override:
        monkeypatch.setenv("VLLM_VERSION_OVERRIDE", override)

    fn = load_setup_function(
        "get_vllm_version",
        "write_vllm_version",
        os=os,
        get_version=get_version,
        envs=SimpleNamespace(VLLM_SKIP_PRECOMPILED_VERSION_SUFFIX=skip_suffix),
        USE_PRECOMPILED_EXTENSIONS=True,
        _no_device=lambda: no_device,
        _is_cuda=lambda: True,
    )
    assert fn() == expected
    stamp = runpy.run_path(str(tmp_path / "vllm/_version.py"))
    assert stamp["__version__"] == expected
    assert stamp["__commit_id__"] == commit


def test_distribution_name_and_command():
    import tomllib

    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["name"] == "revolta"
    assert project["scripts"]["vllm"] == "vllm.entrypoints.cli.main:main"


def test_docker_explicit_release_version_is_exact():
    source = (ROOT / "docker/Dockerfile").read_text()
    assert 'export VLLM_VERSION_OVERRIDE="${SETUPTOOLS_SCM_PRETEND_VERSION}"' in source


def test_sm70_image_skips_unsupported_cubin_prefetch():
    source = (ROOT / "docker/Dockerfile").read_text()
    assert "Skipping unsupported FlashInfer cubin prefetch for SM70" in source


def test_metadata_prefers_revolta():
    from vllm import version

    with patch(
        "vllm.version.distribution",
        return_value=SimpleNamespace(locate_file=lambda _: version.__file__),
    ) as lookup:
        assert version.get_distribution_name() == "revolta"
        lookup.assert_called_once_with("revolta")


def test_metadata_selects_encoder_source(monkeypatch, tmp_path):
    from vllm import version

    source = tmp_path / "encoder" / "vllm" / "version.py"
    main_source = tmp_path / "main" / "vllm" / "version.py"

    def distribution(name):
        if name == "revolta":
            return SimpleNamespace(locate_file=lambda _: main_source)
        assert name == "revolta-encoder"
        return SimpleNamespace(locate_file=lambda _: source)

    monkeypatch.setattr(version, "__file__", str(source))
    monkeypatch.setattr(version, "distribution", distribution)
    assert version.get_distribution_name() == "revolta-encoder"


def test_metric_compatibility_survives_version_reset():
    from vllm import version

    with patch("vllm.version.__version_tuple__", (0, 1, 0)):
        assert version._prev_minor_version_was("1.4")
        assert not version._prev_minor_version_was("0.0")
        assert version._prev_minor_version() == "1.4"


def test_gguf_target_disabled_by_default(monkeypatch):
    monkeypatch.delenv("VLLM_BUILD_GGUF", raising=False)
    monkeypatch.delenv("CMAKE_ARGS", raising=False)
    fn = load_setup_function("build_gguf", os=os, re=re)
    assert not fn()
    monkeypatch.setenv("VLLM_BUILD_GGUF", "ON")
    assert fn()
    monkeypatch.setenv("CMAKE_ARGS", "-DVLLM_BUILD_GGUF:BOOL=OFF")
    assert not fn()
    source = (ROOT / "CMakeLists.txt").read_text()
    assert (
        'option(VLLM_BUILD_GGUF "Build the unsupported GGUF extension" OFF)' in source
    )


def test_gguf_missing_does_not_break_normal_imports():
    # Fail even if a base image happens to contain the optional extension.
    code = """
import sys
class MissingGGUF:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "vllm._C_gguf":
            raise ModuleNotFoundError(fullname)
sys.meta_path.insert(0, MissingGGUF())
import vllm
import vllm.entrypoints.cli.main
from vllm.model_executor.layers.quantization.gguf_native import native_available
assert not native_available()
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_serve_help_without_gpu():
    subprocess.run(
        [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", "--help"],
        check=True,
        stdout=subprocess.DEVNULL,
        timeout=90,
    )


def test_cli_does_not_construct_excluded_runtime_config():
    from dataclasses import dataclass, field

    from vllm.engine.arg_utils import get_kwargs

    def requires_hardware():
        raise RuntimeError("runtime factory must not run while building CLI arguments")

    @dataclass
    class Example:
        selected: int = 42
        runtime: str = field(default_factory=requires_hardware)

    kwargs = get_kwargs(Example, exclude_fields=("runtime",))
    assert set(kwargs) == {"selected"}
    assert kwargs["selected"]["default"] == 42
    # Exclusions must be part of the cache key.
    with pytest.raises(RuntimeError, match="runtime factory"):
        get_kwargs(Example)


def test_split_debug_preserves_sections_and_record(tmp_path):
    from wheel.wheelfile import WheelFile

    path = ROOT / "tools/wheel_debug.py"
    assert path.is_file()
    spec = importlib.util.spec_from_file_location("wheel_debug", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = tmp_path / "example.c"
    source.write_text('const char *message = "hello"; int answer(void) {return 42;}\n')
    library = tmp_path / "original.so"
    subprocess.run(["cc", "-g", "-shared", "-fPIC", source, "-o", library], check=True)
    # Include a fatbin-shaped section so all five required sections are exercised.
    fatbin = tmp_path / "fatbin"
    fatbin.write_bytes(b"cuda section fixture")
    subprocess.run(
        ["objcopy", "--add-section", f".nv_fatbin={fatbin}", library], check=True
    )
    unpacked = tmp_path / "unpacked"
    (unpacked / "vllm").mkdir(parents=True)
    executable = unpacked / "vllm/vllm-rs"
    executable.write_bytes(b"executable fixture")
    executable.chmod(0o755)
    import shutil

    shutil.copy2(library, unpacked / "vllm/example.so")
    metadata = unpacked / "revolta-0.1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: revolta\nVersion: 0.1.0\n"
    )
    (metadata / "WHEEL").write_text(
        "Wheel-Version: 1.0\nTag: cp312-cp312-linux_x86_64\n"
    )
    wheel = tmp_path / "revolta-0.1.0-cp312-cp312-linux_x86_64.whl"
    with WheelFile(wheel, "w") as output:
        output.write_files(unpacked)
    report = module.strip_wheel(wheel, tmp_path / "debug")
    assert all(report["libraries"]["vllm/example.so"].values())
    # WheelFile validates every member against the regenerated RECORD.
    with WheelFile(wheel) as result:
        assert (result.getinfo("vllm/vllm-rs").external_attr >> 16) & 0o111
        result.extractall(tmp_path / "stripped")
    stripped = tmp_path / "stripped/vllm/example.so"
    original_times = (library.stat().st_mtime_ns, stripped.stat().st_mtime_ns)
    module.verify(library, stripped)
    assert (library.stat().st_mtime_ns, stripped.stat().st_mtime_ns) == original_times
    subprocess.run(["objcopy", "--remove-section", ".nv_fatbin", stripped], check=True)
    with pytest.raises(ValueError, match="Runtime sections changed"):
        module.verify(library, stripped)
