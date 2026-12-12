# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import builtins
import ctypes
import io
import shutil
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from vllm.distributed.device_communicators import cuda_wrapper as wrapper
from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
from vllm.utils.system_utils import find_loaded_library


def mock_maps(monkeypatch, paths):
    maps = "0000-1000 r-xp 0000 00:00 0 [heap]\n" + "".join(
        f"1000-2000 r-xp 0000 00:00 1 {path}\n" for path in paths
    )
    real_open = builtins.open

    def open_file(path, *args, **kwargs):
        if path == "/proc/self/maps":
            return io.StringIO(maps)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", open_file)


@pytest.mark.parametrize(
    "lib_name,filename",
    [
        ("libcudart", "libcudart.so.12"),
        ("libcudart", "libcudart-abc123.so.11.0"),
        ("libamdhip64", "libamdhip64.so.6"),
        ("cumem_allocator", "cumem_allocator.abi3.so"),
    ],
)
def test_loaded_library_matches_filename(monkeypatch, lib_name, filename):
    expected = f"/runtime/{filename}"
    mock_maps(
        monkeypatch,
        [f"/stubs/{lib_name}_stub.so", f"/contains/{lib_name}/other.so", expected],
    )
    assert find_loaded_library(lib_name) == expected


@pytest.mark.parametrize(
    "paths",
    [[], ["/stubs/libcudart_stub.so"], ["/contains/libcudart/other.so"]],
)
def test_no_real_loaded_library(monkeypatch, paths):
    mock_maps(monkeypatch, paths)
    assert find_loaded_library("libcudart") is None


@pytest.mark.parametrize("env_fallback", [False, True])
def test_cudart_ignores_loaded_partial_stub(tmp_path, monkeypatch, env_fallback):
    """Load a real partial ELF, then put it first in deterministic maps order.

    Mapping addresses depend on ASLR, so loading the stub first alone does not
    reliably reproduce the bug. No CUDA function is called in this test.
    """
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("a C compiler is required for the partial runtime fixture")
    assert compiler is not None
    paths = Path("/proc/self/maps").read_text().splitlines()
    runtime = next(
        (
            line[line.index("/") :].strip()
            for line in paths
            if "/" in line
            and Path(line[line.index("/") :].strip()).name.startswith("libcudart.so.")
        ),
        None,
    )
    if runtime is None:
        pytest.skip("requires torch's CUDA runtime library, but no GPU")
    assert runtime is not None
    source = tmp_path / "stub.c"
    source.write_text(
        "int cudaSetDevice(int device) { return 0; }\n"
        "int cudaDeviceSynchronize(void) { return 0; }\n"
    )
    stub_path = str(tmp_path / "libcudart_stub.so")
    subprocess.run(
        [compiler, "-shared", "-fPIC", str(source), "-o", stub_path], check=True
    )
    stub = ctypes.CDLL(stub_path)
    assert hasattr(stub, "cudaSetDevice")
    assert not hasattr(stub, "cudaDeviceReset")
    mock_maps(monkeypatch, [stub_path] if env_fallback else [stub_path, runtime])
    monkeypatch.setattr(wrapper.torch.version, "cuda", None)
    monkeypatch.setattr(wrapper.envs, "VLLM_CUDART_SO_PATH", runtime)
    # Isolate the class caches without changing any other process's state.
    monkeypatch.setattr(CudaRTLibrary, "path_to_library_cache", {})
    monkeypatch.setattr(CudaRTLibrary, "handle_to_dict_mapping", {})
    lib = CudaRTLibrary()
    assert lib.lib._name == runtime
    assert set(lib.funcs) == {func.name for func in lib.exported_functions}


@pytest.mark.parametrize("soname_available", [True, False])
def test_cudart_default_runtime(monkeypatch, request, soname_available):
    soname = "libcudart.so.12"
    torchvision_path = "/torchvision.libs/libcudart-abc123.so.12"
    torch_runtime = Mock(_handle=1)
    torchvision_runtime = Mock(_handle=2)
    torch_path = "/torch/lib/libcudart.so.12"
    torch_runtime_by_path = Mock(_handle=1)

    def open_library(name, mode=ctypes.DEFAULT_MODE):
        if name == soname:
            assert mode == wrapper.os.RTLD_NOLOAD
            if not soname_available:
                raise OSError("runtime not loaded by soname")
            return torch_runtime
        assert mode == ctypes.DEFAULT_MODE
        if name == torch_path:
            return torch_runtime_by_path
        assert name == torchvision_path
        return torchvision_runtime

    load = Mock(side_effect=open_library)
    find = Mock(return_value=torchvision_path)
    monkeypatch.setattr(wrapper.torch.version, "cuda", "12.8")
    monkeypatch.setattr(wrapper.ctypes, "CDLL", load)
    monkeypatch.setattr(wrapper, "find_loaded_library", find)
    monkeypatch.setattr(CudaRTLibrary, "path_to_library_cache", {})
    monkeypatch.setattr(CudaRTLibrary, "handle_to_dict_mapping", {})
    wrapper._load_torch_cudart.cache_clear()
    request.addfinalizer(wrapper._load_torch_cudart.cache_clear)

    explicit = CudaRTLibrary(torchvision_path)
    assert explicit.lib is torchvision_runtime
    load.assert_called_once_with(torchvision_path)
    find.assert_not_called()

    automatic = CudaRTLibrary()
    load.assert_called_with(soname, mode=wrapper.os.RTLD_NOLOAD)
    if soname_available:
        assert automatic.lib is torch_runtime
        assert automatic.funcs["cudaMalloc"] is torch_runtime.cudaMalloc
        assert automatic.funcs["cudaMalloc"] is not explicit.funcs["cudaMalloc"]
        find.assert_not_called()
        assert CudaRTLibrary().funcs is automatic.funcs
        assert load.call_count == 2
        # Another CDLL object for the same loaded library shares the bindings.
        by_path = CudaRTLibrary(torch_path)
        assert by_path.lib is not torch_runtime
        assert by_path.funcs is automatic.funcs
    else:
        assert automatic.lib is torchvision_runtime
        assert automatic.funcs is explicit.funcs
        find.assert_called_once_with("libcudart")
    for function in CudaRTLibrary.exported_functions:
        assert automatic.funcs[function.name].argtypes == function.argtypes
        assert automatic.funcs[function.name].restype == function.restype
