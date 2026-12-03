# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes as ct
import hashlib
import os
import sys
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

LLAMA_CPP_BUILD = "b12931"

# By-value ABI from llama.cpp b12931 (cdaf1d9e87), include/llama.h and
# tools/mtmd/mtmd.h. Recheck both structures and function signatures on upgrade.
# Use native alignment on Linux x86_64 and macOS arm64.
_Ptr = ct.c_void_p
_Progress = ct.CFUNCTYPE(ct.c_bool, ct.c_float, _Ptr)
_Eval = ct.CFUNCTYPE(ct.c_bool, _Ptr, ct.c_bool, _Ptr)


class _ModelParams(ct.Structure):
    _fields_ = [
        ("devices", _Ptr),
        ("tensor_buft_overrides", _Ptr),
        ("n_gpu_layers", ct.c_int32),
        ("split_mode", ct.c_int),
        ("load_mode", ct.c_int),
        ("lazy_mode", ct.c_int),
        ("main_gpu", ct.c_int32),
        ("tensor_split", ct.POINTER(ct.c_float)),
        ("progress_callback", _Progress),
        ("progress_callback_user_data", _Ptr),
        ("kv_overrides", _Ptr),
        ("vocab_only", ct.c_bool),
        ("check_tensors", ct.c_bool),
        ("use_extra_bufts", ct.c_bool),
        ("no_host", ct.c_bool),
        ("no_alloc", ct.c_bool),
        ("load_mtp", ct.c_bool),
    ]


class _ContextParams(ct.Structure):
    _fields_ = [
        ("use_gpu", ct.c_bool),
        ("device", _Ptr),
        ("print_timings", ct.c_bool),
        ("n_threads", ct.c_int),
        ("image_marker", ct.c_char_p),
        ("media_marker", ct.c_char_p),
        ("flash_attn_type", ct.c_int),
        ("warmup", ct.c_bool),
        ("image_min_tokens", ct.c_int),
        ("image_max_tokens", ct.c_int),
        ("cb_eval", _Eval),
        ("cb_eval_user_data", _Ptr),
        ("batch_max_tokens", ct.c_int32),
        ("progress_callback", _Progress),
        ("progress_callback_user_data", _Ptr),
    ]


class _Text(ct.Structure):
    _fields_ = [
        ("text", ct.c_char_p),
        ("text_len", ct.c_size_t),
        ("add_special", ct.c_bool),
        ("parse_special", ct.c_bool),
    ]


def file_sha256(path: Path) -> bytes:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.digest()


def _bind(lib: ct.CDLL, name: str, result, *args) -> None:
    function = getattr(lib, name)
    function.restype = result
    function.argtypes = args


class MediaEncodingError(RuntimeError):
    """An individual media item could not produce usable embeddings."""


class MtmdLibrary:
    def __init__(self) -> None:
        try:
            package = import_module("revolta_mtmd_libs")
        except ImportError as exc:
            raise RuntimeError(
                'The mtmd backend requires pip install "revolta-encoder[mtmd]".'
            ) from exc
        if package.LLAMA_CPP_BUILD != LLAMA_CPP_BUILD:
            raise RuntimeError(
                f"mtmd requires llama.cpp {LLAMA_CPP_BUILD}, "
                f"found {package.LLAMA_CPP_BUILD}."
            )

        directory = package.lib_dir()
        manifest = package.manifest()
        metal = sys.platform == "darwin"
        suffix = ".1.dylib" if metal else ".so.1"
        core = [f"lib{name}{suffix}" for name in ("mtmd", "llama", "ggml", "ggml-base")]
        for name in core:
            if name not in manifest:
                raise RuntimeError(f"Missing mtmd library in the manifest: {name}")
        for name, expected in manifest.items():
            path = directory / name
            if not path.is_file():
                raise RuntimeError(f"Missing mtmd library: {name}")
            if file_sha256(path).hex() != expected:
                raise RuntimeError(f"SHA256 mismatch for mtmd library: {name}")

        try:
            self.mtmd = ct.CDLL(str(directory / core[0]))
            self.llama = ct.CDLL(str(directory / core[1]))
            ggml = ct.CDLL(str(directory / core[2]))
        except OSError as exc:
            hint = (
                " Install the Debian/Ubuntu package libgomp1 for libgomp.so.1."
                if "libgomp.so.1" in str(exc)
                else ""
            )
            raise RuntimeError(f"Could not load mtmd libraries: {exc}.{hint}") from exc

        # The wheel contains the platform CPU/Metal libraries and their
        # dependencies. Linux has no Vulkan library in this directory.
        _bind(ggml, "ggml_backend_load_all_from_path", None, ct.c_char_p)
        _bind(ggml, "ggml_backend_reg_by_name", _Ptr, ct.c_char_p)
        _bind(ggml, "ggml_backend_reg_dev_get", _Ptr, _Ptr, ct.c_size_t)
        ggml.ggml_backend_load_all_from_path(os.fsencode(directory))
        if not ggml.ggml_backend_reg_by_name(b"CPU"):
            raise RuntimeError("Could not load the ggml CPU backend for mtmd.")
        self.metal_device = None
        if metal:
            reg = ggml.ggml_backend_reg_by_name(b"MTL")
            if not reg:
                raise RuntimeError("Could not load the ggml Metal backend for mtmd.")
            self.metal_device = ggml.ggml_backend_reg_dev_get(reg, 0)

        _bind(self.llama, "llama_backend_init", None)
        _bind(self.llama, "llama_model_default_params", _ModelParams)
        _bind(self.llama, "llama_model_load_from_file", _Ptr, ct.c_char_p, _ModelParams)
        _bind(self.llama, "llama_model_free", None, _Ptr)
        self.llama.llama_backend_init()

        lib = self.mtmd
        size = ct.c_size_t
        _bind(lib, "mtmd_context_params_default", _ContextParams)
        _bind(lib, "mtmd_init_from_file", _Ptr, ct.c_char_p, _Ptr, _ContextParams)
        _bind(lib, "mtmd_free", None, _Ptr)
        _bind(lib, "mtmd_default_marker", ct.c_char_p)
        _bind(lib, "mtmd_bitmap_init", _Ptr, ct.c_uint32, ct.c_uint32, _Ptr)
        _bind(lib, "mtmd_bitmap_free", None, _Ptr)
        _bind(lib, "mtmd_bitmap_set_mergeable", None, _Ptr, ct.c_bool)
        _bind(lib, "mtmd_bitmap_set_is_video", None, _Ptr, ct.c_bool)
        _bind(lib, "mtmd_input_chunks_init", _Ptr)
        _bind(lib, "mtmd_input_chunks_free", None, _Ptr)
        _bind(lib, "mtmd_input_chunks_size", size, _Ptr)
        _bind(lib, "mtmd_input_chunks_get", _Ptr, _Ptr, size)
        _bind(lib, "mtmd_input_chunk_get_type", ct.c_int, _Ptr)
        _bind(lib, "mtmd_input_chunk_get_n_tokens", size, _Ptr)
        _bind(
            lib,
            "mtmd_tokenize",
            ct.c_int32,
            _Ptr,
            _Ptr,
            ct.POINTER(_Text),
            ct.POINTER(_Ptr),
            size,
        )
        _bind(lib, "mtmd_encode_chunk", ct.c_int32, _Ptr, _Ptr)
        _bind(lib, "mtmd_get_output_embd", ct.POINTER(ct.c_float), _Ptr)


class MtmdContext:
    def __init__(
        self, libraries: MtmdLibrary, vocab: Path, projector: Path, width: int
    ) -> None:
        self.lib = libraries.mtmd
        self.width = width
        with ExitStack() as resources:
            mp = libraries.llama.llama_model_default_params()
            mp.vocab_only = True
            model = libraries.llama.llama_model_load_from_file(os.fsencode(vocab), mp)
            if not model:
                raise RuntimeError(f"mtmd could not load the vocabulary: {vocab}")
            resources.callback(libraries.llama.llama_model_free, model)

            params = self.lib.mtmd_context_params_default()
            params.use_gpu = libraries.metal_device is not None
            params.device = libraries.metal_device
            params.n_threads = torch.get_num_threads()
            params.print_timings = False
            params.warmup = False
            self.ctx = self.lib.mtmd_init_from_file(
                os.fsencode(projector), model, params
            )
            if not self.ctx:
                raise RuntimeError(f"mtmd could not load the projector: {projector}")
            resources.callback(self.lib.mtmd_free, self.ctx)
            self.resources = resources.pop_all()

    def close(self) -> None:
        self.resources.close()

    def encode(
        self, rgb: np.ndarray, video: bool, chunk_count: int, chunk_tokens: int
    ) -> torch.Tensor:
        lib = self.lib
        frames, height, width, _ = rgb.shape
        with ExitStack() as resources:
            bitmaps = (_Ptr * frames)()
            for index, frame in enumerate(rgb):
                bitmap = lib.mtmd_bitmap_init(width, height, frame.ctypes.data)
                bitmaps[index] = bitmap
                resources.callback(lib.mtmd_bitmap_free, bitmap)
                if video:
                    lib.mtmd_bitmap_set_mergeable(bitmap, True)
                    lib.mtmd_bitmap_set_is_video(bitmap, True)
            marker = lib.mtmd_default_marker() * frames
            text = _Text(marker, len(marker), False, True)
            chunks = lib.mtmd_input_chunks_init()
            resources.callback(lib.mtmd_input_chunks_free, chunks)
            status = lib.mtmd_tokenize(
                self.ctx, chunks, ct.byref(text), bitmaps, frames
            )
            if status:
                raise MediaEncodingError(f"mtmd_tokenize returned {status}")

            media = []
            for index in range(lib.mtmd_input_chunks_size(chunks)):
                chunk = lib.mtmd_input_chunks_get(chunks, index)
                if lib.mtmd_input_chunk_get_type(chunk) == 1:  # IMAGE
                    media.append(chunk)
            counts = [lib.mtmd_input_chunk_get_n_tokens(chunk) for chunk in media]
            if counts != [chunk_tokens] * chunk_count:
                raise MediaEncodingError(
                    f"mtmd returned {sum(counts)} tokens in {len(counts)} chunks, "
                    f"expected {chunk_tokens * chunk_count} in {chunk_count} chunks"
                )

            output = np.empty((chunk_count, chunk_tokens, self.width), dtype=np.float32)
            for chunk, rows in zip(media, output):
                status = lib.mtmd_encode_chunk(self.ctx, chunk)
                if status:
                    raise MediaEncodingError(f"mtmd_encode_chunk returned {status}")
                # The next encode overwrites this context-owned buffer.
                data = lib.mtmd_get_output_embd(self.ctx)
                np.copyto(rows, np.ctypeslib.as_array(data, shape=rows.shape))
            return torch.from_numpy(output)
