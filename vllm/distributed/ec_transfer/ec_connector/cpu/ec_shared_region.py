# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lightweight mmap-backed shared memory region for encoder cache (EC) data.

Modeled after SharedOffloadRegion (vllm/v1/kv_offload/cpu/) but simplified
for EC: flat shared layout, no multi-tensor cursor, no block_size_factor.
"""

import errno
import fcntl
import glob
import mmap
import os
import time
from collections.abc import Callable

import numpy as np
import torch

from vllm import envs
from vllm.distributed.device_communicators.cuda_wrapper import (
    clear_torch_cuda_last_error,
)
from vllm.logger import init_logger
from vllm.utils.mem_utils import format_gib

logger = init_logger(__name__)

# MADV_POPULATE_WRITE was added in Linux 5.14 (value 23).
_MADV_POPULATE_WRITE = getattr(mmap, "MADV_POPULATE_WRITE", 23)


def _madvise_populate_write(mmap_obj: mmap.mmap, offset: int, length: int) -> None:
    mmap_obj.madvise(_MADV_POPULATE_WRITE, offset, length)


def _fallback_populate_write(mmap_obj: mmap.mmap, offset: int, length: int) -> None:
    # Touch one byte per page via a read-modify-write so existing bytes are
    # preserved — a peer worker may have already written EC data into this
    # shared mmap by the time we run on a kernel without MADV_POPULATE_WRITE.
    arr = np.frombuffer(mmap_obj, dtype=np.uint8)
    arr[offset : offset + length : mmap.PAGESIZE] |= 0


def _get_populate_write_fn(
    mmap_obj: mmap.mmap,
) -> Callable[[mmap.mmap, int, int], None]:
    """Select the pre-faulting method once for this mmap."""
    try:
        _madvise_populate_write(mmap_obj, 0, mmap.PAGESIZE)
    except OSError as e:
        if e.errno != errno.EINVAL:
            raise
        logger.warning(
            "MADV_POPULATE_WRITE is not supported; falling back to per-page "
            "writes for EC mmap pre-population. Startup may be slower."
        )
        return _fallback_populate_write
    return _madvise_populate_write


def _wait_for_file_size(fd: int, expected_size: int, timeout: float = 30.0):
    """Spin-wait until the file reaches expected_size (creator truncated it)."""
    deadline = time.monotonic() + timeout
    while True:
        if os.fstat(fd).st_size >= expected_size:
            return
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"Timed out waiting for EC mmap file to reach {expected_size} bytes"
            )
        time.sleep(0.005)


def _reap_orphaned_regions() -> None:
    """Unlink EC region files that no process has open.

    Every process that maps a region keeps its fd open, and the kernel closes
    it however the process exits, SIGKILL included. The kernel grants a read
    lease only while no process has the file open for writing, whatever its
    PID namespace or version, so a file that takes one is an orphan. Scanners
    only read, so concurrent scans do not break each other's leases.
    """
    for path in glob.glob("/dev/shm/vllm_ec_*.mmap"):
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            continue  # removed meanwhile, or another user's file
        try:
            fcntl.fcntl(fd, fcntl.F_SETLEASE, fcntl.F_RDLCK)
            os.unlink(path)
            logger.info("Removed orphaned EC mmap file %s", path)
        except OSError:
            pass  # in use, or already removed by another starting engine
        finally:
            os.close(fd)


def _preflight_host_memory(size_bytes: int) -> None:
    """Refuse a region the host cannot hold: it is populated whole when
    created. The available memory counts reclaimable pages and leaves out
    what is already pinned (Host KV, PLE tables). VLLM_HOST_MEMORY_PREFLIGHT
    turns the refusal into a warning (warn) or skips the check (off)."""
    from vllm.models.qwen4_exp.common.ple import preflight_host_memory

    mode = envs.VLLM_HOST_MEMORY_PREFLIGHT
    if mode == "off":
        return
    _, available, source = preflight_host_memory()
    if available is None or available >= size_bytes:
        return
    message = (
        f"The EC host region needs {format_gib(size_bytes)} GiB of host "
        f"memory; {format_gib(available)} GiB available ({source}). "
        "Free host memory or set a smaller ec_cpu_bytes in "
        "--ec-transfer-config (it must still hold the encoder outputs of a "
        "max_model_len prompt plus the encoder cache kept pinned). The region "
        "lives in /dev/shm, which must also have room for it."
    )
    if mode == "error":
        raise RuntimeError(message)
    logger.warning("%s", message)


class ECSharedRegion:
    """Flat mmap-backed memory region shared across TP workers for
    encoder cache blocks.

    Layout: (num_blocks, block_size_bytes) — contiguous, no per-worker
    interleaving. All workers map the same file and see identical data.

    File path: /dev/shm/vllm_ec_{engine_id}.mmap

    This class owns only the shared memory substrate (mmap lifecycle, the
    `blocks` view, CUDA host registration). Block allocation and eviction
    are tracked by `EmbeddingCache` in the scheduler process.
    """

    def __init__(
        self,
        engine_id: str,
        num_blocks: int,
        block_size_bytes: int,
    ) -> None:
        self.num_blocks = num_blocks
        self.block_size_bytes = block_size_bytes

        total_size_bytes = num_blocks * block_size_bytes
        # Path in /dev/shm (tmpfs); unique per engine instance.
        self._mmap_path = f"/dev/shm/vllm_ec_{engine_id}.mmap"
        # The creator populates the file and can remove its name at cleanup.
        self._is_creator = False
        # True after successful cudaHostRegister (cleanup must unregister).
        self._is_pinned = False

        # File descriptor for the shared memory backing file. Open until
        # cleanup, it marks the file as in use.
        try:
            self._fd: int | None = os.open(
                self._mmap_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600
            )
            _reap_orphaned_regions()
            _preflight_host_memory(total_size_bytes)
            os.ftruncate(self._fd, total_size_bytes)
            self._is_creator = True
            logger.info(
                "Created EC mmap file %s (%.2f MiB)",
                self._mmap_path,
                total_size_bytes / (1 << 20),
            )
        except FileExistsError:
            self._fd = os.open(self._mmap_path, os.O_RDWR)
            try:
                _wait_for_file_size(self._fd, total_size_bytes)
            except Exception:
                os.close(self._fd)
                self._fd = None
                raise
            logger.info("Opened existing EC mmap file %s", self._mmap_path)

        # MAP_SHARED mmap over _fd; all processes see the same pages.
        self._mmap_obj: mmap.mmap | None = mmap.mmap(
            self._fd,
            total_size_bytes,
            flags=mmap.MAP_SHARED,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
        )

        if self._is_creator:
            populate_write_fn = _get_populate_write_fn(self._mmap_obj)
            populate_write_fn(self._mmap_obj, 0, total_size_bytes)

        # (num_blocks, block_size_bytes) int8 tensor over the mmap buffer.
        self.blocks: torch.Tensor = torch.frombuffer(
            memoryview(self._mmap_obj), dtype=torch.int8
        ).view(num_blocks, block_size_bytes)
        # Cached for cudaHostRegister/Unregister and pointer math.
        self._blocks_ptr: int = self.blocks.data_ptr()
        self._blocks_nbytes: int = self.blocks.nbytes

    def pin_memory(self) -> None:
        """Register the entire mmap as CUDA pinned memory for fast DMA.

        Each TP worker process owns its own virtual address for the same
        shared physical pages, so every process must register independently.
        No-op when CUDA is not available or already pinned.
        """
        if self._is_pinned or not torch.cuda.is_available():
            return
        result = torch.cuda.cudart().cudaHostRegister(
            self._blocks_ptr, self._blocks_nbytes, 0
        )
        if result.value != 0:
            # The failure is also CUDA's last error; left set, the next kernel
            # launch check would raise it as its own.
            clear_torch_cuda_last_error()
            logger.warning(
                "cudaHostRegister of the EC region failed (code=%d); it stays "
                "unpinned: transfers still work, slower (unpinned DMA)",
                result.value,
            )
        else:
            logger.debug("cudaHostRegister %.2f MB", self._blocks_nbytes / 1e6)
            self._is_pinned = True

    def unlink(self) -> None:
        """Remove the backing name without closing any open mapping."""
        try:
            os.unlink(self._mmap_path)
        except FileNotFoundError:
            pass  # The scheduler or the creator already removed the name.
        except OSError:
            logger.warning("Failed to unlink path %s", self._mmap_path, exc_info=True)
            return
        else:
            logger.info("Removed EC mmap file %s", self._mmap_path)
        self._is_creator = False

    def cleanup(self, keep_mapping: bool = False) -> None:
        """Tear down the region. Lifecycle method; no concurrent access.

        With `keep_mapping`, this mapping stays open for transfers that could
        not be cancelled. Unlinking the name does not affect those transfers.
        """
        logger.info("Starting ECSharedRegion cleanup...")
        if self._is_creator:
            self.unlink()
        if keep_mapping:
            logger.warning(
                "Keeping EC region %s mapped until exit: a transfer into it "
                "may still be in flight",
                self._mmap_path,
            )
            return
        if self._is_pinned:
            result = torch.cuda.cudart().cudaHostUnregister(self._blocks_ptr)
            if result.value != 0:
                clear_torch_cuda_last_error()
                logger.warning("cudaHostUnregister failed (code=%d)", result.value)
            self._is_pinned = False
        if hasattr(self, "blocks"):
            del self.blocks
        if self._mmap_obj:
            try:
                self._mmap_obj.close()
            except Exception:
                logger.warning("Failed to close mmap_obj", exc_info=True)
            self._mmap_obj = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            except Exception:
                logger.warning("Failed to close fd %s", self._fd, exc_info=True)
            self._fd = None
