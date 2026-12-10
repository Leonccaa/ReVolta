# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import errno
import mmap
import os
import shutil
import time
from pathlib import Path

import torch

from vllm.distributed.device_communicators.cuda_wrapper import (
    clear_torch_cuda_last_error,
)
from vllm.logger import init_logger

logger = init_logger(__name__)
_SHM_DIR = Path("/dev/shm")


def warn_existing_offload_backings(instance_id: str) -> None:
    """Report occupied backing files whose owners may be in other namespaces.

    A name survives when its process is killed before the scheduler unlinks
    it, for example by SIGKILL or OOM during warmup.
    """
    current = f"vllm_offload_{instance_id}"
    names = []
    used_bytes = 0
    for path in _SHM_DIR.glob("vllm_offload_*.mmap"):
        if path.stem == current or path.name.startswith(
            (f"{current}_g", "vllm_offload_host_v2_")
        ):
            continue
        try:
            size = path.stat().st_blocks * 512
        except (FileNotFoundError, PermissionError):
            # Another instance can unlink its backing during this scan, or own
            # it as another user. This is only a hint; never block startup.
            continue
        if size:
            used_bytes += size
            names.append(path.name)
    if used_bytes:
        logger.warning(
            "Existing CPU KV offload files in %s occupy %s bytes (%s). "
            "They may belong to a running instance. After confirming that "
            "no instance sharing this directory uses a file, remove it with "
            "rm -- <path>.",
            _SHM_DIR,
            f"{used_bytes:,}",
            ", ".join(names),
        )


def _wait_for_file_size(fd: int, expected_size: int, timeout: float = 30.0) -> None:
    """Spin-wait until the file reaches expected_size (creator truncated it)."""
    deadline = time.monotonic() + timeout
    while True:
        if os.fstat(fd).st_size >= expected_size:
            return
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"Timed out waiting for mmap file to reach {expected_size} bytes"
            )
        time.sleep(0.005)


class SharedOffloadRegion:
    """
    Single mmap-backed memory region shared across all workers for a
    vLLM instance. For active Host KV, the engine creates the file before
    any worker opens it. Otherwise, the first opener creates and sizes the
    file and the rest wait for it to reach the expected size. Each worker
    then mmap()s the full file.

    File path: /dev/shm/vllm_offload_{instance_id}.mmap
    """

    def __init__(
        self,
        instance_id: str,
        total_size_bytes: int,
        num_blocks: int,
        rank: int | None,
        num_workers: int,
        cpu_page_size: int,
        *,
        scheduler_only_unlink: bool = False,
        replicas: int = 1,
    ) -> None:
        self.page_size = mmap.PAGESIZE

        self.total_size_bytes = total_size_bytes
        self.mmap_path = str(_SHM_DIR / f"vllm_offload_{instance_id}.mmap")
        self._creator = False  # set True only if this worker creates the file
        self.num_blocks = num_blocks
        self.rank = rank
        self._scheduler_unlink = rank is None
        self._scheduler_only_unlink = scheduler_only_unlink
        self.replicas = replicas
        # interleaved-layout stride: one row = all workers' data for one block
        self.worker_bytes = cpu_page_size
        self._row_stride = cpu_page_size * num_workers // replicas
        if rank is not None:
            # byte offset to this worker's first slot within each block row
            slot = rank // replicas
            self._worker_offset = slot * cpu_page_size
            # exclusive upper bound for this worker's area within each row
            self._worker_area_end = (slot + 1) * cpu_page_size
        self.fd: int | None = None
        self.mmap_obj: mmap.mmap | None = None
        self._base: torch.Tensor | None = None
        self._views: list[torch.Tensor] = []
        self.is_pinned = False
        try:
            self._open_mapping(rank, num_blocks, cpu_page_size)
        except BaseException as exc:
            # A parent HostRegionOwner tracks scheduler-only names even if
            # this constructor never returns to its caller.
            self.cleanup()
            # A full tmpfs can surface as EFAULT while prefaulting pages.
            if isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, errno.EFAULT):
                free = shutil.disk_usage(_SHM_DIR).free
                raise OSError(
                    exc.errno,
                    f"CPU KV offload needs {total_size_bytes:,} bytes in "
                    f"{_SHM_DIR}. {free:,} bytes free. "
                    "Remove stale vllm_offload_*.mmap files that no process "
                    "has open and set a positive --shutdown-timeout.",
                    self.mmap_path,
                ) from exc
            raise

    def _open_mapping(self, rank: int | None, num_blocks: int, cpu_page_size: int):
        if self._scheduler_only_unlink:
            self.fd = os.open(self.mmap_path, os.O_RDWR)
            logger.info("Opened existing mmap file %s", self.mmap_path)
        else:
            try:
                # Exclusive create — only one worker succeeds
                self.fd = os.open(
                    self.mmap_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600
                )
                self._creator = True
                os.ftruncate(self.fd, self.total_size_bytes)
                logger.info(
                    "Created mmap file %s (%.2f GB)",
                    self.mmap_path,
                    self.total_size_bytes / 1e9,
                )
            except FileExistsError:
                self.fd = os.open(self.mmap_path, os.O_RDWR)
                _wait_for_file_size(self.fd, self.total_size_bytes)
                logger.info("Opened existing mmap file %s", self.mmap_path)

        self.mmap_obj = mmap.mmap(
            self.fd,
            self.total_size_bytes,
            flags=mmap.MAP_SHARED,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
        )

        # MADV_POPULATE_WRITE was added in Linux 5.14 (value 23).
        _MADV_POPULATE_WRITE = getattr(mmap, "MADV_POPULATE_WRITE", 23)
        if rank is not None:
            # Populate this worker's component slot in every full row. Taken
            # over all ranks, these slots also populate all MAIN half rows.
            worker_offset = rank * cpu_page_size
            _t0 = time.perf_counter()
            page_size = self.page_size
            for block in range(0, num_blocks, self.replicas):
                raw_offset = block * self._row_stride + worker_offset
                aligned_offset = (raw_offset // page_size) * page_size
                end = raw_offset + cpu_page_size
                aligned_length = end - aligned_offset
                self.mmap_obj.madvise(
                    _MADV_POPULATE_WRITE, aligned_offset, aligned_length
                )
            logger.debug(
                "MADV_POPULATE_WRITE loop: %d blocks in %.3f s",
                num_blocks,
                time.perf_counter() - _t0,
            )
        else:
            # No rank — populate the entire shared region in one call.
            _t0 = time.perf_counter()
            self.mmap_obj.madvise(_MADV_POPULATE_WRITE, 0, self.total_size_bytes)
            logger.debug(
                "MADV_POPULATE_WRITE entire region: %.3f s", time.perf_counter() - _t0
            )

        self._base = torch.frombuffer(memoryview(self.mmap_obj), dtype=torch.int8)

    def create_next_view(self, tensor_page_size: int) -> torch.Tensor:
        """Allocate a strided int8 view for this worker, one canonical tensor.

        Must be called once per canonical tensor. The full mmap layout is:

            worker0_block0 | worker1_block0 | ... | worker{M-1}_block0
            worker0_block1 | worker1_block1 | ... | worker{M-1}_block1
            ...

        Each worker_block cell is cpu_page_size bytes and holds all canonical
        tensors for that worker and block concatenated:
            [ tensor0_data | tensor1_data | ... | tensor{L-1}_data ]

        Consecutive rows are separated by row_stride = cpu_page_size * M.

        Returns an int8 tensor of shape (num_blocks, tensor_page_size) with stride
        (row_stride, 1).  Using int8 keeps stride == bytes, so swap_blocks
        address arithmetic works without any dtype conversion.

        Args:
            tensor_page_size: Bytes per block for this  tensor.
        """
        assert self.rank is not None
        assert self._base is not None
        new_offset = self._worker_offset + tensor_page_size
        assert new_offset <= self._worker_area_end, (
            f"Worker offset {new_offset} exceeds worker area end "
            f"{self._worker_area_end} (overflowed by "
            f"{new_offset - self._worker_area_end} bytes)"
        )
        worker_layer_view = torch.as_strided(
            self._base,
            size=(self.num_blocks, tensor_page_size),
            stride=(self._row_stride, 1),
            storage_offset=self._worker_offset,
        )
        self._worker_offset = new_offset
        self._views.append(worker_layer_view)
        return worker_layer_view

    def create_view_at(self, offset: int, length: int) -> torch.Tensor:
        """Overlapping kind view at an explicit offset in this rank's frame.

        Does not advance the MAIN/index view cursor and owns no registration.
        Component IDs are aligned to full rows. With half-row MAIN addresses,
        only even indices are used and the last half row belongs to its pair.
        """
        if self.rank is None or self._base is None:
            raise ValueError("Kind views require a worker mapping")
        worker_bytes = self.worker_bytes
        if offset < 0 or length <= 0 or offset + length > worker_bytes:
            raise ValueError("Kind view exceeds its unified frame")
        view = torch.as_strided(
            self._base,
            size=(self.num_blocks - self.replicas + 1, length),
            stride=(self._row_stride, 1),
            storage_offset=self.rank * worker_bytes + offset,
        )
        self._views.append(view)
        return view

    def create_kv_memoryview(self) -> memoryview:
        """Return a zero-copy memoryview over the entire KV buffer.

        Shape: (num_blocks, row_stride_bytes). Secondary tiers address
        block *b* as ``view[b]``.
        """
        assert self._base is not None
        kv_tensor = self._base.view(self.num_blocks, self._row_stride)
        np_arr = kv_tensor.numpy()
        assert np_arr.ctypes.data == self._base.data_ptr(), (
            "view()/numpy() created a copy instead of sharing the mmap buffer; "
            "secondary tiers require zero-copy access to primary KV data"
        )
        return memoryview(np_arr)

    def cleanup(self) -> None:
        if self.is_pinned and self._base is not None:
            base_ptr = self._base.data_ptr()
            result = torch.cuda.cudart().cudaHostUnregister(base_ptr)
            if result.value != 0:
                # Clear CUDA's last error: a later kernel launch check would
                # raise it as its own.
                clear_torch_cuda_last_error()
                logger.warning(
                    "cudaHostUnregister failed for rank=%d (code=%d)",
                    self.rank,
                    result.value,
                )
            self.is_pinned = False
        # Release views before _base: each view holds a _base reference and a
        # direct StorageImpl reference.  Freeing views first lets both refcounts
        # drop so the storage (which holds the mmap_obj buffer export) is freed
        # before mmap_obj.close() is called below.
        if self._views is not None:
            self._views.clear()
        self._base = None
        if self.mmap_obj:
            try:
                self.mmap_obj.close()
            except Exception:
                logger.warning("Failed to close mmap_obj", exc_info=True)
            self.mmap_obj = None
        if self.fd is not None:
            try:
                os.close(self.fd)
            except Exception:
                logger.warning("Failed to close fd %s", self.fd, exc_info=True)
            self.fd = None
        self.unlink()

    def unlink(self) -> None:
        """Remove the name if this mapping owns it; mappings stay valid.

        The kernel frees the backing when the last mapping goes away.
        """
        # Engine shutdown stops workers before the scheduler. The scheduler
        # therefore owns final unlink even if a worker won the creation race.
        if (
            self._scheduler_unlink
            or (self._creator and not self._scheduler_only_unlink)
        ) and getattr(self, "mmap_path", None):
            try:
                os.unlink(self.mmap_path)
                logger.info("Removed mmap file %s", self.mmap_path)
            except FileNotFoundError:
                pass
            except Exception:
                logger.warning(
                    "Failed to unlink path %s", self.mmap_path, exc_info=True
                )
            self._creator = False
            self._scheduler_unlink = False
