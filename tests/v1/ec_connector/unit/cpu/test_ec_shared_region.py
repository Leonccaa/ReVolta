# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for ECSharedRegion (the mmap substrate)."""

import contextlib
import ctypes
import errno
import mmap
import multiprocessing
import os
import time
import uuid
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm.config import ParallelConfig
from vllm.distributed.ec_transfer.ec_connector.cpu import common
from vllm.distributed.ec_transfer.ec_connector.cpu.ec_shared_region import (
    ECSharedRegion,
    _reap_orphaned_regions,
    _wait_for_file_size,
)

_CLEAR_LAST_ERROR = "vllm.utils.host_memory.clear_torch_cuda_last_error"


def _make_region(num_blocks: int = 8, block_size_bytes: int = 64) -> ECSharedRegion:
    return ECSharedRegion(
        engine_id=str(uuid.uuid4()),
        num_blocks=num_blocks,
        block_size_bytes=block_size_bytes,
    )


@pytest.fixture
def region() -> ECSharedRegion:
    r = _make_region()
    yield r
    r.cleanup()


@contextlib.contextmanager
def _region(**kwargs):
    """Context manager: create one region, clean up on exit."""
    r = _make_region(**kwargs)
    try:
        yield r
    finally:
        r.cleanup()


def _page_residency(mmap_obj: mmap.mmap, length: int) -> list[bool]:
    """Return Linux page-residency bits for a writable mmap."""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        mincore = libc.mincore
    except AttributeError:
        pytest.skip("mincore is unavailable")

    page_count = (length + mmap.PAGESIZE - 1) // mmap.PAGESIZE
    mincore.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_ubyte),
    ]
    mincore.restype = ctypes.c_int
    vector = (ctypes.c_ubyte * page_count)()
    address = ctypes.addressof(ctypes.c_ubyte.from_buffer(mmap_obj))
    result = mincore(ctypes.c_void_p(address), length, vector)
    if result != 0:
        raise OSError(ctypes.get_errno())
    return [bool(value & 1) for value in vector]


# ── mmap sharing between two instances ───────────────────────────────────────


def test_second_instance_opens_existing_file_and_shares_memory():
    instance_id = str(uuid.uuid4())
    r1 = ECSharedRegion(
        engine_id=instance_id,
        num_blocks=4,
        block_size_bytes=64,
    )
    try:
        r2 = ECSharedRegion(
            engine_id=instance_id,
            num_blocks=4,
            block_size_bytes=64,
        )
        try:
            assert r1._is_creator
            assert not r2._is_creator
            # Both map the same physical pages; writes via r1 are visible via r2.
            r1.blocks[0, :4] = torch.tensor([10, 20, 30, 40], dtype=torch.int8)
            assert r2.blocks[0, :4].tolist() == [10, 20, 30, 40]
        finally:
            r2.cleanup()
    finally:
        r1.cleanup()


def test_dense_dp_engines_get_distinct_regions():
    """Dense DP engines reset data_parallel_rank to 0 but share instance_id,
    so the region must be keyed by data_parallel_index."""
    instance_id = str(uuid.uuid4())
    regions = []
    try:
        for dp_index in range(2):
            parallel_config = ParallelConfig(
                data_parallel_size=2, data_parallel_rank=dp_index
            )
            parallel_config.data_parallel_size = 1
            parallel_config.data_parallel_size_local = 1
            parallel_config.data_parallel_rank = 0
            cfg = MagicMock()
            cfg.instance_id = instance_id
            cfg.parallel_config = parallel_config
            cfg.model_config.dtype = torch.float16
            cfg.model_config.get_inputs_embeds_size.return_value = 8
            cfg.ec_transfer_config.ec_connector_extra_config = {"ec_cpu_bytes": 64}
            regions.append(common.create_ec_shared_region(cfg))

        assert all(r._is_creator for r in regions)
        assert regions[0]._mmap_path != regions[1]._mmap_path
    finally:
        for r in regions:
            r.cleanup()


def test_only_creator_unlinks_file_on_cleanup():
    """Critical contract: if the non-creator unlinks, the creator's mmap path
    becomes a dangling backing file and a third opener would create a new one
    out from under the creator."""
    instance_id = str(uuid.uuid4())
    r1 = ECSharedRegion(
        engine_id=instance_id,
        num_blocks=4,
        block_size_bytes=64,
    )
    path = r1._mmap_path
    r2 = ECSharedRegion(
        engine_id=instance_id,
        num_blocks=4,
        block_size_bytes=64,
    )

    # Non-creator goes away first — file must still be on disk for r1.
    r2.cleanup()
    assert os.path.exists(path), "non-creator cleanup must not unlink the file"

    # Creator goes away — file is removed.
    r1.cleanup()
    assert not os.path.exists(path), "creator cleanup must unlink the file"


# ── _wait_for_file_size ──────────────────────────────────────────────────────


def test_wait_for_file_size_returns_when_already_big_enough(tmp_path):
    """The fast path: file already at expected size — return immediately."""
    p = tmp_path / "f.bin"
    p.write_bytes(b"\x00" * 128)
    fd = os.open(str(p), os.O_RDONLY)
    try:
        _wait_for_file_size(fd, expected_size=128, timeout=1.0)  # must not raise
    finally:
        os.close(fd)


def test_wait_for_file_size_times_out_when_file_stays_empty(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"")
    fd = os.open(str(p), os.O_RDONLY)
    try:
        with pytest.raises(TimeoutError):
            _wait_for_file_size(fd, expected_size=4096, timeout=0.05)
    finally:
        os.close(fd)


# ── MADV_POPULATE_WRITE pre-faulting / fallback ──────────────────────────────


def test_madvise_success_selects_madvise_population(monkeypatch):
    """A successful probe must keep using MADV_POPULATE_WRITE — the fallback
    helper must never be invoked on a kernel that accepts the advice.

    Spies on both helpers so we can verify call counts: 1 probe call over a
    single page + 1 populate call over the whole flat region, fallback 0 times.
    """
    from vllm.distributed.ec_transfer.ec_connector.cpu import ec_shared_region as esr

    madvise_calls: list[tuple[int, int, int]] = []
    fallback_calls: list[tuple[int, int]] = []

    def _spy_madvise(mm, off, ln):
        madvise_calls.append((off, ln, id(mm)))

    def _spy_fallback(mm, off, ln):
        fallback_calls.append((off, ln))

    monkeypatch.setattr(esr, "_madvise_populate_write", _spy_madvise)
    monkeypatch.setattr(esr, "_fallback_populate_write", _spy_fallback)

    num_blocks, block_size_bytes = 4, mmap.PAGESIZE
    with _region(num_blocks=num_blocks, block_size_bytes=block_size_bytes):
        total = num_blocks * block_size_bytes
        mmap_id = madvise_calls[0][2]
        assert madvise_calls == [
            (0, mmap.PAGESIZE, mmap_id),  # probe
            (0, total, mmap_id),  # flat pre-fault of the whole region
        ]
        assert fallback_calls == [], (
            "native-path constructor must not invoke the fallback helper"
        )


def test_madvise_einval_selects_fallback_for_whole_region(monkeypatch):
    """An EINVAL probe must select the fallback for the whole flat region.

    This is the regression under test: on Linux < 5.14 the constant is absent
    from the `mmap` module, so advice=23 reaches a kernel that rejects it and
    every ECSharedRegion construction used to abort with EINVAL.
    """
    from vllm.distributed.ec_transfer.ec_connector.cpu import ec_shared_region as esr

    fallback_calls: list[tuple[int, int]] = []
    real_fallback = esr._fallback_populate_write

    def _raise_einval(mm, off, ln):
        raise OSError(errno.EINVAL, "simulated unsupported kernel")

    def _spy_fallback(mm, off, ln):
        fallback_calls.append((off, ln))
        return real_fallback(mm, off, ln)

    monkeypatch.setattr(esr, "_madvise_populate_write", _raise_einval)
    monkeypatch.setattr(esr, "_fallback_populate_write", _spy_fallback)

    num_blocks, block_size_bytes = 4, mmap.PAGESIZE
    with _region(num_blocks=num_blocks, block_size_bytes=block_size_bytes) as r:
        assert fallback_calls == [(0, num_blocks * block_size_bytes)]
        # Region is still fully usable after taking the fallback path.
        r.blocks[0, :4] = torch.tensor([1, 2, 3, 4], dtype=torch.int8)
        assert r.blocks[0, :4].tolist() == [1, 2, 3, 4]


def test_non_creator_does_not_probe_or_populate(monkeypatch):
    """Only the creator pre-faults. A second opener must not probe the advice
    nor re-touch pages the creator already populated."""
    from vllm.distributed.ec_transfer.ec_connector.cpu import ec_shared_region as esr

    instance_id = str(uuid.uuid4())
    r1 = ECSharedRegion(
        engine_id=instance_id, num_blocks=4, block_size_bytes=mmap.PAGESIZE
    )
    try:
        calls: list[str] = []
        monkeypatch.setattr(
            esr,
            "_madvise_populate_write",
            lambda mm, off, ln: calls.append("madvise"),
        )
        monkeypatch.setattr(
            esr,
            "_fallback_populate_write",
            lambda mm, off, ln: calls.append("fallback"),
        )
        r2 = ECSharedRegion(
            engine_id=instance_id, num_blocks=4, block_size_bytes=mmap.PAGESIZE
        )
        try:
            assert not r2._is_creator
            assert calls == []
        finally:
            r2.cleanup()
    finally:
        r1.cleanup()


def test_fallback_populate_write_preserves_bytes_and_faults_pages():
    """Fallback preserves existing bytes and touches every target page.

    `|= 0` rather than `= 0` matters here: a peer worker may already have
    written EC data into the shared mmap before we pre-fault it.
    """
    from vllm.distributed.ec_transfer.ec_connector.cpu import ec_shared_region as esr

    size = 3 * mmap.PAGESIZE
    if not hasattr(mmap, "MADV_DONTNEED"):
        pytest.skip("MADV_DONTNEED is unavailable")

    mmap_obj = mmap.mmap(
        -1,
        size,
        flags=mmap.MAP_SHARED,
        prot=mmap.PROT_READ | mmap.PROT_WRITE,
    )
    try:
        mmap_obj.madvise(mmap.MADV_DONTNEED, 0, size)
        if any(_page_residency(mmap_obj, size)):
            pytest.skip("kernel did not discard anonymous mmap pages")

        mmap_obj[0] = 0xAB
        assert _page_residency(mmap_obj, size) == [True, False, False]

        esr._fallback_populate_write(mmap_obj, 0, size)

        assert _page_residency(mmap_obj, size) == [True, True, True]
        assert mmap_obj[0] == 0xAB
    finally:
        mmap_obj.close()


def test_madvise_unexpected_oserror_propagates(monkeypatch):
    """Only EINVAL triggers the fallback.  Other OSErrors (e.g. EIO) must
    propagate out of __init__, not be silently masked by the fallback branch.
    """
    from vllm.distributed.ec_transfer.ec_connector.cpu import ec_shared_region as esr

    monkeypatch.setattr(
        esr,
        "_madvise_populate_write",
        lambda mm, off, ln: (_ for _ in ()).throw(
            OSError(errno.EIO, "simulated I/O failure")
        ),
    )
    engine_id = str(uuid.uuid4())
    try:
        with pytest.raises(OSError) as exc_info:
            ECSharedRegion(
                engine_id=engine_id, num_blocks=4, block_size_bytes=mmap.PAGESIZE
            )
        assert exc_info.value.errno == errno.EIO
    finally:
        # __init__ raised past the unlink-owning cleanup(), so drop the
        # backing file here rather than leaking it into /dev/shm.
        with contextlib.suppress(FileNotFoundError):
            os.unlink(f"/dev/shm/vllm_ec_{engine_id}.mmap")


# ── pin_memory ───────────────────────────────────────────────────────────────


def test_pin_memory_success_sets_flag(region):
    """When cudaHostRegister returns 0, _is_pinned flips to True
    and cleanup will correspondingly call cudaHostUnregister."""
    fake_cudart = MagicMock()
    success = MagicMock()
    success.value = 0
    fake_cudart.cudaHostRegister.return_value = success
    fake_cudart.cudaHostUnregister.return_value = success

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.cudart", return_value=fake_cudart),
        patch(_CLEAR_LAST_ERROR) as clear,
    ):
        region.pin_memory()
        assert region._is_pinned is True
        # cleanup must pair with cudaHostUnregister exactly once.
        region.cleanup()
        fake_cudart.cudaHostUnregister.assert_called_once()
        clear.assert_not_called()


def test_pin_memory_failure_leaves_flag_false():
    """If cudaHostRegister fails (non-zero), don't pretend it succeeded —
    cleanup must NOT call cudaHostUnregister on memory we never registered.
    The failure is also CUDA's last error: it must be cleared, or the next
    kernel launch check (the first torch.zeros on the device) raises it."""
    r = _make_region()
    try:
        fake_cudart = MagicMock()
        fail = MagicMock()
        fail.value = 1  # non-zero == error
        fake_cudart.cudaHostRegister.return_value = fail

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.cudart", return_value=fake_cudart),
            patch(_CLEAR_LAST_ERROR) as clear,
        ):
            r.pin_memory()
            assert r._is_pinned is False
            clear.assert_called_once_with()
            # Now run cleanup and verify cudaHostUnregister was NOT called.
            r.cleanup()
            fake_cudart.cudaHostUnregister.assert_not_called()
    finally:
        r.cleanup()


def test_failed_unpin_clears_cuda_last_error(region):
    """A failed cudaHostUnregister clears CUDA's last error the same way."""
    fake_cudart = MagicMock()
    fake_cudart.cudaHostRegister.return_value = MagicMock(value=0)
    fake_cudart.cudaHostUnregister.return_value = MagicMock(value=1)

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.cudart", return_value=fake_cudart),
        patch(_CLEAR_LAST_ERROR) as clear,
    ):
        region.pin_memory()
        region.cleanup()
        clear.assert_called_once_with()
        assert region._is_pinned is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_failed_registration_does_not_fail_the_next_kernel():
    """On a device: a failed register (size 0, invalid value) or unregister
    (memory never registered) through the helpers leaves no CUDA error for
    the next kernel launch to raise as its own."""
    from vllm.utils.host_memory import register_host_range, unregister_host_range

    host = torch.empty(4096, dtype=torch.uint8)
    assert register_host_range(host.data_ptr(), 0) != 0
    torch.zeros(8, device="cuda")
    torch.accelerator.synchronize()
    assert unregister_host_range(host.data_ptr()) != 0
    torch.zeros(8, device="cuda")
    torch.accelerator.synchronize()


def test_pin_memory_noop_without_cuda(region):
    """pin_memory is a no-op when CUDA is not available."""
    with patch("torch.cuda.is_available", return_value=False):
        region.pin_memory()
        assert region._is_pinned is False


# ── cleanup idempotency ───────────────────────────────────────────────────────


def test_cleanup_is_idempotent(region):
    region.cleanup()
    region.cleanup()  # fixture calls a third time — must not raise


# ── orphan reaping ───────────────────────────────────────────────────────────


def _hold_region(engine_id: str, ready, current: bool) -> None:
    """Map a region and hold it, without cleanup, until killed. Without
    `current`, map it as releases before orphan reaping did."""
    if current:
        ECSharedRegion(engine_id=engine_id, num_blocks=4, block_size_bytes=64)
    else:
        fd = os.open(f"/dev/shm/vllm_ec_{engine_id}.mmap", os.O_CREAT | os.O_RDWR)
        os.ftruncate(fd, 256)
        mmap.mmap(fd, 256, flags=mmap.MAP_SHARED)
    ready.set()
    while True:
        time.sleep(1)


@pytest.mark.parametrize("current", [True, False], ids=["current", "older"])
def test_only_regions_no_process_holds_are_reaped(current):
    """A region a live process maps, from this release or an older one that
    takes no lock, survives another engine's start; once SIGKILL skips its
    cleanup, the next start removes it."""
    engine_id = str(uuid.uuid4())
    path = f"/dev/shm/vllm_ec_{engine_id}.mmap"
    ctx = multiprocessing.get_context("fork")
    ready = ctx.Event()
    proc = ctx.Process(target=_hold_region, args=(engine_id, ready, current))
    proc.start()
    try:
        assert ready.wait(30)
        with _region():
            assert os.path.exists(path)
    finally:
        proc.kill()
        proc.join(10)
    assert os.path.exists(path), "SIGKILL skips cleanup, so the file remains"
    with _region():
        assert not os.path.exists(path)


def _scan(path: str, leased, scanned, hold: bool) -> None:
    """Scan /dev/shm; with `hold`, keep the lease on `path` until the other
    scanner has opened the file too."""
    unlink = os.unlink

    def held_unlink(target):
        if target == path:
            leased.set()
            scanned.wait(30)
        unlink(target)

    if hold:
        os.unlink = held_unlink  # type: ignore[assignment]
    else:
        leased.wait(30)
    _reap_orphaned_regions()
    if not hold:
        scanned.set()


def test_parallel_scans_of_one_orphan_do_not_signal_each_other():
    """Engines starting together scan the same leftover file. A scanner's
    lease must not be broken by another scanner opening that file: the
    break raises SIGIO, which kills the starting worker."""
    path = f"/dev/shm/vllm_ec_{uuid.uuid4()}.mmap"
    os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))
    ctx = multiprocessing.get_context("fork")
    leased, scanned = ctx.Event(), ctx.Event()
    procs = [
        ctx.Process(target=_scan, args=(path, leased, scanned, hold))
        for hold in (True, False)
    ]
    try:
        for proc in procs:
            proc.start()
        for proc in procs:
            proc.join(60)
        assert [proc.exitcode for proc in procs] == [0, 0]
        assert not os.path.exists(path)
    finally:
        for proc in procs:
            proc.kill()
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)


@pytest.mark.parametrize(
    ("mode", "available", "fails"),
    [
        ("error", 511, True),
        ("error", 512, False),
        ("warn", 511, False),
        ("off", 511, False),
    ],
)
def test_preflight_checks_the_region_once_against_available_memory(
    monkeypatch, mode, available, fails
):
    """The creator checks the region against the available host memory that
    preflight_host_memory reports, once, and VLLM_HOST_MEMORY_PREFLIGHT
    decides whether a shortage stops startup."""
    from vllm.distributed.ec_transfer.ec_connector.cpu import ec_shared_region
    from vllm.models.qwen4_exp.common import ple

    calls = []

    def preflight_host_memory():
        calls.append(())
        return 1 << 40, available, "test"

    monkeypatch.setattr(ple, "preflight_host_memory", preflight_host_memory)
    monkeypatch.setattr(ec_shared_region.envs, "VLLM_HOST_MEMORY_PREFLIGHT", mode)
    if fails:
        with pytest.raises(RuntimeError, match="EC host region"):
            _make_region(num_blocks=8, block_size_bytes=64)
    else:
        _make_region(num_blocks=8, block_size_bytes=64).cleanup()
    assert len(calls) == (0 if mode == "off" else 1)
