# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Observable, exception-isolated cleanup stages."""

import contextlib
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from vllm.logger import init_logger

logger = init_logger(__name__)


# How long a rank waits for the others before it frees memory they mapped.
# Short, so the ranks that got there leave within the executor's shutdown
# budget (30 s by default) even if one rank never comes.
PEER_RELEASE_WAIT_S = 10.0
_peer_release_used = False
_peer_release_timed_out = False


def wait_for_peer_release(group, label: str, ranks: list[int]) -> None:
    """Meet ``group`` before this rank frees memory its peers mapped.

    Raises, naming the missing ranks, if they do not all arrive; this rank
    then keeps that memory until exit. After the first such failure in this
    process, later groups only check, so a rank stuck elsewhere costs one wait
    however many groups hold peer-mapped memory.
    """
    global _peer_release_used, _peer_release_timed_out
    from torch.distributed import DistNetworkError

    from vllm.distributed.utils import wait_for_ranks

    _peer_release_used = True
    checked_only = _peer_release_timed_out
    try:
        missing = wait_for_ranks(
            group, "peer_release", 0.001 if checked_only else PEER_RELEASE_WAIT_S
        )
    except DistNetworkError:
        _peer_release_timed_out = True
        raise RuntimeError(
            f"{label}: the store host (global rank 0) has already exited after "
            "giving up on this rank; this rank keeps its peer-mapped memory "
            "until exit"
        ) from None
    if not missing:
        return
    _peer_release_timed_out = True
    waited = (
        "not waited for, as this process already timed out at an earlier group"
        if checked_only
        else f"did not finish unmapping within {PEER_RELEASE_WAIT_S:g} s"
    )
    raise RuntimeError(
        f"{label} ranks {missing} (global {[ranks[r] for r in missing]}) "
        f"{waited}; this rank keeps its peer-mapped memory until exit"
    )


def release_peer_store() -> None:
    """Keep the store alive until every rank is done with it.

    Global rank 0 hosts the c10d store the peer-release meetings use, and a
    rank can still be meeting another group when rank 0 is done with its own
    groups. Call after the last meeting, before destroying the default group:
    the other ranks report that they are done, and rank 0 waits for them as
    long as a meeting would. A no-op in a process that held no meeting.
    """
    if not _peer_release_used:
        return
    from datetime import timedelta

    import torch.distributed as dist
    from torch.distributed import DistNetworkError, DistStoreError
    from torch.distributed.distributed_c10d import _world

    group = dist.group.WORLD
    store = _world.pg_map[group][1]
    rank = group.rank()
    keys = [f"peer_release_done/{r}" for r in range(1, group.size())]
    if rank:
        # Rank 0 gone: it gave up on this rank and the store with it.
        with contextlib.suppress(DistNetworkError):
            store.set(keys[rank - 1], b"1")
        return
    timeout = 0.001 if _peer_release_timed_out else PEER_RELEASE_WAIT_S
    try:
        store.wait(keys, timedelta(seconds=timeout))
    except DistStoreError:
        missing = [r for r, key in enumerate(keys, 1) if not store.check([key])]
        if missing:
            raise RuntimeError(
                f"Global ranks {missing} were not done with the store within "
                f"{timeout:g} s; their releases fail once this rank exits"
            ) from None


class ShutdownError(RuntimeError):
    """Cleanup failed; successful stages must not hide failed releases."""


class ShutdownIncompleteError(ShutdownError):
    """Quiescence or release completion is unknown. Stop orderly finalization."""


class Cleanup:
    def __init__(self) -> None:
        # Store text, not exception tracebacks that can keep graph owners alive.
        self.errors: list[str] = []

    def run(self, stage: str, action: Callable[[], object]) -> bool:
        logger.info(
            "Shutdown stage=%s state=begin monotonic=%.6f", stage, time.monotonic()
        )
        try:
            action()
        except ShutdownIncompleteError:
            logger.exception("Shutdown stage=%s state=incomplete", stage)
            raise
        except Exception as error:
            self.errors.append(f"{stage}: {type(error).__name__}: {error}")
            logger.exception("Shutdown stage=%s state=failed", stage)
            return False
        logger.info(
            "Shutdown stage=%s state=done monotonic=%.6f", stage, time.monotonic()
        )
        return True

    def finish(self) -> None:
        if self.errors:
            raise ShutdownError("; ".join(self.errors))


@contextmanager
def shutdown_step(name: str) -> Iterator[None]:
    """Time one shutdown step so a stop log shows which step dominates."""
    t0 = time.monotonic()
    try:
        yield
    finally:
        logger.info("Shutdown step=%s elapsed=%.3fs", name, time.monotonic() - t0)
