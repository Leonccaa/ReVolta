# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Observable, exception-isolated cleanup stages."""

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from vllm.logger import init_logger

logger = init_logger(__name__)


# How long a rank waits for the others before it frees memory they mapped.
# Short, so the ranks that got there leave within the executor's shutdown
# budget (30 s by default) even if one rank never comes.
PEER_RELEASE_WAIT_S = 10.0
_peer_release_timed_out = False


def wait_for_peer_release(group, label: str, ranks: list[int]) -> None:
    """Meet ``group`` before this rank frees memory its peers mapped.

    Raises, naming the missing ranks, if they do not all arrive; this rank
    then keeps that memory until exit. After the first such failure in this
    process, later groups only check, so a rank stuck elsewhere costs one wait
    however many groups hold peer-mapped memory.
    """
    global _peer_release_timed_out
    from vllm.distributed.utils import wait_for_ranks

    timeout = 0.001 if _peer_release_timed_out else PEER_RELEASE_WAIT_S
    missing = wait_for_ranks(group, "peer_release", timeout)
    if missing:
        _peer_release_timed_out = True
        raise RuntimeError(
            f"{label} ranks {missing} (global {[ranks[r] for r in missing]}) did not "
            f"finish unmapping within {timeout:g} s; this rank keeps its peer-mapped "
            "memory until exit"
        )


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
