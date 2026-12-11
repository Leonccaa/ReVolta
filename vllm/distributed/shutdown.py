# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Observable, exception-isolated cleanup stages."""

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from vllm.logger import init_logger

logger = init_logger(__name__)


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
