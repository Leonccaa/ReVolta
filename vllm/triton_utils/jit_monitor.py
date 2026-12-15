# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Monitor unexpected Triton kernel JIT compilation during inference.

After server warmup completes, any Triton JIT compilation or autotuning
event indicates a cache miss or unexpected input shape that causes a
latency spike. This module registers hooks in the Triton runtime to
detect and log such events so they can be investigated.

Currently monitors:
- Triton ``@triton.autotune`` cache misses (via ``knobs.autotuning.print``)
- Triton ``@triton.jit`` first-time compilations, timed from
  ``knobs.runtime.jit_cache_hook`` to ``knobs.runtime.jit_post_compile_hook``
"""

import os
import threading
import time

from vllm.logger import init_logger
from vllm.triton_utils.importing import HAS_TRITON

logger = init_logger(__name__)

_active: bool = False


def is_active() -> bool:
    """Return whether the JIT compilation monitor is currently active."""
    return _active


def activate() -> None:
    """Enable JIT compilation monitoring after warmup.

    Call once per worker process at the end of
    :func:`compile_or_warm_up_model`.  After activation every Triton
    kernel compilation or autotuning benchmark that happens during
    inference will be logged as a warning.

    Safe to call multiple times — subsequent calls are no-ops.

    If the user has explicitly set ``TRITON_PRINT_AUTOTUNING=0`` in
    their environment, autotuning printing is left disabled; the JIT
    compilation hook is still registered regardless.
    """
    global _active
    if _active:
        return
    _active = True

    _setup_triton_autotuning_print()
    _setup_triton_jit_hook()

    logger.info(
        "Kernel JIT monitor activated — Triton JIT compilations "
        "during inference will be logged as warnings."
    )


# ------------------------------------------------------------------
# Triton autotuning print
# ------------------------------------------------------------------


def _setup_triton_autotuning_print() -> None:
    """Enable ``TRITON_PRINT_AUTOTUNING`` unless the user opted out."""
    if not HAS_TRITON:
        return
    from triton import knobs  # type: ignore[import-untyped]

    user_val = os.environ.get("TRITON_PRINT_AUTOTUNING")
    if user_val == "0":
        logger.debug(
            "TRITON_PRINT_AUTOTUNING=0 set by user — "
            "autotuning messages will stay suppressed."
        )
        return

    knobs.autotuning.print = True


# ------------------------------------------------------------------
# Triton JIT compilation hook
# ------------------------------------------------------------------


def _setup_triton_jit_hook() -> None:
    """Register JIT hooks that warn on compilation with its duration.

    Triton calls ``jit_cache_hook`` before compiling a variant that is not in
    the process's in-memory cache and ``jit_post_compile_hook`` after, on the
    same thread. The time between them is the compile, or the load when the
    variant is in Triton's on-disk cache.
    """
    if not HAS_TRITON:
        return
    from triton import knobs  # type: ignore[import-untyped]

    existing_cache_hook = knobs.runtime.jit_cache_hook
    existing_hook = knobs.runtime.jit_post_compile_hook
    local = threading.local()

    def _on_jit_cache(**kwargs):
        local.start = time.perf_counter()
        if existing_cache_hook is None:
            return False
        return existing_cache_hook(**kwargs)

    def _on_jit_compile(**kwargs):
        # `jit_post_compile_hook` is Triton internal API and its
        # signature has changed across releases (kwargs added/renamed).
        # Accept **kwargs so an upstream change cannot crash this hook
        # with TypeError, and forward the full kwarg set to any
        # pre-existing hook unchanged.
        fn = kwargs.get("fn")
        fn_name = getattr(fn, "name", "<unknown>")
        start, local.start = getattr(local, "start", None), None
        took = "?" if start is None else f"{time.perf_counter() - start:.3f}"
        # Warn once per compiled variant, not once per kernel: a kernel that
        # specializes on a runtime count compiles again for each new value class.
        # warning_once also keeps it to the node's first rank.
        logger.warning_once(
            "Triton kernel JIT compilation during inference: %s took %s s, "
            "including any load from Triton's disk cache (key %s). This causes "
            "a latency spike; consider extending warmup to cover this "
            "shape/config.",
            fn_name,
            took,
            kwargs.get("key"),
        )
        if existing_hook is not None:
            return existing_hook(**kwargs)
        return None

    knobs.runtime.jit_cache_hook = _on_jit_cache
    knobs.runtime.jit_post_compile_hook = _on_jit_compile
