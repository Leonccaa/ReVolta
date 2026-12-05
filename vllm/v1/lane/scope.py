# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runner scopes: the single interface between lanes and shared model state.

A lane runs a forward pass on its own thread while the main runner keeps
stepping. Both use the same model objects, so any state those objects keep
between calls is shared. Every place that must differ inside a lane goes
through this module, and only this module:

* ``lane_scope(...)`` is the one entry point. It switches, for the calling
  thread, the forward context, the workspace manager, the lane collectives
  and the CUDA stream, and restores them on exit.
* ``current_scope()`` / ``in_lane()`` are the only checks other code uses.
* ``scoped_buffer(owner, name, persistent)`` replaces scratch tensors kept on
  modules: the main runner gets ``persistent`` (same address, so captured
  CUDA graphs stay valid); a lane gets its own tensor of the same shape.
* ``scoped_get`` / ``scoped_set`` do the same for small Python-side state.
* ``scope_key()`` distinguishes cache entries per runner.
* ``register_lane_support`` / ``lane_support`` record which models have had
  their shared state moved behind this interface; a lane is only allowed for
  those.

Outside a lane every function returns exactly what the code did before, so the
main path is unchanged when no lane runs. Inside code compiled by
torch.compile, module attributes are baked in at trace time: look scoped
buffers up from an opaque custom op (or the forward context), not from the
traced module body.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

import torch

__all__ = [
    "LaneBufferNotReserved",
    "RunnerScope",
    "current_scope",
    "in_lane",
    "lane_scope",
    "lane_support",
    "register_lane_support",
    "scope_key",
    "scoped_buffer",
    "scoped_get",
    "scoped_set",
]


@dataclass(eq=False)
class RunnerScope:
    """Per-runner state for one execution lane."""

    name: str
    is_lane: bool = True
    stream: torch.cuda.Stream | None = None
    buffers: dict[tuple[int, str], torch.Tensor] = field(default_factory=dict)
    state: dict[tuple[int, str], Any] = field(default_factory=dict)
    # Set after the lane's warm-up: memory is tight (PLE and host KV offload
    # exist because the model barely fits), so every lane buffer must be
    # allocated before memory profiling. A frozen scope never allocates.
    frozen: bool = False

    def freeze(self) -> None:
        self.frozen = True

    def reserved_bytes(self) -> int:
        return sum(b.numel() * b.element_size() for b in self.buffers.values())


class LaneBufferNotReserved(RuntimeError):
    """A lane needed a scratch buffer its warm-up did not allocate."""


MAIN_SCOPE = RunnerScope(name="main", is_lane=False)

_local = threading.local()


def current_scope() -> RunnerScope:
    return _local.__dict__.get("scope", MAIN_SCOPE)


def in_lane() -> bool:
    return current_scope().is_lane


def scope_key() -> str:
    """A key that separates cache entries of different runners."""
    return current_scope().name


@contextlib.contextmanager
def lane_scope(
    scope: RunnerScope,
    *,
    workspace_manager: Any | None = None,
    lane_collectives: bool = True,
) -> Iterator[RunnerScope]:
    """Run the body as ``scope`` on the calling thread.

    Sets up everything a concurrent forward needs on this thread in one place:
    a thread-local forward context, the lane's workspace manager, the lane
    collectives (TP, and DCP where present) and the lane's stream.
    """
    assert scope.is_lane, "lane_scope is for lanes; the main runner needs none"
    assert "scope" not in _local.__dict__, "lane scopes do not nest"
    from vllm.forward_context import (
        drop_thread_local_forward_context,
        use_thread_local_forward_context,
    )

    _local.scope = scope
    use_thread_local_forward_context()
    try:
        with contextlib.ExitStack() as stack:
            if workspace_manager is not None:
                from vllm.v1.worker.workspace import use_thread_workspace_manager

                stack.enter_context(use_thread_workspace_manager(workspace_manager))
            if lane_collectives:
                from vllm.distributed.parallel_state import use_tp_lane

                stack.enter_context(use_tp_lane())
            if scope.stream is not None:
                stack.enter_context(torch.cuda.stream(scope.stream))
            yield scope
    finally:
        drop_thread_local_forward_context()
        del _local.scope


def scoped_buffer(
    owner: object,
    name: str,
    persistent: torch.Tensor,
    alloc: Callable[[torch.Tensor], torch.Tensor] = torch.empty_like,
) -> torch.Tensor:
    """The runner's own copy of a scratch tensor kept on ``owner``.

    The main runner gets ``persistent`` itself. A lane gets a tensor made by
    ``alloc(persistent)`` once per scope (same shape, dtype and device by
    default) and reused for the lifetime of the scope.
    """
    scope = current_scope()
    if not scope.is_lane:
        return persistent
    key = (id(owner), name)
    buf = scope.buffers.get(key)
    if buf is None or buf.shape != persistent.shape or buf.dtype != persistent.dtype:
        if scope.frozen:
            raise LaneBufferNotReserved(
                f"lane '{scope.name}' has no reserved buffer {name!r} "
                f"for {type(owner).__name__}; extend the lane warm-up"
            )
        buf = alloc(persistent)
        scope.buffers[key] = buf
    return buf


_MISSING = object()


def scoped_get(owner: object, name: str, default: Any = None) -> Any:
    """Read small per-runner state; the main runner reads ``owner.name``."""
    scope = current_scope()
    if not scope.is_lane:
        return getattr(owner, name, default)
    value = scope.state.get((id(owner), name), _MISSING)
    return default if value is _MISSING else value


def scoped_set(owner: object, name: str, value: Any) -> None:
    """Write small per-runner state; the main runner writes ``owner.name``."""
    scope = current_scope()
    if not scope.is_lane:
        setattr(owner, name, value)
    else:
        scope.state[(id(owner), name)] = value


_LANE_SUPPORT: dict[type, tuple[str, ...]] = {}


def register_lane_support(model_cls: type, scoped: Iterable[str]) -> None:
    """Declare that ``model_cls`` routes all its shared state through scopes.

    ``scoped`` lists what was moved (for logs and reviews), e.g.
    ``("Qwen4ExpModel.topk_indices_buffer", ...)``.
    """
    _LANE_SUPPORT[model_cls] = tuple(scoped)


def lane_support(model: object) -> tuple[bool, str]:
    """Whether a lane may run ``model``, with the reason when it may not."""
    for cls in type(model).__mro__:
        if cls in _LANE_SUPPORT:
            return True, f"{cls.__name__}: {len(_LANE_SUPPORT[cls])} scoped items"
    return False, f"{type(model).__name__} has not declared lane support"
