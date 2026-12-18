# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runner scopes: the single interface between lanes and shared model state.

A lane runs a forward on its own thread with the main runner's model objects.
``lane_scope`` is the one entry point: it switches the thread's forward
context, workspace manager, TP/DCP collectives and stream. Other code only
calls ``in_lane`` / ``scope_key`` and keeps per-runner state with
``scoped_buffer`` / ``scoped_get`` / ``scoped_set``; outside a lane they
return what the code did before. In torch.compile'd code, read scoped buffers
from an opaque custom op, never from the traced module body. Models declare
lane support with ``register_lane_support``.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

import torch

__all__ = [
    "RunnerScope",
    "current_scope",
    "in_lane",
    "lane_scope",
    "lane_reserve",
    "lane_support",
    "register_lane_support",
    "scope_key",
    "scoped_buffer",
    "scoped_get",
    "scoped_max_tokens",
    "scoped_set",
]


@dataclass(eq=False)
class RunnerScope:
    """Per-runner state for one execution lane."""

    name: str
    stream: torch.cuda.Stream | None = None
    buffers: dict[tuple[int, str], torch.Tensor] = field(default_factory=dict)
    state: dict[tuple[int, str], Any] = field(default_factory=dict)
    # Set after the lane's warm-up: memory is tight (PLE and host KV offload
    # exist because the model barely fits), so every lane buffer must be
    # allocated before memory profiling. A frozen scope never allocates.
    frozen: bool = False
    # Tokens in the lane's largest forward (its full tier's chunk): the rows
    # of its per-token buffers.
    max_tokens: int = 0
    # A scope whose buffers this one uses instead of its own (the twin lane
    # runner of prefill_lane_config.twin_pipeline borrows the lane runner's):
    # the two runners queue work in turn, swapping only at a TP collective,
    # so a buffer no forward keeps across one is never live in both. Those
    # kept across one (scoped_buffer across_collectives) and per-runner
    # state (scoped_get / scoped_set) stay this scope's.
    lender: RunnerScope | None = None

    def freeze(self) -> None:
        self.frozen = True

    def reserved_bytes(self) -> int:
        # DCP and MTP can share storage. Count the allocation, including padding, once.
        storages: dict[tuple[torch.device, int], int] = {}
        for buf in self.buffers.values():
            storage = buf.untyped_storage()
            storages[buf.device, storage.data_ptr()] = storage.nbytes()
        return sum(storages.values())


MAIN_SCOPE = RunnerScope(name="main")

_local = threading.local()


def current_scope() -> RunnerScope:
    return _local.__dict__.get("scope", MAIN_SCOPE)


def in_lane() -> bool:
    return "scope" in _local.__dict__


def scope_key() -> str:
    """A key that separates cache entries of different runners."""
    return current_scope().name


@contextlib.contextmanager
def lane_scope(scope: RunnerScope, *, workspace_manager: Any) -> Iterator[RunnerScope]:
    """Run the body as lane ``scope`` on the calling thread."""
    assert not in_lane(), "lane scopes do not nest"
    from vllm.distributed.parallel_state import use_tp_lane
    from vllm.forward_context import (
        drop_thread_local_forward_context,
        use_thread_local_forward_context,
    )
    from vllm.v1.worker.workspace import use_thread_workspace_manager

    _local.scope = scope
    use_thread_local_forward_context()
    try:
        with contextlib.ExitStack() as stack:
            stack.enter_context(use_thread_workspace_manager(workspace_manager))
            stack.enter_context(use_tp_lane())
            if scope.stream is not None:  # None only in CPU tests
                stack.enter_context(torch.cuda.stream(scope.stream))
            yield scope
    finally:
        drop_thread_local_forward_context()
        del _local.scope


def scoped_max_tokens(main_tokens: int) -> int:
    """Rows of a per-token buffer the running runner creates: ``main_tokens``
    (VllmConfig.main_step_max_tokens) on the main path, the lane's largest
    chunk in a lane."""
    scope = _local.__dict__.get("scope")
    return main_tokens if scope is None else scope.max_tokens


def scoped_buffer(
    owner: object,
    name: str,
    persistent: torch.Tensor,
    per_token: bool = False,
    across_collectives: bool = False,
) -> torch.Tensor:
    """The runner's own copy of a scratch tensor kept on ``owner``.

    The main runner gets ``persistent`` itself. A lane gets a tensor like it,
    made once per scope (before the scope is frozen) and then reused.
    ``per_token``: dimension 0 counts tokens; the main path sized it for its
    step, a lane's copy has a row for each token of its largest chunk.
    ``across_collectives``: a forward writes it before a TP collective and
    reads it after one, so a scope with a lender (RunnerScope.lender) keeps
    a copy of its own: the lender's forward runs between the two.
    """
    scope = _local.__dict__.get("scope")
    if scope is None:
        return persistent
    if scope.lender is not None and not across_collectives:
        scope = scope.lender
    key = (id(owner), name)
    buf = scope.buffers.get(key)
    if buf is None:
        if scope.frozen:
            raise RuntimeError(
                f"lane '{scope.name}' has no reserved buffer {name!r} "
                f"for {type(owner).__name__}; extend the lane warm-up"
            )
        if per_token:
            buf = persistent.new_empty((scope.max_tokens, *persistent.shape[1:]))
        else:
            buf = torch.empty_like(persistent)
        scope.buffers[key] = buf
    return buf


_MISSING = object()


def scoped_get(owner: object, name: str, default: Any = None) -> Any:
    """Read small per-runner state; the main runner reads ``owner.name``."""
    scope = _local.__dict__.get("scope")
    if scope is None:
        return getattr(owner, name, default)
    value = scope.state.get((id(owner), name), _MISSING)
    return default if value is _MISSING else value


def scoped_set(owner: object, name: str, value: Any) -> None:
    """Write small per-runner state; the main runner writes ``owner.name``."""
    scope = _local.__dict__.get("scope")
    if scope is None:
        setattr(owner, name, value)
    else:
        scope.state[(id(owner), name)] = value


_LANE_SUPPORT: dict[
    type,
    tuple[
        tuple[str, ...],
        Callable[[Any, int], None] | None,
        Callable[[Any], str | None] | None,
    ],
] = {}


def register_lane_support(
    model_cls: type,
    scoped: Iterable[str],
    reserve: Callable[[Any, int], None] | None = None,
    unsupported: Callable[[Any], str | None] | None = None,
) -> None:
    """Declare that ``model_cls`` routes all its shared state through scopes.

    ``scoped`` lists what was moved (for logs and reviews).
    ``reserve(model, max_tokens)`` runs inside the lane scope before memory
    profiling and creates the scoped buffers the profile warm-up does not
    reach (attention-only scratch, prefill-only kernels), sized for lane
    chunks of up to ``max_tokens``.
    ``unsupported(model)`` returns why a particular instance cannot run in a
    lane (e.g. a variant with extra per-step state), or None.
    """
    _LANE_SUPPORT[model_cls] = (tuple(scoped), reserve, unsupported)


def _registration(model: object) -> tuple[type, tuple] | None:
    for cls in type(model).__mro__:
        if cls in _LANE_SUPPORT:
            return cls, _LANE_SUPPORT[cls]
    return None


def lane_support(model: object) -> tuple[bool, str]:
    """Whether a lane may run ``model``, with the reason when it may not."""
    found = _registration(model)
    if found is None:
        return False, f"{type(model).__name__} has not declared lane support"
    cls, (scoped, _, unsupported) = found
    reason = unsupported(model) if unsupported is not None else None
    if reason is not None:
        return False, f"{type(model).__name__}: {reason}"
    return True, f"{cls.__name__}: {len(scoped)} scoped items"


def lane_reserve(model: object) -> Callable[[Any, int], None] | None:
    """The model's ``reserve`` callback, if it declared one."""
    found = _registration(model)
    return None if found is None else found[1][1]
