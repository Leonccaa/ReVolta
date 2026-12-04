# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Default pixel limits on top of the merged ``mm_processor_kwargs``.

For processors that take ``size.shortest_edge`` / ``size.longest_edge`` as
pixel counts, with ``min_pixels`` / ``max_pixels`` as aliases (Qwen-VL style).
"""

from collections.abc import Mapping
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)


def resolve_default(value: Any, operator_value: Any, default: Any) -> tuple[Any, str]:
    """Return the effective value and its source.

    ``value`` comes from the merged operator and request kwargs and
    ``operator_value`` from the operator kwargs alone; ``None`` means unset.
    """
    if value is None:
        return default, "default"
    return value, "operator" if value == operator_value else "request"


def _max_pixels(kwargs: Mapping[str, Any]) -> int | None:
    if (max_pixels := kwargs.get("max_pixels")) is not None:
        return max_pixels
    return (kwargs.get("size") or {}).get("longest_edge")


def apply_default_max_pixels(
    merged: dict[str, Any],
    operator: Mapping[str, Any],
    scope: str,
    default_size: Mapping[str, int],
    default_max_pixels: int,
    label: str,
) -> None:
    """Complete ``merged[scope]["size"]`` with the effective pixel limits.

    ``merged`` is the model's merged kwargs for the request and ``operator``
    for no request. ``default_max_pixels`` applies only when neither
    ``max_pixels`` nor ``size.longest_edge`` is set; as in the processors,
    ``max_pixels`` wins when both are. Other keys, such as ``min_pixels`` and
    ``do_resize``, do not change whether the default applies. The other size
    edge falls back to ``default_size``, the processor's own value.
    """
    kwargs = dict(merged.get(scope) or {})
    value, source = resolve_default(
        _max_pixels(kwargs), _max_pixels(operator.get(scope) or {}), default_max_pixels
    )
    kwargs["size"] = {**dict(default_size), **(kwargs.get("size") or {})}
    kwargs["size"]["longest_edge"] = value
    merged[scope] = kwargs
    logger.info_once("%s max_pixels=%d source=%s", label, value, source)
