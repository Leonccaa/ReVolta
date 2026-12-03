# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Default pixel limits on top of the merged ``mm_processor_kwargs``.

For processors that take ``size.shortest_edge`` / ``size.longest_edge`` as
pixel counts, with ``min_pixels`` / ``max_pixels`` as aliases (Qwen-VL style).
"""

import math
from collections.abc import Callable, Mapping
from typing import Any

from vllm.logger import init_logger
from vllm.multimodal.parse import ImageSize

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
    if "max_pixels" in kwargs:
        kwargs["max_pixels"] = value
    merged[scope] = kwargs
    logger.info_once("%s max_pixels=%d source=%s", label, value, source)


def max_image_tokens(
    *,
    max_pixels: int,
    min_pixels: int,
    factor: int,
    do_resize: bool,
    resize: Callable[[int, int, int, int, int], tuple[int, int]],
    count: Callable[[int, int], int],
) -> tuple[ImageSize, int]:
    """Return an input size with the most tokens for one image, and the count.

    ``resize`` is the processor's own ``smart_resize(height, width, factor,
    min_pixels, max_pixels)`` and ``count`` gives the tokens of a processed
    height and width. With resizing, the candidates are the aligned grids
    within the 200:1 input ratio, plus the narrowest inputs at that ratio,
    whose rounded size can exceed it (80 x 15,960 resizes to 64 x 15,968).
    Without resizing, ``max_pixels`` is the largest area the processor or the
    media loader accepts, and any aligned size within it is taken as is.
    """
    cells = max(1, max_pixels // factor**2)
    if do_resize:
        candidates = []
        for rows in range(1, math.isqrt(cells * 200) + 1):
            cols = min(cells // rows, rows * 200)
            if cols and rows <= cols * 200:
                candidates.append((rows * factor, cols * factor))
        for width in range(1, math.isqrt(max_pixels // 200) + 2 * factor):
            cols = max(1, round(width / factor))
            candidates.append((200 * width, width))
            candidates.append((min(200 * width, cells // cols * factor), width))
        candidates += [(width, height) for height, width in candidates]
    else:
        candidates = [
            (rows * factor, cells // rows * factor) for rows in range(1, cells + 1)
        ]

    def tokens(size: tuple[int, int]) -> int:
        height, width = size
        if min(height, width) <= 0:
            return 0
        if do_resize:
            try:
                height, width = resize(height, width, factor, min_pixels, max_pixels)
            except ValueError:  # The processor rejects this input size.
                return 0
        return count(height, width)

    # Prefer the most square input among equal counts.
    height, width = max(candidates, key=lambda size: (tokens(size), -max(size)))
    return ImageSize(width=width, height=height), tokens((height, width))
