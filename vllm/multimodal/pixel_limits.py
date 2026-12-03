# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Default pixel limits on top of the merged ``mm_processor_kwargs``.

For processors that take ``size.shortest_edge`` / ``size.longest_edge`` as
pixel counts, with ``min_pixels`` / ``max_pixels`` as aliases (Qwen-VL style).
"""

import math
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, cast

from vllm.config.multimodal import _merge_mm_processor_kwargs
from vllm.logger import init_logger
from vllm.multimodal.parse import ImageSize
from vllm.multimodal.processing.context import _resolve_mm_processor_kwargs

if TYPE_CHECKING:
    from vllm.multimodal.processing.context import BaseProcessingInfo

logger = init_logger(__name__)


def complete_size_aliases(mm_kwargs: Mapping[str, object]) -> dict[str, object]:
    """Complete missing Qwen-VL size aliases.

    Qwen-VL accepts ``size.shortest_edge`` / ``min_pixels`` and
    ``size.longest_edge`` / ``max_pixels`` as equivalent controls. When
    only one representation is provided with a non-``None`` value, add the
    missing equivalent representation. If both are already present, leave
    them unchanged even when their values conflict.

    Apply this independently to the flat kwargs and to each existing
    ``images_kwargs`` / ``videos_kwargs`` mapping. Values are not propagated
    between these mappings.
    """
    # From Qwen2VLProcessingInfo._complete_mm_processor_size_aliases
    # (vllm-project/vllm#56372).

    def add_missing_size_aliases(
        kwargs: Mapping[str, object],
    ) -> dict[str, object]:
        """Add missing size aliases within a kwargs mapping."""
        out_kwargs = dict(kwargs)
        # Copy `size` separately because `out_kwargs` is a shallow copy and
        # size edges may be added below.
        raw_size = cast(
            Mapping[str, object] | None,
            out_kwargs.get("size"),
        )
        size_kwargs = {} if raw_size is None else dict(raw_size)

        for edge_key, pixel_key in (
            ("shortest_edge", "min_pixels"),
            ("longest_edge", "max_pixels"),
        ):
            # Add the pixel alias from `size` when only the size edge is
            # present.
            if pixel_key not in out_kwargs:
                if edge_key in size_kwargs and size_kwargs[edge_key] is not None:
                    out_kwargs[pixel_key] = size_kwargs[edge_key]
                continue

            pixel_value = out_kwargs[pixel_key]
            # HF treats `min_pixels` / `max_pixels` set to None as no size
            # override, so do not propagate them to the equivalent size edge.
            if pixel_value is None:
                continue

            # Add the size edge when only the pixel alias is present.
            if edge_key not in size_kwargs:
                size_kwargs[edge_key] = pixel_value
                out_kwargs["size"] = size_kwargs

        return out_kwargs

    prepared_mm_kwargs = add_missing_size_aliases(mm_kwargs)
    # Complete aliases independently inside existing image/video kwargs;
    # flat values are not copied into the nested mappings.
    for nested_kwargs_key in ("images_kwargs", "videos_kwargs"):
        nested_kwargs = prepared_mm_kwargs.get(nested_kwargs_key)
        if isinstance(nested_kwargs, Mapping):
            prepared_mm_kwargs[nested_kwargs_key] = add_missing_size_aliases(
                nested_kwargs
            )

    return prepared_mm_kwargs


def merge_mm_kwargs_with_size_aliases(
    info: "BaseProcessingInfo",
    mm_kwargs: Mapping[str, object],
) -> dict[str, Any]:
    """Merge and resolve configured and request ``mm_processor_kwargs``.

    As ``BaseProcessingInfo._merge_and_resolve_mm_processor_kwargs``, but the
    size aliases are completed in the configured kwargs as well as in the
    request, so that within one source a scoped ``size`` edge also takes
    precedence over a flat ``min_pixels`` / ``max_pixels``.
    """
    mm_config = info.ctx.model_config.get_multimodal_config()
    configured = mm_config.mm_processor_kwargs or {}
    merged = _merge_mm_processor_kwargs(
        complete_size_aliases(configured),
        complete_size_aliases(mm_kwargs),
    )
    return _resolve_mm_processor_kwargs(
        merged,
        supported_mm_processor_kwargs=info.supported_mm_processor_kwargs,
    )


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

    ``merged`` comes from :func:`merge_mm_kwargs_with_size_aliases` for the
    request and ``operator`` for no request. Only an explicit ``max_pixels`` or
    ``size.longest_edge`` replaces ``default_max_pixels``; ``min_pixels`` and
    ``do_resize`` keep it. The other size edge falls back to ``default_size``,
    the processor's own value.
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
    Without resizing, the processor takes any aligned size within
    ``max_pixels``.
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
