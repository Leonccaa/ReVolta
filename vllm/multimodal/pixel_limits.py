# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Default pixel limits on top of the merged ``mm_processor_kwargs``.

For processors that take ``size.shortest_edge`` / ``size.longest_edge`` as
pixel counts, with ``min_pixels`` / ``max_pixels`` as aliases (Qwen-VL style).
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

from vllm.config.multimodal import _merge_mm_processor_kwargs
from vllm.logger import init_logger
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
