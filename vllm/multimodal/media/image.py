# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import struct
from contextlib import contextmanager
from functools import partial
from io import BytesIO
from pathlib import Path

import numpy as np
import pybase64
import torch
from PIL import Image, TiffImagePlugin

from vllm.utils.serial_utils import tensor2base64

from ..image import convert_image_mode, normalize_image, open_image
from .base import LazyMediaWithBytes, MediaIO, MediaWithBytes
from .budget import MediaBudget

MAGIC_NUMPY_PREFIX = b"\x93NUMPY"  # https://numpy.org/devdocs/reference/generated/numpy.lib.format.html#format-version-1-0


@contextmanager
def _image_load_errors():
    try:
        yield
    except (
        OSError,
        Image.UnidentifiedImageError,
        # Corrupt chunk structure (e.g. a broken PNG) and images over
        # PIL's own pixel cap are client errors too, not server errors.
        SyntaxError,
        Image.DecompressionBombError,
    ) as e:
        raise ValueError(f"Failed to load image: {e}") from e


def _webp_canvas_size(data: bytes) -> tuple[int, int] | None:
    """Read the canvas size of a WebP file from its header; None for others."""
    if data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        return None
    chunk = data[12:16]
    width = height = 0
    if len(data) >= 30:
        if chunk == b"VP8 " and data[23:26] == b"\x9d\x01\x2a":
            width, height = (v & 0x3FFF for v in struct.unpack_from("<HH", data, 26))
        elif chunk == b"VP8L" and data[20] == 0x2F:
            (bits,) = struct.unpack_from("<I", data, 21)
            width, height = (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
        elif chunk == b"VP8X":
            width = int.from_bytes(data[24:27], "little") + 1
            height = int.from_bytes(data[27:30], "little") + 1
    if not width or not height:
        raise Image.UnidentifiedImageError("Invalid WebP canvas size")
    return width, height


def _tiff_directory_tags(
    data: bytes, directory: TiffImagePlugin.ImageFileDirectory_v2
) -> set[int]:
    endian = "<" if data[:2] == b"II" else ">"
    bigtiff = data[2:4] in (b"+\0", b"\0+")
    offset = directory.offset
    count_struct = struct.Struct(endian + ("Q" if bigtiff else "H"))
    entry_struct = struct.Struct(endian + ("H18x" if bigtiff else "H10x"))
    if offset is None or offset + count_struct.size > len(data):
        raise Image.UnidentifiedImageError("Invalid TIFF directory offset")
    (count,) = count_struct.unpack_from(data, offset)
    start = offset + count_struct.size
    end = start + count * entry_struct.size
    if end > len(data):
        raise Image.UnidentifiedImageError("Incomplete TIFF directory")

    # Pillow and libtiff must account for the same directory entries.
    tags = {tag for (tag,) in entry_struct.iter_unpack(memoryview(data)[start:end])}
    if len(tags) != count:
        raise Image.UnidentifiedImageError("Duplicate TIFF directory tags")
    return tags


def _decode_size(image: Image.Image, data: bytes) -> tuple[int, int]:
    """The raster size to charge: the image, or one TIFF tile if that is larger."""
    size = image.size
    if isinstance(image, TiffImagePlugin.TiffImageFile):
        tags = image.tag_v2
        directory_tags = _tiff_directory_tags(data, tags)
        if not directory_tags.isdisjoint(
            (
                TiffImagePlugin.TILEWIDTH,
                TiffImagePlugin.TILELENGTH,
                TiffImagePlugin.TILEOFFSETS,
            )
        ):
            width = tags.get(TiffImagePlugin.TILEWIDTH)
            height = tags.get(TiffImagePlugin.TILELENGTH)
            if not (
                isinstance(width, int)
                and isinstance(height, int)
                and width > 0
                and height > 0
            ):
                raise Image.UnidentifiedImageError("Invalid TIFF tile size")
            # The native decoder reads a whole tile, including any edge padding.
            if width * height > size[0] * size[1]:
                return width, height
    return size


class ImageMediaIO(MediaIO[Image.Image]):
    """Configuration values can be user-provided either by --media-io-kwargs or
    by the runtime API field "media_io_kwargs". Ensure proper validation and
    error handling.
    """

    def __init__(
        self, image_mode: str = "RGB", *, budget: MediaBudget | None = None, **kwargs
    ) -> None:
        super().__init__()

        self.budget = budget or MediaBudget()
        self.image_mode = image_mode
        # `kwargs` contains custom arguments from
        # --media-io-kwargs for this modality, merged with
        # per-request runtime media_io_kwargs via merge_kwargs().
        # They can be passed to the underlying
        # media loaders (e.g. custom implementations)
        # for flexible control.
        self.kwargs = kwargs

        # Extract RGBA background color from kwargs if provided
        # Default to white background for backward compatibility
        rgba_bg = kwargs.get("rgba_background_color", (255, 255, 255))
        # Convert list to tuple for consistency
        if isinstance(rgba_bg, list):
            rgba_bg = tuple(rgba_bg)

        # Validate rgba_background_color format
        if not (
            isinstance(rgba_bg, tuple)
            and len(rgba_bg) == 3
            and all(isinstance(c, int) and 0 <= c <= 255 for c in rgba_bg)
        ):
            raise ValueError(
                "rgba_background_color must be a list or tuple of 3 integers "
                "in the range [0, 255]."
            )
        self.rgba_background_color = rgba_bg

    def _convert_image_mode(
        self, image: Image.Image | MediaWithBytes[Image.Image]
    ) -> Image.Image:
        """Convert image mode with custom background color."""
        if isinstance(image, MediaWithBytes):
            image = image.media
        return convert_image_mode(image, self.image_mode, self.rgba_background_color)

    def load_bytes(self, data: bytes) -> MediaWithBytes[Image.Image]:
        # Only read the header here. The pixels are decoded on the first
        # access of `.media`, which the multi-modal processor does only for
        # items that miss its cache.
        with _image_load_errors():
            # Pillow allocates the WebP canvas while opening the file.
            if (webp_size := _webp_canvas_size(data)) is not None:
                self.budget.check_image_size(*webp_size)
            open_image(BytesIO(data)).close()
        return LazyMediaWithBytes(partial(self._decode_bytes, data), data)

    def _decode_bytes(self, data: bytes) -> Image.Image:
        with _image_load_errors():
            webp_size = _webp_canvas_size(data)
            if webp_size is not None:
                self.budget.charge_image_size(*webp_size)
            image = open_image(BytesIO(data))
            if webp_size is None:
                self.budget.charge_image_size(*_decode_size(image, data))
            elif image.size != webp_size:
                raise Image.UnidentifiedImageError("Inconsistent WebP canvas size")
        return self._decode(image)

    def _decode(self, image: Image.Image) -> Image.Image:
        with _image_load_errors():
            image = normalize_image(image)
            image.load()
            return self._convert_image_mode(image)

    def load_base64(self, media_type: str, data: str) -> MediaWithBytes[Image.Image]:
        return self.load_bytes(pybase64.b64decode(data, validate=True))

    def load_file(self, filepath: Path) -> MediaWithBytes[Image.Image]:
        return self.load_bytes(filepath.read_bytes())

    def encode_base64(
        self,
        media: Image.Image,
        *,
        image_format: str = "PNG",
    ) -> str:
        image = media

        with BytesIO() as buffer:
            image = self._convert_image_mode(image)
            image.save(buffer, image_format)
            data = buffer.getvalue()

        return pybase64.b64encode(data).decode("utf-8")


class ImageEmbeddingMediaIO(MediaIO[torch.Tensor]):
    """Image embedding MediaIO implementation.

    Configuration values can be user-provided either by --media-io-kwargs or
    by the runtime API field "media_io_kwargs". Ensure proper validation and
    error handling.
    """

    def __init__(self) -> None:
        super().__init__()

    def _load_pickled_torch(self, data: bytes) -> torch.Tensor:
        buffer = BytesIO(data)
        # Enable sparse tensor integrity checks to prevent out-of-bounds
        # writes from maliciously crafted tensors
        with torch.sparse.check_sparse_tensor_invariants():
            tensor = torch.load(buffer, weights_only=True)
            return tensor.to_dense()

    def _load_numpy(self, data: bytes) -> torch.Tensor:
        with BytesIO(data) as buffer:
            return torch.from_numpy(np.load(buffer))

    def load_bytes(self, data: bytes) -> torch.Tensor:
        if data[:6] == MAGIC_NUMPY_PREFIX:
            return self._load_numpy(data)

        return self._load_pickled_torch(data)

    def load_base64(self, media_type: str, data: str) -> torch.Tensor:
        return self.load_bytes(pybase64.b64decode(data, validate=True))

    def load_file(self, filepath: Path) -> torch.Tensor:
        if filepath.suffix == ".npy":
            return torch.from_numpy(np.load(filepath))

        with torch.sparse.check_sparse_tensor_invariants():
            tensor = torch.load(filepath, weights_only=True)
            return tensor.to_dense()

    def encode_base64(self, media: torch.Tensor) -> str:
        return tensor2base64(media)
