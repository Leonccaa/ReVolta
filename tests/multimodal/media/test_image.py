# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import struct
import zlib
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, TiffImagePlugin, features

from vllm import envs
from vllm.multimodal.media import ImageMediaIO
from vllm.multimodal.media.budget import MediaBudget

pytestmark = pytest.mark.cpu_test

ASSETS_DIR = Path(__file__).parent.parent / "assets"
assert ASSETS_DIR.exists()


def test_image_media_io_rgba_custom_background(tmp_path):
    """Test RGBA to RGB conversion with custom background colors."""
    # Create a simple RGBA image with transparent and opaque pixels
    rgba_image = Image.new("RGBA", (10, 10), (255, 0, 0, 255))  # Red with full opacity

    # Make top-left quadrant transparent
    for i in range(5):
        for j in range(5):
            rgba_image.putpixel((i, j), (0, 0, 0, 0))  # Fully transparent

    # Save the test image to tmp_path
    test_image_path = tmp_path / "test_rgba.png"
    rgba_image.save(test_image_path)

    # Test 1: Default white background (backward compatibility)
    image_io_default = ImageMediaIO()
    converted_default = image_io_default.load_file(test_image_path)
    default_numpy = np.array(converted_default)

    # Check transparent pixels are white
    assert default_numpy[0][0][0] == 255  # R
    assert default_numpy[0][0][1] == 255  # G
    assert default_numpy[0][0][2] == 255  # B
    # Check opaque pixels remain red
    assert default_numpy[5][5][0] == 255  # R
    assert default_numpy[5][5][1] == 0  # G
    assert default_numpy[5][5][2] == 0  # B

    # Test 2: Custom black background via kwargs
    image_io_black = ImageMediaIO(rgba_background_color=(0, 0, 0))
    converted_black = image_io_black.load_file(test_image_path)
    black_numpy = np.array(converted_black)

    # Check transparent pixels are black
    assert black_numpy[0][0][0] == 0  # R
    assert black_numpy[0][0][1] == 0  # G
    assert black_numpy[0][0][2] == 0  # B
    # Check opaque pixels remain red
    assert black_numpy[5][5][0] == 255  # R
    assert black_numpy[5][5][1] == 0  # G
    assert black_numpy[5][5][2] == 0  # B

    # Test 3: Custom blue background via kwargs (as list)
    image_io_blue = ImageMediaIO(rgba_background_color=[0, 0, 255])
    converted_blue = image_io_blue.load_file(test_image_path)
    blue_numpy = np.array(converted_blue)

    # Check transparent pixels are blue
    assert blue_numpy[0][0][0] == 0  # R
    assert blue_numpy[0][0][1] == 0  # G
    assert blue_numpy[0][0][2] == 255  # B

    # Test 4: Test with load_bytes method
    with open(test_image_path, "rb") as f:
        image_data = f.read()

    image_io_green = ImageMediaIO(rgba_background_color=(0, 255, 0))
    converted_green = image_io_green.load_bytes(image_data)
    green_numpy = np.array(converted_green)

    # Check transparent pixels are green
    assert green_numpy[0][0][0] == 0  # R
    assert green_numpy[0][0][1] == 255  # G
    assert green_numpy[0][0][2] == 0  # B


def test_image_media_io_rgba_background_color_validation():
    """Test that invalid rgba_background_color values are properly rejected."""

    # Test invalid types
    with pytest.raises(
        ValueError, match="rgba_background_color must be a list or tuple"
    ):
        ImageMediaIO(rgba_background_color="255,255,255")

    with pytest.raises(
        ValueError, match="rgba_background_color must be a list or tuple"
    ):
        ImageMediaIO(rgba_background_color=255)

    # Test wrong number of elements
    with pytest.raises(
        ValueError, match="rgba_background_color must be a list or tuple"
    ):
        ImageMediaIO(rgba_background_color=(255, 255))

    with pytest.raises(
        ValueError, match="rgba_background_color must be a list or tuple"
    ):
        ImageMediaIO(rgba_background_color=(255, 255, 255, 255))

    # Test non-integer values
    with pytest.raises(
        ValueError, match="rgba_background_color must be a list or tuple"
    ):
        ImageMediaIO(rgba_background_color=(255.0, 255.0, 255.0))

    with pytest.raises(
        ValueError, match="rgba_background_color must be a list or tuple"
    ):
        ImageMediaIO(rgba_background_color=(255, "255", 255))

    # Test out of range values
    with pytest.raises(
        ValueError, match="rgba_background_color must be a list or tuple"
    ):
        ImageMediaIO(rgba_background_color=(256, 255, 255))

    with pytest.raises(
        ValueError, match="rgba_background_color must be a list or tuple"
    ):
        ImageMediaIO(rgba_background_color=(255, -1, 255))

    # Test that valid values work
    ImageMediaIO(rgba_background_color=(0, 0, 0))  # Should not raise
    ImageMediaIO(rgba_background_color=[255, 255, 255])  # Should not raise
    ImageMediaIO(rgba_background_color=(128, 128, 128))  # Should not raise


def test_image_media_io_load_bytes(tmp_path):
    """Test load_bytes with valid and invalid image data."""
    # Save a valid RGB image to use as source bytes
    valid_image = Image.new("RGB", (8, 8), (100, 150, 200))
    valid_path = tmp_path / "valid.png"
    valid_image.save(valid_path)

    valid_data = valid_path.read_bytes()

    # Test 1: Valid image bytes load successfully and are fully decoded
    image_io = ImageMediaIO()
    result = image_io.load_bytes(valid_data)

    # Check the returned media is a properly loaded image
    assert isinstance(result.media, Image.Image)
    assert result.media.size == (8, 8)
    assert result.media.getpixel((0, 0)) == (100, 150, 200)

    # Test 2: Garbage bytes raise ValueError
    with pytest.raises(ValueError, match="Failed to load image"):
        image_io.load_bytes(b"not an image")

    # Test 3: Truncated PNG header raises ValueError
    with pytest.raises(ValueError, match="Failed to load image"):
        image_io.load_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 10)

    # Test 4: Real PNG truncated mid-stream raises ValueError
    with pytest.raises(ValueError, match="Failed to load image"):
        image_io.load_bytes(valid_data[: len(valid_data) // 2])

    # Test 5: Empty bytes raise ValueError
    with pytest.raises(ValueError, match="Failed to load image"):
        image_io.load_bytes(b"")


def test_image_media_io_broken_png_rejected():
    """A PNG with a corrupted chunk structure is a client error: Pillow raises
    SyntaxError, which is not an OSError (upstream vLLM #62704)."""
    # Stray bytes between the IDAT CRC and IEND make Pillow read a bogus
    # chunk header (sample from upstream vLLM #62704).
    data = bytes.fromhex(
        "89504e470d0a1a0a0000000d4948445200000004000000040806000000a9f19e"
        "7e000000144944415478da63fccfc0c0c0c0c0c0c0c0c0c000000e0001ff02ab"
        "ce36890000000049454e44ae426082"
    )
    # The header parses; the pixels are decoded on the first `.media` access.
    image = ImageMediaIO().load_bytes(data)
    with pytest.raises(ValueError, match="Failed to load image") as exc_info:
        _ = image.media
    assert isinstance(exc_info.value.__cause__, SyntaxError)


def test_image_media_io_decompression_bomb_rejected(tmp_path, monkeypatch):
    """Images over Pillow's own pixel cap are rejected in Image.open, before
    our pixel budget runs; they must surface as ValueError, not a 500."""
    path = tmp_path / "big.png"
    Image.new("RGB", (8, 8)).save(path)
    # Pillow raises DecompressionBombError above 2 * MAX_IMAGE_PIXELS.
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10)
    with pytest.raises(ValueError, match="Failed to load image") as exc_info:
        ImageMediaIO().load_bytes(path.read_bytes())
    assert isinstance(exc_info.value.__cause__, Image.DecompressionBombError)


def test_image_media_io_load_file(tmp_path):
    """Test load_file with valid and invalid image files."""
    # Save a valid RGB image to disk
    valid_image = Image.new("RGB", (4, 4), (10, 20, 30))
    valid_path = tmp_path / "valid.png"
    valid_image.save(valid_path)

    # Test 1: Valid image file loads successfully and is fully decoded
    image_io = ImageMediaIO()
    result = image_io.load_file(valid_path)

    # Check the returned media is a properly loaded image
    assert isinstance(result.media, Image.Image)
    assert result.media.size == (4, 4)
    assert result.media.getpixel((0, 0)) == (10, 20, 30)

    # Test 2: File with garbage content raises ValueError
    bad_file = tmp_path / "bad.png"
    bad_file.write_bytes(b"this is not an image")

    with pytest.raises(ValueError, match="Failed to load image"):
        image_io.load_file(bad_file)

    # Test 3: File with truncated PNG header raises ValueError
    truncated_file = tmp_path / "truncated.png"
    truncated_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 10)

    with pytest.raises(ValueError, match="Failed to load image"):
        image_io.load_file(truncated_file)

    # Test 4: Real PNG file truncated mid-stream raises ValueError
    valid_data = valid_path.read_bytes()
    truncated_real_file = tmp_path / "truncated_real.png"
    truncated_real_file.write_bytes(valid_data[: len(valid_data) // 2])

    with pytest.raises(ValueError, match="Failed to load image"):
        image_io.load_file(truncated_real_file)


def _encode(image: Image.Image, fmt: str, **save_kwargs) -> bytes:
    buffer = BytesIO()
    image.save(buffer, fmt, **save_kwargs)
    return buffer.getvalue()


@pytest.mark.parametrize(
    "fmt",
    [
        "PNG",
        "JPEG",
        "WEBP",
        "GIF",
        "BMP",
        "TIFF",
        "PPM",
        "TGA",
        "DDS",
        "PCX",
        "SGI",
        "JPEG2000",
    ],
)
def test_common_raster_formats_load(fmt):
    data = _encode(Image.new("RGB", (4, 4), (1, 2, 3)), fmt)
    assert ImageMediaIO().load_bytes(data).media.size == (4, 4)


@pytest.mark.parametrize(
    ("fmt", "mode"),
    [
        ("BLP", "P"),
        ("EPS", "RGB"),
        ("ICNS", "RGB"),
        ("ICO", "RGB"),
        pytest.param(
            "AVIF",
            "RGB",
            marks=pytest.mark.skipif(
                not features.check("avif"), reason="Pillow built without AVIF"
            ),
        ),
    ],
)
def test_unsupported_format_rejected_without_decoding(monkeypatch, fmt, mode):
    data = _encode(Image.new(mode, (128, 128)), fmt)

    def no_decode(*args, **kwargs):
        raise AssertionError("decoded a rejected image")

    monkeypatch.setattr(Image.Image, "load", no_decode)
    with pytest.raises(ValueError, match="Failed to load image"):
        ImageMediaIO().load_bytes(data)


@pytest.mark.parametrize(
    ("mode", "save_kwargs"),
    [("RGB", {}), ("RGB", {"lossless": True}), ("RGBA", {})],
    ids=["lossy", "lossless", "extended"],
)
def test_webp_canvas_is_checked_before_open(monkeypatch, mode, save_kwargs):
    # Width and height differ, so that swapping them would be noticed.
    data = _encode(Image.new(mode, (48, 32)), "WEBP", **save_kwargs)
    size_bytes = 48 * 32 * 4

    # The header alone supplies the canvas size. The body is needed to open.
    monkeypatch.setattr(envs, "VLLM_MAX_IMAGE_PIXELS", 48 * 32 - 1, raising=False)
    with pytest.raises(ValueError, match="VLLM_MAX_IMAGE_PIXELS"):
        ImageMediaIO().load_bytes(data[:30])
    monkeypatch.setattr(envs, "VLLM_MAX_IMAGE_PIXELS", 48 * 32, raising=False)

    monkeypatch.setattr(
        envs, "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", size_bytes - 1, raising=False
    )
    with pytest.raises(ValueError, match="VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES"):
        ImageMediaIO()._decode_bytes(data[:30])

    monkeypatch.setattr(
        envs, "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", size_bytes, raising=False
    )
    budget = MediaBudget()
    image = ImageMediaIO(budget=budget).load_bytes(data)
    # Nothing is charged until the pixels are needed.
    assert budget._used["decoded"] == 0
    assert image.media.size == (48, 32)
    assert budget._used["decoded"] == size_bytes


def test_truncated_webp_header_rejected():
    data = _encode(Image.new("RGB", (8, 8)), "WEBP")
    with pytest.raises(ValueError, match="Failed to load image"):
        ImageMediaIO().load_bytes(data[:20])


def test_tiff_charges_a_tile_larger_than_the_image(monkeypatch):
    # One standard 16x16 tile for an 8x8 image, including edge padding.
    tiff = TiffImagePlugin
    tile = zlib.compress(bytes(16 * 16))
    tags = tiff.ImageFileDirectory_v2()
    tags[tiff.IMAGEWIDTH] = tags[tiff.IMAGELENGTH] = 8
    tags[tiff.BITSPERSAMPLE] = (8,)
    tags[tiff.COMPRESSION] = 8  # Deflate
    tags[tiff.PHOTOMETRIC_INTERPRETATION] = 1  # Grayscale
    tags[tiff.TILEWIDTH] = tags[tiff.TILELENGTH] = 16
    tags[tiff.TILEOFFSETS] = (0,)
    tags[tiff.TILEBYTECOUNTS] = (len(tile),)
    with BytesIO() as buffer:
        tags[tiff.TILEOFFSETS] = (tags.save(buffer),)
        buffer.seek(0)
        tags.save(buffer)
        buffer.write(tile)
        data = buffer.getvalue()

    monkeypatch.setattr(
        envs, "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", 1023, raising=False
    )
    with pytest.raises(ValueError, match="VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES"):
        _ = ImageMediaIO().load_bytes(data).media

    monkeypatch.setattr(
        envs, "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", 1024, raising=False
    )
    budget = MediaBudget()
    assert ImageMediaIO(budget=budget).load_bytes(data).media.size == (8, 8)
    assert budget._used["decoded"] == 1024


def test_tiff_rejects_duplicate_directory_entries():
    data = bytearray(_encode(Image.new("L", (8, 8)), "TIFF"))
    (directory_offset,) = struct.unpack_from("<I", data, 4)
    (count,) = struct.unpack_from("<H", data, directory_offset)
    for offset in range(directory_offset + 2, directory_offset + 2 + count * 12, 12):
        (tag,) = struct.unpack_from("<H", data, offset)
        if tag == TiffImagePlugin.PHOTOMETRIC_INTERPRETATION:
            # Give the directory two identical entries for the compression tag.
            struct.pack_into("<H", data, offset, TiffImagePlugin.COMPRESSION)
            break

    with pytest.raises(ValueError, match="Duplicate TIFF directory tags"):
        _ = ImageMediaIO().load_bytes(bytes(data)).media
