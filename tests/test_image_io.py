import io

import numpy as np
import pytest
from PIL import Image

from app.errors import EmptyFileError, ImageSizeError, InvalidImageError
from app.image_io import decode_image, to_gray
from tests.conftest import make_image


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "BMP", "WEBP"])
def test_supported_formats(settings, fmt):
    rgb = decode_image(make_image(fmt), settings)
    assert rgb.shape == (150, 200, 3) and rgb.dtype == np.uint8


def test_empty(settings):
    with pytest.raises(EmptyFileError):
        decode_image(b"", settings)


def test_not_an_image(settings):
    with pytest.raises(InvalidImageError):
        decode_image(b"hello world, not an image", settings)


def test_truncated(settings):
    with pytest.raises(InvalidImageError):
        decode_image(make_image("PNG")[:100], settings)


def test_unsupported_format(settings):
    buffer = io.BytesIO()
    Image.new("RGB", (60, 60)).save(buffer, format="GIF")
    with pytest.raises(InvalidImageError):
        decode_image(buffer.getvalue(), settings)


def test_too_small(settings):
    with pytest.raises(ImageSizeError):
        decode_image(make_image(size=(10, 10)), settings)


def test_too_many_pixels(settings):
    from dataclasses import replace
    with pytest.raises(ImageSizeError):
        decode_image(make_image(size=(200, 150)), replace(settings, max_image_pixels=1000))


def test_rgba_and_grayscale(settings):
    assert decode_image(make_image("PNG", mode="RGBA"), settings).shape[2] == 3
    assert decode_image(make_image("PNG", mode="L"), settings).shape[2] == 3


def test_to_gray(settings):
    gray = to_gray(decode_image(make_image(), settings))
    assert gray.ndim == 2 and gray.dtype == np.uint8
