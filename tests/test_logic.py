"""Tests of the image processing functions (mylib/image_processing.py)."""

import pytest
from PIL import Image

from mylib.image_processing import resize_image, to_grayscale


@pytest.fixture
def image():
    """A small red image (100 x 50) created in memory."""
    return Image.new("RGB", (100, 50), "red")


@pytest.mark.parametrize("width, height", [(20, 10), (200, 100), (1, 1), (50, 80)])
def test_resize_image_gives_the_requested_size(image, width, height):
    resized = resize_image(image, width, height)
    assert resized.size == (width, height)


def test_resize_image_does_not_modify_the_original(image):
    resize_image(image, 20, 10)
    assert image.size == (100, 50)


@pytest.mark.parametrize("width, height", [(0, 10), (10, 0), (-5, 10), (10, -5)])
def test_resize_image_rejects_invalid_sizes(image, width, height):
    with pytest.raises(ValueError):
        resize_image(image, width, height)


def test_resize_image_rejects_non_images():
    with pytest.raises(TypeError):
        resize_image("not an image", 10, 10)


def test_to_grayscale_changes_the_mode(image):
    gray = to_grayscale(image)
    assert gray.mode == "L"
    assert gray.size == image.size


def test_to_grayscale_rejects_non_images():
    with pytest.raises(TypeError):
        to_grayscale(None)
