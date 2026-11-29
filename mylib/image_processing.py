import random

from PIL import Image

# Possible classes. In this lab the prediction is random (no model yet)
CLASS_NAMES = ["cat", "dog", "bird", "car", "flower"]


def predict_class(image: Image.Image) -> str:
    """Return a random class name for the given image."""
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL Image")
    return random.choice(CLASS_NAMES)


def resize_image(image: Image.Image, width: int, height: int) -> Image.Image:
    """Return a copy of the image resized to (width, height)."""
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL Image")
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    return image.resize((width, height))


def to_grayscale(image: Image.Image) -> Image.Image:
    """Return a grayscale copy of the image."""
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL Image")
    return image.convert("L")
