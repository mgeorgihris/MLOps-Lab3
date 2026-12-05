"""Command Line Interface (CLI) for the image processing functions."""

from pathlib import Path

import click
from PIL import Image

from mylib.classifier import ImageClassifier
from mylib.image_processing import resize_image, to_grayscale


def load_image(path: str) -> Image.Image:
    """Open an image file, or stop with a clear error if it is not an image."""
    try:
        image = Image.open(path)
        image.load()
    except OSError as error:
        raise click.ClickException(
            f"Cannot open '{path}' as an image: {error}"
        ) from error
    return image


def default_output(path: str, suffix: str) -> str:
    """Build an output name next to the input, e.g. cat.jpg -> cat_resized.jpg."""
    original = Path(path)
    return str(original.with_name(f"{original.stem}_{suffix}{original.suffix}"))


def save_image(image: Image.Image, output: str) -> None:
    """Save the image in the given path and tell the user."""
    try:
        image.save(output)
    except (OSError, ValueError) as error:
        raise click.ClickException(
            f"Cannot save the image in '{output}': {error}"
        ) from error
    click.echo(f"Image saved in {output}")


@click.group()
def cli():
    """Image processing command line tool."""


@cli.command()
@click.argument("image_path", type=click.Path(exists=True, dir_okay=False))
def predict(image_path):
    """Predict the class (pet breed) of the image IMAGE_PATH with the ONNX model."""
    image = load_image(image_path)
    # One command = one process: the model is loaded once and used once
    classifier = ImageClassifier()
    click.echo(f"Predicted class: {classifier.predict(image)}")


@cli.command()
@click.argument("image_path", type=click.Path(exists=True, dir_okay=False))
@click.argument("width", type=int)
@click.argument("height", type=int)
@click.option("--output", "-o", default=None, help="Path of the resized image.")
def resize(image_path, width, height, output):
    """Resize the image IMAGE_PATH to WIDTH x HEIGHT pixels."""
    image = load_image(image_path)
    try:
        resized = resize_image(image, width, height)
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    save_image(resized, output or default_output(image_path, "resized"))


@cli.command()
@click.argument("image_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--output", "-o", default=None, help="Path of the grayscale image.")
def grayscale(image_path, output):
    """Convert the image IMAGE_PATH to grayscale."""
    image = load_image(image_path)
    save_image(to_grayscale(image), output or default_output(image_path, "gray"))


if __name__ == "__main__":
    cli()
