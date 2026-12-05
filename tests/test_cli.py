"""Tests of the Command Line Interface (cli/cli.py)."""

import json

import pytest
from click.testing import CliRunner
from PIL import Image

from cli.cli import cli
from mylib.classifier import LABELS_PATH


@pytest.fixture
def runner():
    """Runner used to call the CLI commands."""
    return CliRunner()


@pytest.fixture
def image_path(tmp_path):
    """Path of a small red image (100 x 50) saved in a temporary folder."""
    path = tmp_path / "cat.jpg"
    Image.new("RGB", (100, 50), "red").save(path)
    return path


@pytest.fixture
def text_path(tmp_path):
    """Path of a file that is not an image."""
    path = tmp_path / "notes.txt"
    path.write_text("this is not an image")
    return path


# ---------- predict ----------


def test_predict(runner, image_path):
    result = runner.invoke(cli, ["predict", str(image_path)])
    assert result.exit_code == 0
    assert "Predicted class:" in result.output
    with open(LABELS_PATH, encoding="utf-8") as labels_file:
        class_names = json.load(labels_file)["classes"]
    assert any(name in result.output for name in class_names)


def test_predict_file_is_not_an_image(runner, text_path):
    result = runner.invoke(cli, ["predict", str(text_path)])
    assert result.exit_code == 1
    assert "Cannot open" in result.output


def test_predict_missing_file(runner, tmp_path):
    result = runner.invoke(cli, ["predict", str(tmp_path / "missing.jpg")])
    assert result.exit_code == 2
    assert "does not exist" in result.output


def test_predict_without_arguments(runner):
    result = runner.invoke(cli, ["predict"])
    assert result.exit_code == 2
    assert "Missing argument" in result.output


# ---------- resize ----------


def test_resize_default_output(runner, image_path, tmp_path):
    result = runner.invoke(cli, ["resize", str(image_path), "20", "10"])
    assert result.exit_code == 0
    assert "Image saved in" in result.output
    # By default the new image is saved next to the original one
    with Image.open(tmp_path / "cat_resized.jpg") as resized:
        assert resized.size == (20, 10)


def test_resize_custom_output(runner, image_path, tmp_path):
    output = tmp_path / "small.png"
    result = runner.invoke(
        cli, ["resize", str(image_path), "30", "30", "-o", str(output)]
    )
    assert result.exit_code == 0
    with Image.open(output) as resized:
        assert resized.size == (30, 30)


def test_resize_invalid_size(runner, image_path):
    result = runner.invoke(cli, ["resize", str(image_path), "0", "10"])
    assert result.exit_code == 1
    assert "must be positive" in result.output


def test_resize_non_numeric_width(runner, image_path):
    result = runner.invoke(cli, ["resize", str(image_path), "abc", "10"])
    assert result.exit_code == 2
    assert "not a valid integer" in result.output


def test_resize_missing_height(runner, image_path):
    result = runner.invoke(cli, ["resize", str(image_path), "10"])
    assert result.exit_code == 2
    assert "Missing argument" in result.output


def test_resize_file_is_not_an_image(runner, text_path):
    result = runner.invoke(cli, ["resize", str(text_path), "10", "10"])
    assert result.exit_code == 1
    assert "Cannot open" in result.output


def test_resize_unknown_output_extension(runner, image_path, tmp_path):
    output = tmp_path / "result.unknown"
    result = runner.invoke(
        cli, ["resize", str(image_path), "10", "10", "-o", str(output)]
    )
    assert result.exit_code == 1
    assert "Cannot save" in result.output


# ---------- grayscale ----------


def test_grayscale_default_output(runner, image_path, tmp_path):
    result = runner.invoke(cli, ["grayscale", str(image_path)])
    assert result.exit_code == 0
    with Image.open(tmp_path / "cat_gray.jpg") as gray:
        assert gray.mode == "L"


def test_grayscale_custom_output(runner, image_path, tmp_path):
    output = tmp_path / "gray.png"
    result = runner.invoke(cli, ["grayscale", str(image_path), "-o", str(output)])
    assert result.exit_code == 0
    with Image.open(output) as gray:
        assert gray.mode == "L"


def test_grayscale_file_is_not_an_image(runner, text_path):
    result = runner.invoke(cli, ["grayscale", str(text_path)])
    assert result.exit_code == 1
    assert "Cannot open" in result.output
