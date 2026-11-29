"""
Unit testing of the Gradio GUI (gui/app.py).

The API is not called: requests.post is replaced by a mock, so these tests
check how the GUI builds the request and handles the answers and errors.
"""

from unittest.mock import MagicMock, patch

import pytest
import requests
from PIL import Image

from gui import app as gui


def fake_response(status_code, payload):
    """Build a fake requests.Response."""
    response = MagicMock()
    response.ok = status_code < 400
    response.status_code = status_code
    response.json.return_value = payload
    return response


@pytest.fixture
def image_path(tmp_path):
    """Path of a small image saved in a temporary folder."""
    path = tmp_path / "photo.jpg"
    Image.new("RGB", (20, 10), "red").save(path)
    return str(path)


def test_gui_returns_predicted_class(image_path):
    """The GUI sends the image as a file and shows the class of the API."""
    answer = fake_response(200, {"filename": "photo.jpg", "predicted_class": "cat"})
    with patch.object(gui.requests, "post", return_value=answer) as post:
        assert gui.predict(image_path) == "cat"
    assert post.call_args.args[0].endswith("/predict")
    assert post.call_args.kwargs["files"]["file"][0] == "photo.jpg"


def test_gui_shows_api_error(image_path):
    """The error message of the API is shown to the user."""
    error = fake_response(400, {"detail": "The uploaded file is not a valid image."})
    with patch.object(gui.requests, "post", return_value=error):
        assert gui.predict(image_path) == (
            "Error 400: The uploaded file is not a valid image."
        )


def test_gui_shows_error_without_json(image_path):
    """If the error body is not JSON, its text is shown."""
    error = fake_response(500, None)
    error.json.side_effect = ValueError("no JSON")
    error.text = "Internal Server Error"
    with patch.object(gui.requests, "post", return_value=error):
        assert gui.predict(image_path) == "Error 500: Internal Server Error"


def test_gui_handles_timeout(image_path):
    """A timeout (e.g. cold start of the backend) gives a readable message."""
    with patch.object(gui.requests, "post", side_effect=requests.exceptions.Timeout()):
        assert "did not answer in time" in gui.predict(image_path)


def test_gui_handles_connection_error(image_path):
    """A connection error gives a readable message."""
    with patch.object(
        gui.requests, "post", side_effect=requests.exceptions.ConnectionError("down")
    ):
        assert "could not connect" in gui.predict(image_path)


def test_gui_requires_an_image():
    """The API is not called if no image is uploaded."""
    with patch.object(gui.requests, "post") as post:
        assert gui.predict(None) == "Error: please upload an image"
    post.assert_not_called()
