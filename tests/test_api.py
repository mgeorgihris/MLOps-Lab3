"""Tests of the API (api/api.py)."""

import io

import onnxruntime as ort
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.api import app
from mylib import classifier as classifier_module


@pytest.fixture
def client():
    """Client used to send requests to the API without starting a server.

    It is used as a context manager so that the lifespan of the application runs
    (the model is loaded when the "service" starts) and app.state.classifier exists.
    """
    with TestClient(app) as test_client:
        yield test_client


def make_image_bytes(mode="RGB", size=(100, 50), image_format="JPEG"):
    """Create an image in memory and return its bytes, as the API receives them."""
    image = Image.new(mode, size)
    img_bytes = io.BytesIO()
    image.save(img_bytes, format=image_format)
    # Go back to the beginning of the buffer (otherwise an empty file is sent)
    img_bytes.seek(0)
    return img_bytes


def image_files(**kwargs):
    """Build the 'files' dictionary of a request that sends an image."""
    return {"file": ("test.jpg", make_image_bytes(**kwargs), "image/jpeg")}


def text_files():
    """Build the 'files' dictionary of a request that sends a file that is not an image."""
    return {"file": ("notes.txt", io.BytesIO(b"this is not an image"), "text/plain")}


# ---------- home and health ----------


def test_home(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Pet Classifier API" in response.text
    # The class names are sent to the template and shown in the page
    class_names = client.app.state.classifier.class_names
    assert ", ".join(class_names) in response.text


def test_health_shows_the_model_in_production(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model"] == client.app.state.classifier.metadata
    assert data["model"]["registered_model"] == "pet-classifier"
    assert data["device"] == "CPUExecutionProvider"


# ---------- predict ----------


def test_predict(client):
    response = client.post("/predict", files=image_files())
    assert response.status_code == 200
    data = response.json()
    assert data["filename"] == "test.jpg"
    assert data["predicted_class"] in client.app.state.classifier.class_names


def test_predict_uses_the_classifier_created_at_start_up(client, monkeypatch):
    class StubClassifier:  # pylint: disable=too-few-public-methods
        def predict(self, image):
            assert isinstance(image, Image.Image)
            return "Stub breed"

    monkeypatch.setattr(client.app.state, "classifier", StubClassifier())
    response = client.post("/predict", files=image_files())
    assert response.json()["predicted_class"] == "Stub breed"


def test_the_model_is_loaded_only_once(monkeypatch):
    created_sessions = []
    real_session = ort.InferenceSession

    def counting_session(*args, **kwargs):
        created_sessions.append(args)
        return real_session(*args, **kwargs)

    monkeypatch.setattr(classifier_module.ort, "InferenceSession", counting_session)
    with TestClient(app) as test_client:  # the lifespan creates the session
        for _ in range(3):
            response = test_client.post("/predict", files=image_files())
            assert response.status_code == 200
    assert len(created_sessions) == 1


def test_predict_file_is_not_an_image(client):
    response = client.post("/predict", files=text_files())
    assert response.status_code == 400
    assert "not a valid image" in response.json()["detail"]


def test_predict_missing_file(client):
    response = client.post("/predict")
    assert response.status_code == 422


# ---------- resize ----------


def test_resize(client):
    response = client.post(
        "/resize", files=image_files(), data={"width": "20", "height": "10"}
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    with Image.open(io.BytesIO(response.content)) as resized:
        assert resized.size == (20, 10)


def test_resize_converts_other_image_modes_to_rgb(client):
    # A CMYK image cannot be sent as PNG, so the API converts it to RGB
    response = client.post(
        "/resize",
        files=image_files(mode="CMYK"),
        data={"width": "20", "height": "10"},
    )
    assert response.status_code == 200
    with Image.open(io.BytesIO(response.content)) as resized:
        assert resized.mode == "RGB"


@pytest.mark.parametrize("width, height", [("0", "10"), ("10", "0"), ("-5", "10")])
def test_resize_invalid_size(client, width, height):
    response = client.post(
        "/resize", files=image_files(), data={"width": width, "height": height}
    )
    assert response.status_code == 400
    assert "must be positive" in response.json()["detail"]


def test_resize_non_numeric_width(client):
    response = client.post(
        "/resize", files=image_files(), data={"width": "abc", "height": "10"}
    )
    assert response.status_code == 422


def test_resize_missing_height(client):
    response = client.post("/resize", files=image_files(), data={"width": "10"})
    assert response.status_code == 422


def test_resize_missing_file(client):
    response = client.post("/resize", data={"width": "10", "height": "10"})
    assert response.status_code == 422


def test_resize_file_is_not_an_image(client):
    response = client.post(
        "/resize", files=text_files(), data={"width": "10", "height": "10"}
    )
    assert response.status_code == 400


# ---------- grayscale ----------


def test_grayscale(client):
    response = client.post("/grayscale", files=image_files())
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    with Image.open(io.BytesIO(response.content)) as gray:
        assert gray.mode == "L"


def test_grayscale_file_is_not_an_image(client):
    response = client.post("/grayscale", files=text_files())
    assert response.status_code == 400


def test_grayscale_missing_file(client):
    response = client.post("/grayscale")
    assert response.status_code == 422
