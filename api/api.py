"""REST API (FastAPI) for the image processing functions."""

import io
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from fastapi.templating import Jinja2Templates
from PIL import Image

from mylib.image_processing import (
    CLASS_NAMES,
    predict_class,
    resize_image,
    to_grayscale,
)

# The templates folder is in the root of the repository
TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

app = FastAPI(
    title="Image Processing API",
    description="Predict the class of an image and preprocess it (MLOps Lab 1).",
    version="0.1.0",
)


def read_image(file: UploadFile) -> Image.Image:
    """Read the uploaded file as an image, or answer with a 400 error."""
    try:
        image = Image.open(file.file)
        image.load()
    except OSError as error:
        raise HTTPException(
            status_code=400, detail="The uploaded file is not a valid image."
        ) from error
    return image


def image_response(image: Image.Image) -> Response:
    """Send the image back to the client as a PNG file."""
    if image.mode not in ("RGB", "RGBA", "L"):
        image = image.convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return Response(content=buffer.getvalue(), media_type="image/png")


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    """Home page of the API."""
    return templates.TemplateResponse(
        request, "home.html", {"class_names": CLASS_NAMES}
    )


@app.get("/health")
def health():
    """Tell if the service is up (it does not use the logic of the application)."""
    return {"status": "ok"}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    """Predict the class of the uploaded image (random in this lab)."""
    image = read_image(file)
    return {"filename": file.filename, "predicted_class": predict_class(image)}


@app.post("/resize")
def resize(
    file: UploadFile = File(...),
    width: int = Form(...),
    height: int = Form(...),
):
    """Resize the uploaded image to width x height pixels."""
    image = read_image(file)
    try:
        resized = resize_image(image, width, height)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return image_response(resized)


@app.post("/grayscale")
def grayscale(file: UploadFile = File(...)):
    """Convert the uploaded image to grayscale."""
    image = read_image(file)
    return image_response(to_grayscale(image))


if __name__ == "__main__":  # pragma: no cover
    uvicorn.run(app, host="127.0.0.1", port=8000)
