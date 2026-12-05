"""REST API (FastAPI) to classify images and preprocess them."""

import io
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from fastapi.templating import Jinja2Templates
from PIL import Image
from starlette.concurrency import run_in_threadpool

from mylib.classifier import ImageClassifier
from mylib.image_processing import resize_image, to_grayscale

# The templates folder is in the root of the repository
TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Load the model ONCE, when the service starts (not in every request)."""
    application.state.classifier = ImageClassifier()
    yield


app = FastAPI(
    title="Pet Classifier API",
    description="Classify the breed of a pet and preprocess images (MLOps Lab 3).",
    version="0.3.0",
    lifespan=lifespan,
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
    classifier = request.app.state.classifier
    return templates.TemplateResponse(
        request, "home.html", {"class_names": classifier.class_names}
    )


@app.get("/health")
def health(request: Request):
    """Tell if the service is up and which version of the model is in production."""
    classifier = request.app.state.classifier
    return {
        "status": "ok",
        "model": classifier.metadata,
        "device": classifier.providers[0],
    }


@app.post("/predict")
async def predict(request: Request, file: UploadFile = File(...)):
    """Predict the class (breed) of the uploaded image with the ONNX model."""
    image = await run_in_threadpool(read_image, file)
    # The classifier was created at start-up: here it is only reused
    classifier = request.app.state.classifier
    # Inference is CPU work: it runs in a thread so the server keeps answering
    predicted_class = await run_in_threadpool(classifier.predict, image)
    return {"filename": file.filename, "predicted_class": predicted_class}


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
