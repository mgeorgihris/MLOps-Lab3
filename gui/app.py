"""
Gradio GUI of the image classifier (frontend).

It is a service of its own: it does not import the logic of the project, it only
calls the /predict endpoint of the REST API (backend) through HTTP. The URL of the
API is read from the API_URL environment variable, so it is not hard-coded.
"""

import os

import gradio as gr
import requests

# URL of the API created with FastAPI (environment variable of the GUI service)
API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")

# Free services of Render sleep after ~15 min of inactivity and need up to a minute
# to wake up, so the first request can be slow: the timeout is generous
TIMEOUT = float(os.environ.get("API_TIMEOUT", "90"))


def predict(image_path):
    """Send the image to the API and return the predicted class (or an error)."""
    if image_path is None:
        return "Error: please upload an image"

    try:
        with open(image_path, "rb") as image_file:
            response = requests.post(
                f"{API_URL}/predict",
                files={"file": (os.path.basename(image_path), image_file)},
                timeout=TIMEOUT,
            )
    except requests.exceptions.Timeout:
        return "Error: the API did not answer in time (it may be starting, try again)"
    except requests.exceptions.RequestException as exc:
        return f"Error: could not connect to the API ({exc})"

    if response.ok:
        return str(response.json()["predicted_class"])

    try:
        detail = response.json().get("detail", response.text)
    except ValueError:  # the error body is not JSON
        detail = response.text
    return f"Error {response.status_code}: {detail}"


# GUI created using Gradio: an input image and a text box with the predicted class
demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="filepath", label="Image"),
    outputs=gr.Textbox(label="Predicted class"),
    title="Pet breed classifier created with FastAPI and Gradio",
    description=(
        "Upload a photo of a cat or a dog to get its predicted breed (37 breeds of the "
        "Oxford-IIIT Pet dataset). The first request may take a while if the API is "
        "starting."
    ),
)

# Launch the GUI: listening on all the interfaces (0.0.0.0) and on the port given by
# the hosting platform in the PORT variable (7860, Gradio's default, locally)
if __name__ == "__main__":  # pragma: no cover
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))
