"""Image classifier that runs the serialized (ONNX) model with ONNX Runtime.

Production only needs onnxruntime (no PyTorch, no MLflow). The model is loaded in
the constructor, so the caller must create ONE classifier when the service starts
and reuse it in every prediction (see the lifespan in api/api.py).
"""

import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

# Folder with the artifacts created by training/select_model.py (committed)
MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
MODEL_PATH = MODEL_DIR / "model.onnx"
LABELS_PATH = MODEL_DIR / "class_labels.json"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

# Size used in training (the model expects 224 x 224 images)
IMAGE_SIZE = 224


class ImageClassifier:
    """Predicts the class label of an image using an ONNX model."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        labels_path: Path = LABELS_PATH,
        metadata_path: Path = METADATA_PATH,
    ):
        options = ort.SessionOptions()
        # CPUs reserved for the service. Do not leave it at 0 in a container:
        # ONNX Runtime could see all the cores of the host and create too many threads
        options.intra_op_num_threads = int(os.environ.get("ORT_NUM_THREADS", "2"))
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

        with open(labels_path, encoding="utf-8") as labels_file:
            self.class_names = json.load(labels_file)["classes"]

        # Version of the model in production (registered model, version, run_id, ...)
        self.metadata = {}
        if Path(metadata_path).exists():
            with open(metadata_path, encoding="utf-8") as metadata_file:
                self.metadata = json.load(metadata_file)

        # The labels and the model must come from the same training
        num_outputs = self.session.get_outputs()[0].shape[-1]
        if isinstance(num_outputs, int) and num_outputs != len(self.class_names):
            raise ValueError(
                f"The model has {num_outputs} outputs but there are "
                f"{len(self.class_names)} class labels"
            )

    @property
    def providers(self) -> list[str]:
        """Execution providers actually used by ONNX Runtime."""
        return self.session.get_providers()

    def preprocess(self, image: Image.Image) -> np.ndarray:
        """Same preprocessing as in training: RGB, 224x224 (bilinear), [0, 1], NCHW.

        The normalization with the mean and std of ImageNet is NOT done here: it is
        the first layer of the exported model (otherwise it would be applied twice).
        """
        rgb = image.convert("RGB").resize(
            (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR
        )
        array = np.asarray(rgb, dtype=np.float32) / 255.0  # height, width, channels
        array = np.transpose(array, (2, 0, 1))  # channels first
        return np.ascontiguousarray(array[np.newaxis, ...])  # batch dimension

    def predict(self, image: Image.Image) -> str:
        """Return the class label predicted for the image."""
        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL Image")
        inputs = {self.input_name: self.preprocess(image)}
        outputs = self.session.run(None, inputs)
        logits = outputs[0][0]  # shape (1, number of classes) -> (number of classes,)
        return self.class_names[int(np.argmax(logits))]
