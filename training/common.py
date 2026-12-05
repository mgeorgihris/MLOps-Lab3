"""Constants and MLflow set-up shared by all the training scripts."""

import os

import mlflow

# One name for all the registered models: MLflow increases the version automatically
MODEL_NAME = "pet-classifier"
EXPERIMENT_NAME = "oxford-pets-transfer-learning"
DATASET_NAME = "Oxford-IIIT Pet"

# Artifact (JSON) with the class labels, logged once per run
CLASS_LABELS_FILE = "class_labels.json"

# Input of the model: 224 x 224 RGB images with values in [0, 1]
IMAGE_SIZE = 224
# Statistics of ImageNet (the ones used to train the pretrained weights)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Small architectures of torchvision that can be used (the weights are IMAGENET1K_V1)
ARCHITECTURES = ["mobilenet_v2", "mobilenet_v3_small", "resnet18", "efficientnet_b0"]


def setup_mlflow() -> str:
    """Set the tracking URI and the experiment. Return the tracking URI.

    The URI comes from MLFLOW_TRACKING_URI (the .env file with the DagsHub server,
    passed with `uv run --env-file .env`). Without it, runs and registered models
    are stored locally (SQLite database and ./mlruns), only for quick tests.
    """
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    return tracking_uri
