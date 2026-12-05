"""Tests of the classifier (mylib/classifier.py) and of the exported model files.

The tests with the real model check the artifacts that are deployed (the .onnx
file and the class labels, committed in the model/ folder). The rest use a fake
ONNX Runtime session, so they check the logic (preprocessing, labels, threads...)
without depending on the weights of the model.
"""

import json

import numpy as np
import pytest
from PIL import Image

from mylib import classifier as classifier_module
from mylib.classifier import (
    IMAGE_SIZE,
    LABELS_PATH,
    METADATA_PATH,
    MODEL_PATH,
    ImageClassifier,
)

# ---------- the serialized model and its files (before containerizing) ----------


def test_model_files_exist():
    assert MODEL_PATH.is_file(), "model/model.onnx is missing: run select_model.py"
    assert LABELS_PATH.is_file(), "model/class_labels.json is missing"
    assert METADATA_PATH.is_file(), "model/model_metadata.json is missing"


def test_class_labels_file_is_valid():
    with open(LABELS_PATH, encoding="utf-8") as labels_file:
        classes = json.load(labels_file)["classes"]
    assert len(classes) > 1
    assert all(isinstance(name, str) and name for name in classes)
    assert len(set(classes)) == len(classes)


def test_metadata_tells_which_version_is_in_production():
    with open(METADATA_PATH, encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)
    for key in ("registered_model", "version", "run_id", "metrics"):
        assert key in metadata
    assert "val_accuracy" in metadata["metrics"]


def test_real_model_predicts_a_valid_class():
    classifier = ImageClassifier()
    image = Image.new("RGB", (120, 90), "orange")
    assert classifier.predict(image) in classifier.class_names


def test_real_model_works_with_other_image_modes():
    classifier = ImageClassifier()
    for mode in ("L", "RGBA", "P", "CMYK"):
        image = Image.new(mode, (50, 70))
        assert classifier.predict(image) in classifier.class_names


# ---------- logic, with a fake ONNX Runtime session ----------


def make_fake_session(num_classes, best):
    """Build a class that behaves like ort.InferenceSession."""

    class NodeArg:  # pylint: disable=too-few-public-methods
        def __init__(self, name, shape):
            self.name = name
            self.shape = shape

    class FakeSession:
        last = None

        def __init__(self, model_path, sess_options=None, providers=None):
            self.model_path = model_path
            self.sess_options = sess_options
            self.providers = providers
            self.calls = []
            FakeSession.last = self

        def get_inputs(self):
            return [NodeArg("image_input", [1, 3, IMAGE_SIZE, IMAGE_SIZE])]

        def get_outputs(self):
            return [NodeArg("logits", [1, num_classes])]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, output_names, inputs):
            self.calls.append((output_names, inputs))
            logits = np.zeros((1, num_classes), dtype=np.float32)
            logits[0, best] = 5.0
            return [logits]

    return FakeSession


@pytest.fixture
def make_classifier(monkeypatch, tmp_path):
    """Create an ImageClassifier that uses a fake session and temporary files."""

    def factory(num_classes=3, best=1, classes=("a", "b", "c"), metadata=None):
        monkeypatch.setattr(
            classifier_module.ort,
            "InferenceSession",
            make_fake_session(num_classes, best),
        )
        labels_path = tmp_path / "class_labels.json"
        labels_path.write_text(json.dumps({"classes": list(classes)}))
        metadata_path = tmp_path / "model_metadata.json"
        if metadata is not None:
            metadata_path.write_text(json.dumps(metadata))
        return ImageClassifier(tmp_path / "model.onnx", labels_path, metadata_path)

    return factory


def test_predict_returns_the_label_of_the_highest_logit(make_classifier):
    classifier = make_classifier(best=2)
    assert classifier.predict(Image.new("RGB", (30, 30))) == "c"


def test_predict_sends_the_input_with_the_name_of_the_model(make_classifier):
    classifier = make_classifier()
    classifier.predict(Image.new("RGB", (30, 30)))
    output_names, inputs = classifier.session.calls[0]
    assert output_names is None
    assert list(inputs) == ["image_input"]


def test_preprocess_gives_a_float_batch_channels_first(make_classifier):
    classifier = make_classifier()
    array = classifier.preprocess(Image.new("RGB", (300, 100), "red"))
    assert array.shape == (1, 3, IMAGE_SIZE, IMAGE_SIZE)
    assert array.dtype == np.float32
    assert array.flags["C_CONTIGUOUS"]
    # Channels first: red image -> channel 0 is 1 and channels 1 and 2 are 0
    assert np.all(array[0, 0] == 1.0)
    assert np.all(array[0, 1:] == 0.0)


def test_preprocess_scales_to_0_1_without_normalizing(make_classifier):
    # The normalization (mean/std of ImageNet) is inside the ONNX model: if the
    # preprocessing also applied it, white would not be exactly 1 and black 0
    classifier = make_classifier()
    assert classifier.preprocess(Image.new("RGB", (9, 9), "white")).min() == 1.0
    assert classifier.preprocess(Image.new("RGB", (9, 9), "black")).max() == 0.0


@pytest.mark.parametrize("mode", ["L", "RGBA", "P", "CMYK"])
def test_preprocess_converts_any_mode_to_rgb(make_classifier, mode):
    classifier = make_classifier()
    array = classifier.preprocess(Image.new(mode, (40, 60)))
    assert array.shape == (1, 3, IMAGE_SIZE, IMAGE_SIZE)


def test_predict_rejects_non_images(make_classifier):
    with pytest.raises(TypeError):
        make_classifier().predict("not an image")


def test_labels_and_model_must_match(make_classifier):
    with pytest.raises(ValueError, match="4 outputs but there are 3 class labels"):
        make_classifier(num_classes=4)


def test_metadata_is_loaded_when_it_exists(make_classifier):
    classifier = make_classifier(metadata={"version": "7"})
    assert classifier.metadata == {"version": "7"}


def test_metadata_is_empty_when_it_does_not_exist(make_classifier):
    assert make_classifier().metadata == {}


def test_providers(make_classifier):
    assert make_classifier().providers == ["CPUExecutionProvider"]


def test_number_of_threads_and_provider(make_classifier, monkeypatch):
    monkeypatch.setenv("ORT_NUM_THREADS", "3")
    session = make_classifier().session
    assert session.sess_options.intra_op_num_threads == 3
    assert session.providers == ["CPUExecutionProvider"]
