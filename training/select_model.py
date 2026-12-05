"""Select the best registered model, evaluate it on the test set and export it to ONNX.

    uv run --env-file .env python -m training.select_model

Output (folder `model/`, committed to the repository and copied into the Docker image):
  - model.onnx           the serialized model (normalization layer included)
  - class_labels.json    class labels of the run of the selected version
  - model_metadata.json  registered model, version, run_id, metrics (shown in /health)
"""

import json
import tempfile
import time
from pathlib import Path

import click
import mlflow
import mlflow.artifacts
import mlflow.pytorch
import numpy as np
import onnxruntime as ort
import torch
from mlflow import MlflowClient
from torch.utils.data import DataLoader

from training.common import CLASS_LABELS_FILE, IMAGE_SIZE, MODEL_NAME, setup_mlflow
from training.data import DATA_DIR, load_data
from training.train import evaluate

OPSET_VERSION = 18
ALIAS = "champion"


def find_best_version(client: MlflowClient):
    """Registered version with the highest validation accuracy (and the table)."""
    candidates = []
    for version in client.search_model_versions(f"name='{MODEL_NAME}'"):
        if version.run_id is None:
            continue
        metrics = client.get_run(version.run_id).data.metrics
        if "val_accuracy" in metrics:
            candidates.append((metrics["val_accuracy"], version))
    if not candidates:
        raise click.ClickException(
            f"There are no registered versions of '{MODEL_NAME}' with val_accuracy. "
            "Run training.train or training.search first."
        )

    click.echo(f"Registered versions of '{MODEL_NAME}':")
    for accuracy, version in sorted(candidates, key=lambda c: int(c[1].version)):
        click.echo(f"  version {version.version}  val_accuracy={accuracy:.4f}")
    return max(candidates, key=lambda candidate: candidate[0])[1]


def export_to_onnx(model, onnx_path: Path) -> None:
    """Serialize the model (on the CPU, in evaluation mode) as a single .onnx file."""
    example = torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    torch.onnx.export(
        model,
        (example,),
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=OPSET_VERSION,
        external_data=False,  # a single file: weights are not in model.onnx.data
        dynamo=True,
    )


def check_onnx(model, onnx_path: Path, image: torch.Tensor) -> ort.InferenceSession:
    """Run the ONNX model and compare its output with the output of PyTorch."""
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        expected = model(image).numpy()
    outputs = session.run(None, {session.get_inputs()[0].name: image.numpy()})
    np.testing.assert_allclose(outputs[0], expected, rtol=1e-3, atol=1e-4)
    return session


def measure_latency_ms(session: ort.InferenceSession, runs: int = 50) -> float:
    """Mean time of a prediction (batch of one image) in milliseconds."""
    input_name = session.get_inputs()[0].name
    image = np.random.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE).astype(np.float32)
    session.run(None, {input_name: image})  # warm-up
    start = time.perf_counter()
    for _ in range(runs):
        session.run(None, {input_name: image})
    return (time.perf_counter() - start) / runs * 1000


@click.command()
@click.option("--output-dir", default="model", show_default=True)
@click.option("--data-dir", default=DATA_DIR, show_default=True)
@click.option("--batch-size", type=int, default=64, show_default=True)
def main(output_dir, data_dir, batch_size):
    """Select the best registered version and export it for production."""
    click.echo(f"MLflow tracking URI: {setup_mlflow()}")
    client = MlflowClient()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    # 1. Best version according to the accuracy on the validation set
    best = find_best_version(client)
    click.echo(f"Selected: version {best.version} (run {best.run_id})")

    # 2. Load it (CPU, evaluation mode)
    model = mlflow.pytorch.load_model(f"models:/{MODEL_NAME}/{best.version}")
    model = model.to("cpu")
    model.eval()

    # 3. The test partition is used only here, once, with the selected model
    data = load_data(data_dir)
    test_loader = DataLoader(data.test_set, batch_size=batch_size, shuffle=False)
    _, test_accuracy = evaluate(model, test_loader, torch.device("cpu"))
    client.log_metric(best.run_id, "test_accuracy", test_accuracy)
    click.echo(f"Accuracy on the test set: {test_accuracy:.4f}")

    # 4. Serialize it with ONNX and check it against the PyTorch model
    onnx_path = output / "model.onnx"
    export_to_onnx(model, onnx_path)
    sample_image = data.test_set[0][0].unsqueeze(0)
    session = check_onnx(model, onnx_path, sample_image)
    size_mb = onnx_path.stat().st_size / 1e6
    latency_ms = measure_latency_ms(session)
    client.log_metric(best.run_id, "onnx_size_mb", size_mb)
    client.log_metric(best.run_id, "onnx_latency_ms", latency_ms)
    click.echo(f"ONNX model OK: {size_mb:.1f} MB, {latency_ms:.1f} ms per image")

    # 5. Class labels of the selected run (the model only knows the class position)
    with tempfile.TemporaryDirectory() as temp_dir:
        local_path = mlflow.artifacts.download_artifacts(
            run_id=best.run_id, artifact_path=CLASS_LABELS_FILE, dst_path=temp_dir
        )
        with open(local_path, encoding="utf-8") as labels_file:
            labels = json.load(labels_file)
    with open(output / CLASS_LABELS_FILE, "w", encoding="utf-8") as labels_file:
        json.dump(labels, labels_file, indent=2)

    # 6. Alias in the registry + metadata of the version in production
    client.set_registered_model_alias(MODEL_NAME, ALIAS, best.version)
    run = client.get_run(best.run_id)  # read again: it includes the new metrics
    metadata = {
        "registered_model": MODEL_NAME,
        "version": best.version,
        "alias": ALIAS,
        "run_id": best.run_id,
        "params": run.data.params,
        "metrics": run.data.metrics,
    }
    with open(output / "model_metadata.json", "w", encoding="utf-8") as metadata_file:
        json.dump(metadata, metadata_file, indent=2)
    click.echo(f"Files saved in '{output}/'. Commit them to deploy this version.")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
