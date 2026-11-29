"""Transfer learning on Oxford-IIIT Pet, tracked and registered with MLflow.

Usage (the configuration is passed as command-line arguments):

    uv run --env-file .env python -m training.train --model-name mobilenet_v2 \
        --batch-size 32 --learning-rate 0.001 --epochs 5

The function `run_experiment` receives the configuration, so it is reused by the
hyperparameter search (training/search.py) instead of duplicated.
"""

import random
import time
from datetime import datetime

import click
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import numpy as np
import optuna
import torch
from mlflow.models import ModelSignature
from mlflow.types.schema import Schema, TensorSpec
from torch import nn

from training.common import (
    ARCHITECTURES,
    CLASS_LABELS_FILE,
    DATASET_NAME,
    IMAGE_SIZE,
    MODEL_NAME,
    setup_mlflow,
)
from training.data import (
    DATA_DIR,
    SPLIT_SEED,
    VAL_FRACTION,
    Data,
    load_data,
    make_loaders,
)
from training.model import build_model, set_train_mode

# The figures are only saved as files (no window)
plt.switch_backend("Agg")


def set_seed(seed: int) -> None:
    """Fix the seeds of Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name="auto") -> torch.device:
    """`auto` uses the GPU if there is one; otherwise cpu (or cuda, mps if asked)."""
    if str(name) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def run_epoch(model, loader, device, criterion, optimizer=None):
    """One pass over the loader. It trains if there is an optimizer, else evaluates.

    Return the mean loss and the accuracy of the epoch.
    """
    training = optimizer is not None
    if training:
        set_train_mode(model)
    else:
        model.eval()

    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def evaluate(model, loader, device):
    """Loss and accuracy of the model on a data loader (evaluation mode)."""
    return run_epoch(model, loader, device, nn.CrossEntropyLoss())



def train_model(config, data: Data, trial=None, device=None, num_workers=0):
    """Train a model with the given configuration (transfer learning).

    config: model_name, batch_size, learning_rate, epochs and seed.
    trial: Optuna trial (optional). After each epoch the validation accuracy is
        reported and the trial is stopped if the pruner decides so.
    Return the trained model and the history (a list of values per epoch).
    """
    device = device or get_device()
    set_seed(config["seed"])
    train_loader, val_loader = make_loaders(
        data, config["batch_size"], config["seed"], num_workers
    )
    model = build_model(config["model_name"], len(data.classes), config["seed"])
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    # Only the parameters that are not frozen (the new final layer)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=config["learning_rate"])

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
    }
    for epoch in range(1, config["epochs"] + 1):
        train_loss, train_acc = run_epoch(
            model, train_loader, device, criterion, optimizer
        )
        val_loss, val_acc = evaluate(model, val_loader, device)

        epoch_metrics = {
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
        }
        for name, value in epoch_metrics.items():
            history[name].append(value)
        mlflow.log_metrics(epoch_metrics, step=epoch)  # curves in the MLflow UI
        click.echo(
            f"epoch {epoch}/{config['epochs']}  train_loss={train_loss:.4f}  "
            f"train_acc={train_acc:.4f}  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}"
        )

        if trial is not None:
            trial.report(val_acc, step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return model, history


def build_run_name(config) -> str:
    """Name of the run: model + configuration (+ time, so it is never repeated)."""
    return (
        f"{config['model_name']}-bs{config['batch_size']}-lr{config['learning_rate']:.2g}"
        f"-ep{config['epochs']}-seed{config['seed']}-{datetime.now():%H%M%S}"
    )



def log_run_details(config, data: Data, device) -> None:
    """Hyperparameters and everything needed to reproduce the run."""
    mlflow.log_params(config)
    mlflow.log_params(
        {
            "dataset": DATASET_NAME,
            "num_classes": len(data.classes),
            "train_size": len(data.train_set),
            "val_size": len(data.val_set),
            "test_size": len(data.test_set),
            "val_fraction": VAL_FRACTION,
            "split_seed": SPLIT_SEED,
            "pretrained_weights": "IMAGENET1K_V1",
            "frozen_feature_extractor": True,
            "image_size": IMAGE_SIZE,
            "optimizer": "Adam",
            "loss": "CrossEntropyLoss",
            "device": str(device),
            "torch_version": torch.__version__,
        }
    )


def plot_history(history):
    """Loss and accuracy curves (training vs validation) as a matplotlib figure."""
    epochs = range(1, len(history["train_loss"]) + 1)
    figure, (loss_axis, acc_axis) = plt.subplots(1, 2, figsize=(10, 4))
    for axis, metric, title in [
        (loss_axis, "loss", "Loss"),
        (acc_axis, "accuracy", "Accuracy"),
    ]:
        axis.plot(epochs, history[f"train_{metric}"], marker="o", label="train")
        axis.plot(epochs, history[f"val_{metric}"], marker="o", label="validation")
        axis.set_xlabel("epoch")
        axis.set_title(title)
        axis.legend()
    figure.tight_layout()
    return figure


def register_model(model, num_classes: int) -> None:
    """Log the model in the current run and register it (a new version)."""
    signature = ModelSignature(
        inputs=Schema(
            [TensorSpec(np.dtype(np.float32), (-1, 3, IMAGE_SIZE, IMAGE_SIZE), "input")]
        ),
        outputs=Schema([TensorSpec(np.dtype(np.float32), (-1, num_classes), "logits")]),
    )
    mlflow.pytorch.log_model(
        model,
        name="model",
        registered_model_name=MODEL_NAME,
        # "pickle": the model can be loaded later with eval() and any batch size
        # (the default format of recent versions, pt2, does not support them)
        serialization_format="pickle",
        signature=signature,
    )


def run_experiment(
    config,
    data: Data,
    run_name=None,
    nested=False,
    register=True,
    trial=None,
    device="auto",
    num_workers=0,
):
    """Train with `config` inside an MLflow run. Return the run id and val accuracy.

    register=True logs the model and registers a new version of MODEL_NAME.
    nested=True creates a child run of the active run (used by the Optuna search).
    """
    device = get_device(device)
    run = mlflow.start_run(run_name=run_name or build_run_name(config), nested=nested)
    status = "FAILED"
    try:
        log_run_details(config, data, device)
        # The class labels are needed to interpret the output of the model
        mlflow.log_dict({"classes": data.classes}, CLASS_LABELS_FILE)

        start = time.time()
        model, history = train_model(config, data, trial, device, num_workers)
        mlflow.log_metric("training_time_s", time.time() - start)

        figure = plot_history(history)
        mlflow.log_figure(figure, "loss_curves.png")
        plt.close(figure)

        if register:
            register_model(model.to("cpu"), len(data.classes))
        status = "FINISHED"
        return {"run_id": run.info.run_id, "val_accuracy": history["val_accuracy"][-1]}
    except optuna.TrialPruned:
        mlflow.set_tag("pruned", "true")
        status = "KILLED"
        raise
    finally:
        mlflow.end_run(status=status)


@click.command()
@click.option(
    "--model-name",
    type=click.Choice(ARCHITECTURES),
    default="mobilenet_v2",
    show_default=True,
)
@click.option("--batch-size", type=int, default=32, show_default=True)
@click.option("--learning-rate", type=float, default=1e-3, show_default=True)
@click.option("--epochs", type=int, default=5, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option(
    "--device",
    default="auto",
    show_default=True,
    help="auto (GPU if available, otherwise cpu), cpu, cuda or mps.",
)
@click.option("--num-workers", type=int, default=0, show_default=True)
@click.option("--data-dir", default=DATA_DIR, show_default=True)
def main(
    model_name, batch_size, learning_rate, epochs, seed, device, num_workers, data_dir
):
    """Train a model with transfer learning and register it in MLflow."""
    click.echo(f"MLflow tracking URI: {setup_mlflow()}")
    data = load_data(data_dir)
    config = {
        "model_name": model_name,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "seed": seed,
    }
    result = run_experiment(config, data, device=device, num_workers=num_workers)
    click.echo(f"Run {result['run_id']}: val_accuracy = {result['val_accuracy']:.4f}")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter