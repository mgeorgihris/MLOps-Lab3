# MLOps-Lab3

[![CI/CD](https://github.com/mgeorgihris/MLOps-Lab3/actions/workflows/CI.yml/badge.svg)](https://github.com/mgeorgihris/MLOps-Lab3/actions/workflows/CI.yml)

## About the project

This is the third lab of an incremental MLOps project: a tool that classifies images
with a deep learning model. In this stage the "random model" of Labs 1 and 2 is
replaced by a real classifier that predicts the breed of a cat or a dog (37 classes of
the Oxford-IIIT Pet dataset):

- **Transfer learning** with small torchvision models (MobileNetV2, MobileNetV3 small,
  ResNet18, EfficientNet-B0) with a frozen backbone, tracked and registered with
  **MLflow** (remote server in DagsHub).
- **Hyperparameter search with Optuna** (TPE sampler + median pruner), tracked with
  nested MLflow runs.
- **Model selection and serialization**: the best registered version is selected,
  evaluated once on the test set and exported to **ONNX**.
- **Inference with ONNX Runtime** in the REST API (FastAPI) and in the CLI. The model
  is loaded only once, when the service starts.
- The Gradio GUI, the Docker image and the CI/CD pipeline (GitHub Actions + Render)
  of Lab 2.

Previous labs: [Lab 1](https://github.com/mgeorgihris/MLOps-Lab1) and
[Lab 2](https://github.com/mgeorgihris/MLOps-Lab2).

## Live deployment

| Service       | URL                                                         |
| ------------- | ----------------------------------------------------------- |
| GUI (Gradio)  | <https://mlops-lab3-gui.onrender.com>                                                       |
| API (FastAPI) | <https://mlops-lab3-api.onrender.com> (docs in `/docs`)                                      |
| Docker image  | <https://hub.docker.com/r/mgeorgihris/mlops-lab3>           |
| DagsHub repo  | <https://dagshub.com/mgeorgihris/MLOps-Lab3>                |

Both services run on the Free plan of Render, which puts them to sleep after 15 minutes
without traffic, so the first request can take about a minute.

## Model in production

Registered model `pet-classifier`, **version 2** (alias `champion`): EfficientNet-B0
with a frozen backbone, batch size 32, learning rate 0.0011, 4 epochs. Validation
accuracy 0.9389 and test accuracy 0.9177 (see `model/model_metadata.json`). The ONNX
file is 17.0 MB and takes about 5 ms per image on a laptop CPU.

## Project structure

```
.
├── .github/workflows/CI.yml    # CI/CD pipeline (GitHub Actions)
├── api/api.py                  # REST API (FastAPI); the model is loaded in its lifespan
├── cli/cli.py                  # Command Line Interface (click)
├── gui/                        # Gradio GUI (calls the API) + its own requirements.txt
├── mylib/
│   ├── classifier.py           # ONNX Runtime classifier (preprocessing + prediction)
│   └── image_processing.py     # resize and grayscale
├── model/                      # EXPORTED MODEL (committed, copied into the Docker image)
│   ├── model.onnx              #   serialized model (normalization layer included)
│   ├── class_labels.json       #   class labels
│   └── model_metadata.json     #   registered model, version, run_id and metrics
├── training/                   # only used to train (not in the Docker image)
│   ├── common.py               #   names, constants and MLflow set-up
│   ├── data.py                 #   Oxford-IIIT Pet: train / validation / test
│   ├── model.py                #   normalization layer + frozen backbone + new head
│   ├── train.py                #   training function + MLflow logging + CLI
│   ├── search.py               #   Optuna search with nested runs
│   └── select_model.py         #   select the best version, test it and export to ONNX
├── templates/home.html         # Home page of the API
├── tests/                      # tests of the logic, classifier, CLI, API and GUI
├── Dockerfile                  # Multi-stage build of the API image
├── Makefile                    # Commands to install, format, lint, test and run
├── .env.example                # Template of the (never committed) .env file
├── .pylintrc                   # Pylint configuration (PyTorch is not installed in the CI)
└── pyproject.toml / uv.lock    # Dependencies (the training ones are in the "train" group)
```

## Setup

The project uses [uv](https://docs.astral.sh/uv/) with a fixed Python version (3.13).

```bash
git clone https://github.com/mgeorgihris/MLOps-Lab3.git
cd MLOps-Lab3
make install        # production + development dependencies (uv sync --locked)
```

PyTorch, MLflow and Optuna are in the `train` dependency group, so they are **not**
installed by `make install`, nor in the CI, nor in the Docker image (the API only needs
`onnxruntime`). To train:

```bash
cp .env.example .env     # fill in the DagsHub values (never commit .env)
uv sync --group train    # installs the training libraries
```

Note: `make install` runs `uv sync --locked`, which uninstalls the `train` group again.

## Usage

### Training workflow

The commands read the MLflow server from `.env`. Without `.env`, runs are stored
locally (`mlflow.db` and `mlruns/`) for quick tests.

```bash
# 1. Train and register one model (each run is logged in MLflow)
uv run --group train --env-file .env python -m training.train \
    --model-name mobilenet_v2 --batch-size 32 --learning-rate 0.001 --epochs 5

# 2. Search hyperparameters with Optuna (parent run + one child run per trial;
#    the best configuration is trained again with more epochs and registered)
uv run --group train --env-file .env python -m training.search \
    --n-trials 6 --trial-epochs 2 --final-epochs 4

# 3. Select the best registered version by validation accuracy, evaluate it once on
#    the test set, export it to ONNX and write the files of model/
uv run --group train --env-file .env python -m training.select_model

# 4. Commit model/ (only when a new version is exported): the CI/CD deploys it
git add model && git commit -m "Export model version N"
```

What is logged in every run: hyperparameters and reproducibility details (seeds, model,
dataset, split sizes, device, library versions), the metrics by epoch (`train_loss`,
`train_accuracy`, `val_loss`, `val_accuracy`), the loss curves (`loss_curves.png`), the
class labels and the model (registered as `pet-classifier`). `select_model` adds
`test_accuracy`, the size and the latency of the ONNX file to the run of the selected
version, gives that version the `champion` alias and saves its metadata in `model/`.

### Command Line Interface

```bash
uv run python -m cli.cli predict photo.jpg
uv run python -m cli.cli resize photo.jpg 224 224 -o small.png
uv run python -m cli.cli grayscale photo.jpg
```

### API

```bash
make run-api            # http://localhost:8000 (docs in /docs)
```

| Method | Endpoint     | Input (form data)         | Output                                                  |
| ------ | ------------ | ------------------------- | ------------------------------------------------------- |
| GET    | `/`          | -                         | Home page (HTML)                                        |
| GET    | `/health`    | -                         | status, version of the model in production and provider |
| POST   | `/predict`   | `file`                    | JSON with the predicted class (breed)                   |
| POST   | `/resize`    | `file`, `width`, `height` | The resized image (PNG)                                 |
| POST   | `/grayscale` | `file`                    | The grayscale image (PNG)                               |

The ONNX Runtime session is created **once**, in the `lifespan` of the application
(`app.state.classifier`), and reused in every request. The inference runs in a thread
(`run_in_threadpool`) so the server keeps answering other requests. The number of
threads of ONNX Runtime is set with `ORT_NUM_THREADS` (2 by default).

### GUI

```bash
make run-api            # in one terminal
make run-gui            # in another terminal: http://localhost:7860
```

### Docker

```bash
make docker-build       # builds the image (mlops-lab3) for linux/amd64
make docker-run         # runs it at http://localhost:8000
```

The image includes `api`, `mylib`, `templates` and `model` (not `training`), and the
build fails if `model/model.onnx` or `model/class_labels.json` are missing.

## Development

| Command             | What it does                                                      |
| ------------------- | ----------------------------------------------------------------- |
| `make install`      | Installs uv (if needed) and the dependencies (`uv sync --locked`) |
| `make format`       | Formats the code with `black`                                     |
| `make format-check` | Checks the format without modifying the code (used in the CI)     |
| `make lint`         | Lints the code with `pylint` (`.pylintrc`)                        |
| `make test`         | Runs the tests with `pytest` (fails if the coverage is below 90%) |
| `make run-api`      | Runs the API locally with automatic reload                        |
| `make run-gui`      | Runs the Gradio GUI locally against the local API                 |
| `make docker-build` | Builds the Docker image                                           |
| `make all`          | `install` + `format-check` + `lint` + `test` (what the CI does)   |

### Tests

- `test_classifier.py`: the exported files exist (`model.onnx`, `class_labels.json`,
  `model_metadata.json`) and are consistent; the real model returns a valid class; the
  preprocessing (RGB, 224x224, values in [0, 1], channels first, **no normalization**,
  since it is inside the model), the labels, the threads and the errors, tested with a
  fake ONNX Runtime session (so they do not depend on the weights).
- `test_api.py`: endpoints with `TestClient` used as a context manager (so the lifespan
  runs); `/health` shows the version of the model; the model is loaded only once.
- `test_logic.py`, `test_cli.py`, `test_gui.py`: as in Labs 1 and 2 (the API is mocked
  in the GUI tests).

## CI/CD pipeline

The workflow in `.github/workflows/CI.yml` is the one of Lab 2 (only the image name
changes), because the model is a committed file of the repository:

1. **build**: installs the dependencies (without the `train` group), checks the format,
   lints and tests the code (with the real ONNX model of `model/`).
2. **docker**: builds the image, starts the container and checks that `/health` answers
   (the model is loaded when the API starts, so this also checks the ONNX file) and,
   only on pushes to `main`, pushes the image to Docker Hub.
3. **deploy-backend**: calls the deploy hook of the API service in Render.
4. **deploy-gui**: calls the deploy hook of the GUI service in Render.

GitHub Actions secrets: `DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN`,
`RENDER_DEPLOY_HOOK_URL` and `RENDER_GUI_DEPLOY_HOOK_URL`. The GUI service of Render
needs the environment variable `API_URL` with the URL of the **API** service of this
lab (not its own URL).