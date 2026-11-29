# MLOps-Lab2

[![CI/CD](https://github.com/mgeorgihris/MLOps-Lab2/actions/workflows/CI.yml/badge.svg)](https://github.com/mgeorgihris/MLOps-Lab2/actions/workflows/CI.yml)

## About the project

This is the second lab of an incremental MLOps project that will end up being a
tool to classify images with a deep learning model. In this stage the "random
model" of Lab 1 is deployed into production:

- The logic, the Command Line Interface (CLI) and the REST API (FastAPI) of Lab 1.
- A multi-stage **Dockerfile** that containerizes the API.
- A **Gradio GUI** (frontend) that calls the API (backend) through HTTP.
- A **CI/CD pipeline** with GitHub Actions that tests the code, builds and
  publishes the Docker image, and deploys the API and the GUI to Render.

The application can predict a (random) class for an image (`cat`, `dog`, `bird`,
`car`, `flower`), resize an image and convert it to grayscale.

## Live deployment

| Service                | URL                                                           |
| ---------------------- | ------------------------------------------------------------- |
| GUI (Gradio)           | <https://mlops-lab2-gui.onrender.com>                         |
| API (FastAPI)          | <https://mlops-lab2-25tg.onrender.com> (docs in `/docs`)      |
| Docker image           | <https://hub.docker.com/r/mgeorgihris/mlops-lab2>             |

Both services run on the Free plan of Render, which puts them to sleep after
15 minutes without traffic, so the first request can take about a minute.

## Project structure

```
.
├── .github/workflows/CI.yml    # CI/CD pipeline (GitHub Actions)
├── api/
│   ├── __init__.py
│   └── api.py                  # REST API (FastAPI)
├── cli/
│   ├── __init__.py
│   └── cli.py                  # Command Line Interface (click)
├── gui/
│   ├── __init__.py
│   ├── app.py                  # Gradio GUI (calls the API)
│   └── requirements.txt        # Dependencies of the GUI service only
├── mylib/
│   ├── __init__.py
│   └── image_processing.py     # Logic: predict, resize and grayscale
├── templates/
│   └── home.html               # Home page of the API
├── tests/
│   ├── test_logic.py           # Tests of the logic
│   ├── test_cli.py             # Tests of the CLI
│   ├── test_api.py             # Tests of the API
│   └── test_gui.py             # Tests of the GUI (the API is mocked)
├── Dockerfile                  # Multi-stage build of the API image
├── .dockerignore               # Files that are not sent to the Docker build
├── Makefile                    # Commands to install, format, lint, test and run
├── pyproject.toml              # Dependencies of the project
├── uv.lock                     # Exact version of every dependency
└── .python-version             # Python version (3.13)
```

## Setup

The project uses [uv](https://docs.astral.sh/uv/) to manage the virtual
environment and the dependencies, with a fixed Python version (3.13).

```bash
git clone https://github.com/mgeorgihris/MLOps-Lab2.git
cd MLOps-Lab2
make install      # installs uv (if needed) and the dependencies (uv sync --locked)
```

## Usage

### Command Line Interface

```bash
# Predict the class of an image
uv run python -m cli.cli predict photo.jpg

# Resize an image to 224 x 224 pixels (saved as photo_resized.jpg, or use -o)
uv run python -m cli.cli resize photo.jpg 224 224
uv run python -m cli.cli resize photo.jpg 224 224 -o small.png

# Convert an image to grayscale (saved as photo_gray.jpg, or use -o)
uv run python -m cli.cli grayscale photo.jpg
```

### API

```bash
make run-api            # http://localhost:8000 (docs in /docs)
```

| Method | Endpoint     | Input (form data)         | Output                        |
| ------ | ------------ | ------------------------- | ----------------------------- |
| GET    | `/`          | -                         | Home page (HTML)              |
| GET    | `/health`    | -                         | `{"status": "ok"}`            |
| POST   | `/predict`   | `file`                    | JSON with the predicted class |
| POST   | `/resize`    | `file`, `width`, `height` | The resized image (PNG)       |
| POST   | `/grayscale` | `file`                    | The grayscale image (PNG)     |

A file that is not a valid image, or a width/height that is not positive, returns
a `400`; missing or non-numeric fields return a `422`.

### GUI

The GUI does not import the logic of the project: it only calls the `/predict`
endpoint of the API. The address of the API is read from the `API_URL`
environment variable (`http://localhost:8000` by default).

```bash
make run-api            # in one terminal
make run-gui            # in another terminal: http://localhost:7860
```

### Docker

```bash
make docker-build       # builds the image (mlops-lab2) for linux/amd64
make docker-run         # runs it at http://localhost:8000
```

The Dockerfile has two stages. The **builder** stage installs only the runtime
dependencies of `uv.lock` in a virtual environment. The **runtime** stage starts
from a clean `python:3.13-slim`, copies that environment and the `api`, `mylib` and
`templates` folders, runs as a non-root user, listens on the `PORT` variable
(8000 by default) and has a `HEALTHCHECK` that calls `/health`.

## Development

The `Makefile` defines the commands used both locally and in the CI/CD pipeline:

| Command             | What it does                                                      |
| ------------------- | ----------------------------------------------------------------- |
| `make install`      | Installs uv (if needed) and the dependencies (`uv sync --locked`) |
| `make format`       | Formats the code with `black`                                     |
| `make format-check` | Checks the format without modifying the code (used in the CI)     |
| `make lint`         | Lints the code with `pylint`                                      |
| `make test`         | Runs the tests with `pytest` (fails if the coverage is below 90%) |
| `make run-api`      | Runs the API locally with automatic reload                        |
| `make run-gui`      | Runs the Gradio GUI locally against the local API                 |
| `make docker-build` | Builds the Docker image                                           |
| `make docker-run`   | Runs the Docker image                                             |
| `make refactor`     | `format` + `lint`                                                 |
| `make all`          | `install` + `format-check` + `lint` + `test` (what the CI does)   |

Gradio and `requests` are development dependencies (they are only needed to test
the GUI); the Docker image of the API does not include them. Gradio 5 does not
support Pillow 12 or newer, which is why `pillow` is limited to `<12` in
`pyproject.toml`. If you modify `pyproject.toml`, run `uv lock` and commit the
updated `uv.lock`.

## CI/CD pipeline

The workflow in `.github/workflows/CI.yml` runs on every push and pull request to
`main`. Each job runs only if the previous one succeeds:

1. **build**: installs the dependencies, checks the format, lints and tests the code.
2. **docker**: builds the image (reusing the cache of previous runs), runs a smoke
   test (starts the container and checks that `/health` answers) and, only on
   pushes to `main`, logs in to Docker Hub and pushes the image with two tags:
   `latest` and the commit SHA.
3. **deploy-backend**: only on pushes to `main`, calls the deploy hook of the API
   service in Render, which pulls the new `latest` image.
4. **deploy-gui**: only on pushes to `main`, calls the deploy hook of the GUI
   service in Render, which builds the `gui` folder of the commit.

Pull requests are checked (jobs 1 and 2) but never published or deployed.

GitHub Actions secrets used by the pipeline (Settings, Secrets and variables,
Actions):

| Secret                       | Content                                         |
| ---------------------------- | ----------------------------------------------- |
| `DOCKERHUB_USERNAME`         | Docker Hub username                             |
| `DOCKERHUB_TOKEN`            | Docker Hub access token (Read & Write)          |
| `RENDER_DEPLOY_HOOK_URL`     | Deploy hook of the API service in Render        |
| `RENDER_GUI_DEPLOY_HOOK_URL` | Deploy hook of the GUI service in Render        |
