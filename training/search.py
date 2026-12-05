"""Hyperparameter search with Optuna, tracked in MLflow with nested runs.

    uv run --env-file .env python -m training.search --n-trials 10

MLflow structure:
  - parent run: the study (search space, sampler, pruner, best configuration and
    the table of trials)
    - child run per trial: its hyperparameters and its metrics by epoch
    - child run with the best configuration trained again (more epochs): it is the
      only one whose model is registered (select_model.py compares the versions)
"""

import json
from datetime import datetime

import click
import mlflow
import optuna

from training.common import ARCHITECTURES, setup_mlflow
from training.data import DATA_DIR, load_data
from training.train import run_experiment

# Search space (the same one that the objective function samples)
BATCH_SIZES = [16, 32, 64]
LEARNING_RATE_RANGE = (1e-4, 1e-2)


def make_objective(data, trial_epochs, seed, device, num_workers):
    """Objective function: trains a configuration and returns its val accuracy."""

    def objective(trial: optuna.Trial) -> float:
        config = {
            "model_name": trial.suggest_categorical("model_name", ARCHITECTURES),
            "batch_size": trial.suggest_categorical("batch_size", BATCH_SIZES),
            "learning_rate": trial.suggest_float(
                "learning_rate", *LEARNING_RATE_RANGE, log=True
            ),
            "epochs": trial_epochs,
            "seed": seed,
        }
        run_name = (
            f"trial-{trial.number}-{config['model_name']}"
            f"-bs{config['batch_size']}-lr{config['learning_rate']:.2g}"
        )
        # Child run of the study. Models of the trials are not registered
        result = run_experiment(
            config,
            data,
            run_name=run_name,
            nested=True,
            register=False,
            trial=trial,
            device=device,
            num_workers=num_workers,
        )
        return result["val_accuracy"]

    return objective


@click.command()
@click.option("--n-trials", type=int, default=10, show_default=True)
@click.option(
    "--trial-epochs",
    type=int,
    default=3,
    show_default=True,
    help="Epochs of every trial (short: the aim is to compare configurations).",
)
@click.option(
    "--final-epochs",
    type=int,
    default=8,
    show_default=True,
    help="Epochs to train again the best configuration (this one is registered).",
)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option("--device", default="auto", show_default=True)
@click.option("--num-workers", type=int, default=0, show_default=True)
@click.option("--data-dir", default=DATA_DIR, show_default=True)
def main(n_trials, trial_epochs, final_epochs, seed, device, num_workers, data_dir):
    """Search the hyperparameters with Optuna and register the best model."""
    click.echo(f"MLflow tracking URI: {setup_mlflow()}")
    data = load_data(data_dir)

    # Reproducible sampler (TPE) and a pruner that stops the bad trials early
    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1)
    study = optuna.create_study(
        direction="maximize", sampler=sampler, pruner=pruner, study_name="pets"
    )

    with mlflow.start_run(run_name=f"optuna-search-{datetime.now():%H%M%S}"):
        mlflow.log_params(
            {
                "search_space": json.dumps(
                    {
                        "model_name": ARCHITECTURES,
                        "batch_size": BATCH_SIZES,
                        "learning_rate": f"log-uniform {LEARNING_RATE_RANGE}",
                    }
                ),
                "n_trials": n_trials,
                "trial_epochs": trial_epochs,
                "final_epochs": final_epochs,
                "sampler": f"TPESampler(seed={seed})",
                "pruner": "MedianPruner(n_startup_trials=3, n_warmup_steps=1)",
                "objective": "maximize val_accuracy",
                "seed": seed,
            }
        )

        study.optimize(
            make_objective(data, trial_epochs, seed, device, num_workers),
            n_trials=n_trials,
        )

        states = [trial.state for trial in study.trials]
        mlflow.log_metrics(
            {
                "best_val_accuracy": study.best_value,
                "n_trials_complete": states.count(optuna.trial.TrialState.COMPLETE),
                "n_trials_pruned": states.count(optuna.trial.TrialState.PRUNED),
            }
        )
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_param("best_trial_number", study.best_trial.number)
        # Table of trials (parameters, values, states, durations)
        mlflow.log_text(study.trials_dataframe().to_csv(index=False), "trials.csv")

        # Train the best configuration again, with more epochs, and register it
        best_config = {**study.best_params, "epochs": final_epochs, "seed": seed}
        click.echo(f"Best configuration: {best_config}")
        run_experiment(
            best_config,
            data,
            run_name=f"best-{study.best_params['model_name']}-final",
            nested=True,
            register=True,
            device=device,
            num_workers=num_workers,
        )


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
