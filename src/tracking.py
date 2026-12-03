"""Experiment tracking and model registry with Weights & Biases (W&B), kept in one module.

Inputs: the wandb section of config.yaml (names only); WANDB_API_KEY, WANDB_ENTITY and WANDB_MODE
from the environment (.env locally, never config.yaml or Git).
Outputs: one W&B run per pipeline run, with the settings, the Git commit, the raw-data md5,
metrics and gate results; the model file as a versioned artifact, only after every gate is met.
For the API: batches of live predictions, each as a table in a run of its own.
Why: main.py and api.py stay free of wandb calls; every helper does nothing when tracking is off,
so tests and CI run with W&B switched off, and a model version always traces back to its code
and data.
"""

import logging
import os
import subprocess
import tempfile
from pathlib import Path

import wandb
import yaml

logger = logging.getLogger(__name__)


def _tracking_off(wandb_settings: dict) -> bool:
    """True when wandb.enabled is false in config.yaml or WANDB_MODE is "disabled"."""
    return not wandb_settings["enabled"] or _mode() == "disabled"


def _key_missing() -> bool:
    """True when W&B would upload (online, the default) but WANDB_API_KEY is not set."""
    return _mode() != "offline" and not os.getenv("WANDB_API_KEY")


def _mode() -> str:
    """WANDB_MODE from the environment: online (default), offline or disabled."""
    return os.getenv("WANDB_MODE", "online").lower()


def git_commit(repo_root: Path) -> str:
    """Return the commit the code was run from.

    Inputs: repo_root, a folder inside the Git checkout.
    Outputs: the HEAD commit SHA, with "-dirty" added when tracked files have uncommitted
    changes; GITHUB_SHA (CI) or "unknown" when Git cannot be run.
    Why: a model version must name the exact code that produced it, and say when it cannot.
    """
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
        changes = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return os.getenv("GITHUB_SHA", "unknown")
    return f"{sha}-dirty" if changes else sha


def dvc_md5(data_path: Path) -> str:
    """Return the md5 that the file's DVC pointer (<file>.dvc) records, or "unknown".

    Inputs: data_path, a DVC-tracked file such as data/raw/yellow_trips_2024_01.csv.
    Outputs: the md5 string; "unknown" when the pointer is missing or unreadable.
    Why: the md5 links a model version to the exact data version on DagsHub (dvc pull restores it).
    """
    pointer = Path(f"{data_path}.dvc")
    try:
        outs = yaml.safe_load(pointer.read_text(encoding="utf-8"))["outs"]
        return str(outs[0]["md5"])
    except (OSError, yaml.YAMLError, KeyError, IndexError, TypeError):
        return "unknown"


def start_run(settings: dict, lineage: dict[str, str]):
    """Start one W&B run for this pipeline run, or return None when tracking is off.

    Inputs: settings, the whole config (its wandb section names the project, job type, run name
    and tags); lineage, {"git_commit": ..., "raw_data_md5": ...}.
    Outputs: an active W&B run; None when wandb.enabled is false or WANDB_MODE is "disabled".
    Raises ValueError when tracking is on and online but WANDB_API_KEY is not set.
    Why: one switch turns tracking off for tests and CI; a missing key fails fast and clearly.
    """
    wandb_settings = settings["wandb"]
    if _tracking_off(wandb_settings):
        logger.info("W&B tracking off (wandb.enabled false or WANDB_MODE=disabled)")
        return None
    if _key_missing():
        raise ValueError(
            "WANDB_API_KEY is not set: add it to .env (see .env.example), "
            "or set WANDB_MODE=disabled to run without W&B"
        )
    run = wandb.init(
        entity=os.getenv("WANDB_ENTITY") or None,
        project=wandb_settings["project"],
        job_type=wandb_settings["job_type"],
        name=wandb_settings["run_name"],
        tags=wandb_settings["tags"],
        config={**settings, "lineage": lineage},
    )
    logger.info(
        "W&B run %s | project %s | commit %s | raw data md5 %s",
        run.name,
        wandb_settings["project"],
        lineage["git_commit"],
        lineage["raw_data_md5"],
    )
    return run


def log_metrics(run, metrics: dict[str, float], prefix: str) -> None:
    """Log numbers under prefix/<name> (for example val/mae); does nothing when run is None."""
    if run is None:
        return
    run.log({f"{prefix}/{key}": float(value) for key, value in metrics.items()})


def log_model(run, model_path: Path, model_name: str, metadata: dict) -> None:
    """Version the saved model file as a W&B model artifact (v0, v1, ...).

    Inputs: run (or None); model_path, the saved joblib file; model_name, the registry name from
    config.yaml; metadata, stored on the version (lineage and gate results).
    Outputs: None; a new version of model_name in the W&B project; nothing when run is None.
    Why: main.py calls it only after every gate is met, so every registered version passed them.
    """
    if run is None:
        return
    artifact = wandb.Artifact(
        name=model_name,
        type="model",
        description="Trip-time model (preprocessing and regressor); passed every quality gate",
        metadata=metadata,
    )
    artifact.add_file(str(model_path))
    run.log_artifact(artifact)
    logger.info("Registered model in W&B: %s", model_name)


def finish_run(run, exit_code: int) -> None:
    """Close the run so W&B uploads everything; exit_code 1 marks the run as failed."""
    if run is None:
        return
    run.finish(exit_code=exit_code)


def _ready_to_send(wandb_settings: dict, row_count: int) -> bool:
    """True when there are rows and tracking is on with a key; warns if only the key is missing."""
    if not row_count or _tracking_off(wandb_settings):
        return False
    if _key_missing():
        logger.warning(
            "Prediction logs not sent: WANDB_API_KEY is not set (%s rows dropped)",
            row_count,
        )
        return False
    return True


def log_prediction_batch(
    settings: dict, rows: list[dict], serving: dict[str, str]
) -> bool:
    """Send one batch of the API's predictions to W&B, as one table in a run of its own.

    Inputs: settings, the whole config (wandb: enabled, project, prediction_job_type,
    prediction_table); rows, one dict per quoted booking, all with the same keys; serving, the
    model version and Git commit the API runs, stored as the run's config.
    Outputs: True when the batch reached W&B; False when tracking is off, rows is empty, the key
    is missing or the upload failed. Failures are logged, never raised.
    Why: monitoring must never break serving; one run per batch, with its own job type, keeps
    live predictions apart from training runs and filterable by model version.
    """
    wandb_settings = settings["wandb"]
    if not _ready_to_send(wandb_settings, len(rows)):
        return False
    columns = list(rows[0])
    try:
        run = wandb.init(
            entity=os.getenv("WANDB_ENTITY") or None,
            project=wandb_settings["project"],
            job_type=wandb_settings["prediction_job_type"],
            config=serving,
            reinit="create_new",  # several batches may upload at the same time
            dir=tempfile.gettempdir(),  # run files stay out of the repo and the image's /app
        )
        table = wandb.Table(
            columns=columns, data=[[row[name] for name in columns] for row in rows]
        )
        run.log({wandb_settings["prediction_table"]: table})
        finish_run(run, exit_code=0)
    except (wandb.errors.Error, OSError, ValueError) as exc:
        logger.error("Prediction logs not sent to W&B (%s rows): %s", len(rows), exc)
        return False
    logger.info("Sent %s prediction logs to W&B", len(rows))
    return True
