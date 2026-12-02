"""Experiment tracking and model registry with Weights & Biases (W&B), kept in one module.

Inputs: the wandb section of config.yaml (names only); WANDB_API_KEY, WANDB_ENTITY and WANDB_MODE
from the environment (.env locally, never config.yaml or Git).
Outputs: one W&B run per pipeline run, with the settings, the Git commit, the raw-data md5,
metrics and gate results; the model file as a versioned artifact, only after every gate is met.
Why: main.py stays a recipe; every helper does nothing when run is None, so tests and CI run
the pipeline with W&B switched off, and a model version always traces back to its code and data.
"""

import logging
import os
import subprocess
from pathlib import Path

import wandb
import yaml

logger = logging.getLogger(__name__)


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

    Inputs: settings, the whole config (its wandb section names the project, job type and tags);
    lineage, {"git_commit": ..., "raw_data_md5": ...}.
    Outputs: an active W&B run; None when wandb.enabled is false or WANDB_MODE is "disabled".
    Raises ValueError when tracking is on and online but WANDB_API_KEY is not set.
    Why: one switch turns tracking off for tests and CI; a missing key fails fast and clearly.
    """
    wandb_settings = settings["wandb"]
    mode = os.getenv("WANDB_MODE", "online").lower()
    if not wandb_settings["enabled"] or mode == "disabled":
        logger.info("W&B tracking off (wandb.enabled false or WANDB_MODE=disabled)")
        return None
    if mode != "offline" and not os.getenv("WANDB_API_KEY"):
        raise ValueError(
            "WANDB_API_KEY is not set: add it to .env (see .env.example), "
            "or set WANDB_MODE=disabled to run without W&B"
        )
    run = wandb.init(
        entity=os.getenv("WANDB_ENTITY") or None,
        project=wandb_settings["project"],
        job_type=wandb_settings["job_type"],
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
