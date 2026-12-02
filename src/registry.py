"""Model registry reads: download the W&B model version that carries an alias such as prod.

Inputs: settings (wandb.project, wandb.model_name, paths.model); the alias; WANDB_ENTITY and
WANDB_API_KEY from the environment (.env locally, secrets in CI and on Render).
Outputs: the model file copied to a local path, and the concrete version it came from
(for example trip_time_model:v0).
Used by: api.py when MODEL_SOURCE=wandb; the release workflow will use it to put prod in the image.
Why: a person moves the alias to promote a model; naming the concrete version says exactly which
model answers. Read only: writing to W&B (runs, versions) stays in src/tracking.py.
"""

import os
import shutil
import tempfile
from pathlib import Path

import wandb

SOURCE_NAME = "wandb"


def model_reference(settings: dict, alias: str) -> str:
    """Full W&B reference, entity/project/model_name:alias; ValueError without WANDB_ENTITY."""
    entity = os.getenv("WANDB_ENTITY")
    if not entity:
        raise ValueError(
            "WANDB_ENTITY is not set: add your W&B username or team to .env (see .env.example)"
        )
    wandb_settings = settings["wandb"]
    return (
        f"{entity}/{wandb_settings['project']}/{wandb_settings['model_name']}:{alias}"
    )


def download_by_alias(settings: dict, alias: str, output: Path, api=None) -> str:
    """Copy the model file of the version that carries alias to output; return that version.

    Inputs: settings; alias, for example "prod"; output, where to write the model file;
    api, a W&B client (tests pass a fake; None creates wandb.Api(), which reads WANDB_API_KEY).
    Outputs: the concrete version, for example "trip_time_model:v0".
    Raises LookupError when no version carries the alias, W&B refuses the request, or the version
    holds no model file; ValueError when WANDB_ENTITY is not set.
    Why: serving and releases ask for a role (prod), then report the fact (v0) they received.
    """
    reference = model_reference(settings, alias)
    file_name = Path(settings["paths"]["model"]).name
    try:
        artifact = (api or wandb.Api()).artifact(reference, type="model")
    except (ValueError, wandb.errors.Error) as exc:
        raise LookupError(
            f"No model version carries the alias {alias!r} ({reference}); "
            f"promote a gated version in W&B first. W&B said: {exc}"
        ) from exc
    with tempfile.TemporaryDirectory() as folder:
        source = Path(artifact.download(root=folder)) / file_name
        if not source.is_file():
            raise LookupError(f"{reference} has no file named {file_name}")
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, output)
    return f"{settings['wandb']['model_name']}:{artifact.version}"
