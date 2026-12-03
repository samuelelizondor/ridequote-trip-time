"""Release step: resolve the W&B alias prod to one concrete model version and download its file.

Inputs: config.yaml (wandb.project, wandb.model_name, paths.model); WANDB_API_KEY and WANDB_ENTITY
from the environment (GitHub secret and variable in the release job, .env on a laptop).
Outputs: the model file at paths.model (models/model.joblib), where the Dockerfile copies it from;
the version, for example trip_time_model:v1, printed and written to $GITHUB_OUTPUT as
model_version, so the image build can label the image with it.
Used by: .github/workflows/deploy.yml (publish-image job), before docker build.
Why: "promote with a label, ship with a release": a person moves prod in W&B; the release bakes the
version prod points to into the image, never the model CI trained. Read only: nothing in W&B moves.

Usage: python scripts/fetch_prod_model.py [--alias prod] [--output models/model.joblib]
"""

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
# Run as a file, only scripts/ would be on the path: add the repository for src/
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import config, registry  # noqa: E402  (needs the path above)


def _load_dotenv() -> None:
    """On a laptop, read .env; the release job sets the variables itself and they win."""
    try:
        from dotenv import load_dotenv
    except ImportError:  # the release job installs only what this script needs
        return
    load_dotenv(REPO_ROOT / ".env", override=False)


def main(argv: list[str] | None = None, api=None) -> str:
    """Download the version that carries the alias; return it, for example trip_time_model:v1.

    Inputs: argv, the command line (None reads sys.argv); api, a W&B client (tests pass a fake;
    None lets src/registry.py create wandb.Api()).
    Raises LookupError when no version carries the alias, ValueError without WANDB_ENTITY.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--alias", default="prod", help="W&B alias to ship (default prod)"
    )
    parser.add_argument(
        "--output", type=Path, help="where to save the model (default paths.model)"
    )
    args = parser.parse_args(argv)
    _load_dotenv()

    settings = config.load_config(
        config.CONFIG_PATH, required_sections=("paths", "wandb")
    )
    output = args.output or REPO_ROOT / settings["paths"]["model"]
    version = registry.download_by_alias(settings, args.alias, output, api=api)

    print(f"W&B alias {args.alias} -> {version}, saved to {output}")
    github_output = os.getenv("GITHUB_OUTPUT")
    if github_output:
        with open(github_output, "a", encoding="utf-8") as handle:
            handle.write(f"model_version={version}\n")
    return version


if __name__ == "__main__":
    try:
        main()
    except (LookupError, ValueError) as error:
        sys.exit(f"FAILED: {error}")
