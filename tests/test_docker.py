"""Tests for the image rules: Dockerfile, .dockerignore and conda-lock.yml, read as text.

No Docker needed: these checks run in seconds on any laptop or CI runner. They catch the
mistakes that only show up later, in a failed build or a bloated image: a module the API imports
left out of the image, a training file or data folder let in, or a lock that no longer matches
environment.yml. Building and calling the image is the smoke test's job.
"""

import ast
import re
from pathlib import Path

import pytest
import yaml

from src.config import CONFIG_PATH, load_config

ROOT = Path(__file__).resolve().parents[1]
DEVELOPMENT_PATHS = (
    "tests",
    "notebooks",
    "scripts",
    "reports",
    "logs",
    "wandb",
    ".github",
    ".dvc",
    ".env",
    "data/raw",
    "data/processed",
    "data/inference",
    "data/final_check",
    "src/main.py",
    "src/train.py",
)


def _dockerignore_rules() -> list[str]:
    """The .dockerignore rules in order, without comments or blank lines."""
    lines = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def _allowed_paths() -> set[str]:
    """The paths the allow-list lets into the build (the "!" rules)."""
    return {rule[1:] for rule in _dockerignore_rules() if rule.startswith("!")}


def _src_imports(module: str) -> set[str]:
    """The src modules one src module imports (from src import x, from src.x import y)."""
    tree = ast.parse((ROOT / "src" / f"{module}.py").read_text(encoding="utf-8"))
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "src":
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
            "src."
        ):
            found.add(node.module.split(".")[1])
    return found


def _serving_modules() -> set[str]:
    """api.py and every src module it reaches through imports, plus features.py."""
    found, todo = set(), ["api"]
    while todo:
        module = todo.pop()
        if module not in found:
            found.add(module)
            todo.extend(_src_imports(module))
    return found | {"features"}


def _environment_packages() -> dict[str, str]:
    """environment.yml dependencies as {name: exact pin or ""}.

    "pandas=3.1.1" is pinned to 3.1.1; "pydantic>=2" and "pyyaml" are not pinned.
    """
    environment = yaml.safe_load((ROOT / "environment.yml").read_text(encoding="utf-8"))
    packages = {}
    for spec in environment["dependencies"]:
        match = re.fullmatch(r"([\w.-]+)\s*(?:={1,2}\s*([\w.]+))?.*", spec.strip())
        packages[match.group(1)] = match.group(2) or ""
    return packages


@pytest.fixture(scope="module")
def lock() -> dict:
    """conda-lock.yml, parsed once (it lists every package for every platform)."""
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    with open(ROOT / "conda-lock.yml", encoding="utf-8") as handle:
        return yaml.load(handle, Loader=loader)


def _locked_versions(lock: dict, platform: str) -> dict[str, str]:
    """{package name: locked version} for one platform."""
    return {
        package["name"]: package["version"]
        for package in lock["package"]
        if package["platform"] == platform
    }


def test_unit_dockerignore_is_an_allow_list():
    """Ignore everything first, then let files in one by one."""
    assert _dockerignore_rules()[0] == "**"


def test_unit_dockerignore_lets_in_exactly_the_serving_code():
    """Every module api.py needs is in the image; no training module is."""
    allowed_src = {
        Path(path).stem
        for path in _allowed_paths()
        if path.startswith("src/") and path.endswith(".py")
    }

    assert allowed_src - {"__init__"} == _serving_modules()
    assert "src/__init__.py" in _allowed_paths()


def test_unit_dockerignore_keeps_development_files_out():
    """No data, tests, notebooks, workflows, secrets or training code in the build context."""
    for allowed in _allowed_paths():
        for blocked in DEVELOPMENT_PATHS:
            assert allowed != blocked and not allowed.startswith(f"{blocked}/"), allowed


def test_integration_dockerignore_paths_exist_or_come_from_config():
    """Code and settings exist; the model and zone table are where config.yaml says they are."""
    paths = load_config(CONFIG_PATH, required_sections=("paths",))["paths"]
    generated = {paths["model"], paths["zone_table"]}

    for allowed in _allowed_paths() - generated:
        assert (ROOT / allowed).is_file(), allowed
    assert generated <= _allowed_paths()


def test_unit_dockerfile_follows_the_image_rules():
    """Installs the lock, runs as a regular user, checks /health, serves on Render's PORT, trusts
    HTTPS servers."""
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    users = re.findall(r"^USER\s+(\S+)", dockerfile, flags=re.MULTILINE)

    assert "conda-lock install" in dockerfile and "COPY conda-lock.yml" in dockerfile
    assert users and users[-1] not in {"root", "0"}
    assert re.search(
        r"^HEALTHCHECK .*/health", dockerfile, flags=re.MULTILINE | re.DOTALL
    )
    assert "uvicorn src.api:app" in dockerfile and "${PORT:-8000}" in dockerfile
    assert "ARG MODEL_VERSION" in dockerfile and "ARG GIT_COMMIT" in dockerfile
    # Labels: GHCR and docker inspect show which commit and model an image carries
    one_line = dockerfile.replace("\\\n", " ")  # join continued lines
    labels = " ".join(re.findall(r"^LABEL (.+)$", one_line, flags=re.MULTILINE))
    assert "org.opencontainers.image.revision=$GIT_COMMIT" in labels
    assert "ridequote.model-version=$MODEL_VERSION" in labels
    # Slim Debian has no system CA certificates: W&B uploads need the env's bundle
    assert "SSL_CERT_FILE=/opt/env/ssl/cacert.pem" in dockerfile


def test_unit_lock_matches_environment_yml(lock):
    """Every environment.yml package is locked for every platform, at its pinned version.

    Fails when environment.yml changed but conda-lock.yml was not regenerated.
    """
    for platform in lock["metadata"]["platforms"]:
        locked = _locked_versions(lock, platform)
        for name, pinned in _environment_packages().items():
            assert name in locked, f"{name} is not in conda-lock.yml for {platform}"
            version = locked[name]
            assert (
                not pinned or version == pinned or version.startswith(f"{pinned}.")
            ), f"{name}={pinned} in environment.yml, {version} in conda-lock.yml ({platform})"


def test_unit_image_packages_are_locked_for_linux(lock):
    """The packages the Dockerfile keeps (RUNTIME_ROOTS) are in the lock for both Linux platforms."""
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    roots = re.search(r'ARG RUNTIME_ROOTS="([^"]+)"', dockerfile).group(1).split()

    assert {"python", "scikit-learn", "fastapi", "pydantic", "uvicorn"} <= set(roots)
    for platform in ("linux-64", "linux-aarch64"):
        assert set(roots) <= set(_locked_versions(lock, platform)), platform
