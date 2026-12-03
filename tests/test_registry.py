"""Tests for src/registry.py: resolve an alias to one model version and copy its file.

A fake W&B client stands in for wandb.Api(), so no test needs a network or an account; the
settings come from the real config.yaml.
"""

from pathlib import Path

import pytest

from src import registry
from src.config import CONFIG_PATH, load_config

SETTINGS = load_config(CONFIG_PATH)


class FakeArtifact:
    """A model version: its number, and whether its folder holds the model file."""

    def __init__(self, version: str, has_file: bool = True):
        self.version, self.has_file = version, has_file

    def download(self, root):
        if self.has_file:
            (Path(root) / Path(SETTINGS["paths"]["model"]).name).write_bytes(b"model")
        return root


class FakeApi:
    """Answers artifact() like wandb.Api(): known references resolve, others raise ValueError."""

    def __init__(self, known: dict):
        self.known, self.requests = known, []

    def artifact(self, name, type=None):  # same keywords as wandb.Api().artifact
        self.requests.append((name, type))
        if name not in self.known:
            raise ValueError(f"artifact membership {name!r} not found")
        return self.known[name]


def _reference(alias: str) -> str:
    wandb_settings = SETTINGS["wandb"]
    return f"test-entity/{wandb_settings['project']}/{wandb_settings['model_name']}:{alias}"


def test_unit_download_by_alias_copies_the_file_and_names_the_version(
    monkeypatch, tmp_path
):
    """prod resolves to one concrete version; its model file lands at output (folders created)."""
    monkeypatch.setenv("WANDB_ENTITY", "test-entity")
    api = FakeApi({_reference("prod"): FakeArtifact("v3")})
    output = tmp_path / "nested" / "model.joblib"

    version = registry.download_by_alias(SETTINGS, "prod", output, api=api)

    assert version == f"{SETTINGS['wandb']['model_name']}:v3"
    assert output.read_bytes() == b"model"
    assert api.requests == [(_reference("prod"), "model")]


def test_unit_download_by_alias_needs_an_entity(monkeypatch, tmp_path):
    """No WANDB_ENTITY: a clear ValueError before any call to W&B."""
    monkeypatch.delenv("WANDB_ENTITY", raising=False)
    api = FakeApi({})
    with pytest.raises(ValueError, match="WANDB_ENTITY"):
        registry.download_by_alias(SETTINGS, "prod", tmp_path / "model.joblib", api=api)
    assert not api.requests


def test_unit_download_by_alias_explains_a_missing_alias_or_file(monkeypatch, tmp_path):
    """No version carries the alias, or the version has no model file: LookupError, no file."""
    monkeypatch.setenv("WANDB_ENTITY", "test-entity")
    output = tmp_path / "model.joblib"
    with pytest.raises(LookupError, match="promote"):
        registry.download_by_alias(SETTINGS, "prod", output, api=FakeApi({}))
    empty = FakeApi({_reference("prod"): FakeArtifact("v4", has_file=False)})
    with pytest.raises(LookupError, match="has no file"):
        registry.download_by_alias(SETTINGS, "prod", output, api=empty)
    assert not output.exists()
