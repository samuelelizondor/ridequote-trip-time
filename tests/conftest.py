"""Shared test setup: no test talks to W&B; tests that check tracking switch in recording fakes."""

from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def _wandb_off(monkeypatch):
    """WANDB_MODE=disabled makes start_run return None, so every test runs without W&B."""
    monkeypatch.setenv("WANDB_MODE", "disabled")


class FakeArtifact:
    """Stands in for wandb.Artifact: records its name, type, metadata and files."""

    def __init__(
        self, name, type, description, metadata
    ):  # same keywords as wandb.Artifact
        self.name, self.type, self.description, self.metadata = (
            name,
            type,
            description,
            metadata,
        )
        self.files = []

    def add_file(self, path):
        self.files.append(path)


class FakeRun:
    """Stands in for a W&B run: records what is logged, the artifacts and the exit code."""

    name = "fake-run"

    def __init__(self):
        self.init_kwargs, self.logged, self.artifacts, self.exit_code = {}, {}, [], None

    def log(self, values):
        self.logged.update(values)

    def log_artifact(self, artifact):
        self.artifacts.append(artifact)

    def finish(self, exit_code):
        self.exit_code = exit_code


@pytest.fixture
def fake_wandb(monkeypatch):
    """Online W&B with a placeholder key, but wandb.init and wandb.Artifact are recording fakes."""
    # Imported here, not at the top, so the other tests still run if tracking fails to import
    from src import tracking

    run = FakeRun()

    def init(**kwargs):
        run.init_kwargs = kwargs
        return run

    monkeypatch.setattr(
        tracking, "wandb", SimpleNamespace(init=init, Artifact=FakeArtifact)
    )
    monkeypatch.setenv("WANDB_MODE", "online")
    monkeypatch.setenv("WANDB_API_KEY", "placeholder")
    return run
