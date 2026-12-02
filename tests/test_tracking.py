"""Tests for src/tracking.py: the W&B switches, the lineage helpers and what reaches W&B.

Unit tests use recording fakes (tests/conftest.py), never the network; the integration tests read
the real config.yaml, the real DVC pointer and a real Git repository in tmp_path.
"""

import subprocess
from pathlib import Path

import pytest

from src import tracking
from src.config import CONFIG_PATH, load_config

SETTINGS = {
    "wandb": {
        "enabled": True,
        "project": "test-project",
        "job_type": "training-pipeline",
        "tags": ["test"],
        "model_name": "test_model",
    }
}
LINEAGE = {"git_commit": "abc123", "raw_data_md5": "0" * 32}


def test_unit_start_run_returns_none_when_tracking_is_off(monkeypatch, fake_wandb):
    """wandb.enabled false or WANDB_MODE=disabled: no run, and wandb.init is never called."""
    switched_off = {"wandb": {**SETTINGS["wandb"], "enabled": False}}
    assert tracking.start_run(switched_off, LINEAGE) is None
    monkeypatch.setenv("WANDB_MODE", "DISABLED")
    assert tracking.start_run(SETTINGS, LINEAGE) is None
    assert not fake_wandb.init_kwargs


def test_unit_start_run_needs_an_api_key_only_when_online(monkeypatch, fake_wandb):
    """Online without WANDB_API_KEY fails fast, before wandb.init; offline needs no key."""
    monkeypatch.delenv("WANDB_API_KEY")
    with pytest.raises(ValueError, match="WANDB_API_KEY is not set"):
        tracking.start_run(SETTINGS, LINEAGE)
    assert not fake_wandb.init_kwargs
    monkeypatch.setenv("WANDB_MODE", "offline")
    assert tracking.start_run(SETTINGS, LINEAGE) is fake_wandb


def test_unit_start_run_sends_names_settings_and_lineage(monkeypatch, fake_wandb):
    """The run gets the entity from the environment, names from config, and the lineage."""
    monkeypatch.setenv("WANDB_ENTITY", "test-entity")
    assert tracking.start_run(SETTINGS, LINEAGE) is fake_wandb
    sent = fake_wandb.init_kwargs
    assert (sent["entity"], sent["project"]) == ("test-entity", "test-project")
    assert (sent["job_type"], sent["tags"]) == ("training-pipeline", ["test"])
    assert sent["config"] == {**SETTINGS, "lineage": LINEAGE}
    monkeypatch.setenv("WANDB_ENTITY", "")
    tracking.start_run(SETTINGS, LINEAGE)
    assert fake_wandb.init_kwargs["entity"] is None


def test_unit_helpers_do_nothing_without_a_run(tmp_path):
    """run=None (tracking off): logging, registering and finishing are no-ops, even with no file."""
    tracking.log_metrics(None, {"mae": 1.0}, "val")
    tracking.log_model(None, tmp_path / "missing.joblib", "test_model", {})
    tracking.finish_run(None, exit_code=1)


def test_unit_metrics_model_and_exit_code_reach_the_run(fake_wandb, tmp_path):
    """Metrics are prefixed floats, the model file becomes a model artifact, exit code is passed."""
    model_path = tmp_path / "model.joblib"
    model_path.write_bytes(b"model")

    tracking.log_metrics(fake_wandb, {"mae": 3, "on_time_share": 0.586}, "val")
    tracking.log_model(fake_wandb, model_path, "test_model", LINEAGE)
    tracking.finish_run(fake_wandb, exit_code=1)

    assert fake_wandb.logged == {"val/mae": 3.0, "val/on_time_share": 0.586}
    (artifact,) = fake_wandb.artifacts
    assert (artifact.name, artifact.type) == ("test_model", "model")
    assert artifact.metadata == LINEAGE
    assert artifact.files == [str(model_path)]
    assert fake_wandb.exit_code == 1


def test_unit_dvc_md5_reads_the_pointer_or_returns_unknown(tmp_path):
    """The md5 comes from <file>.dvc; a missing or malformed pointer gives "unknown"."""
    data = tmp_path / "trips.csv"
    pointer = Path(f"{data}.dvc")
    assert tracking.dvc_md5(data) == "unknown"
    pointer.write_text("outs:\n- md5: 1e8565fc\n  path: trips.csv\n", encoding="utf-8")
    assert tracking.dvc_md5(data) == "1e8565fc"
    pointer.write_text("outs: []\n", encoding="utf-8")
    assert tracking.dvc_md5(data) == "unknown"


def test_unit_git_commit_falls_back_when_git_cannot_run(monkeypatch, tmp_path):
    """No Git: GITHUB_SHA in CI, otherwise "unknown"."""

    def no_git(*args, **kwargs):
        raise OSError("git not found")

    monkeypatch.setattr(tracking.subprocess, "run", no_git)
    monkeypatch.setenv("GITHUB_SHA", "ci-commit")
    assert tracking.git_commit(tmp_path) == "ci-commit"
    monkeypatch.delenv("GITHUB_SHA")
    assert tracking.git_commit(tmp_path) == "unknown"


def test_integration_git_commit_marks_uncommitted_changes(tmp_path):
    """In a real repository: the HEAD SHA when clean, "-dirty" added once a tracked file changes."""

    def git(*args):
        command = [
            "git",
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.com",
            *args,
        ]
        return subprocess.run(
            command, cwd=tmp_path, check=True, capture_output=True, text=True
        )

    git("init", "-q")
    (tmp_path / "code.py").write_text("x = 1\n", encoding="utf-8")
    git("add", "code.py")
    git("commit", "-q", "-m", "first")
    head = git("rev-parse", "HEAD").stdout.strip()

    assert tracking.git_commit(tmp_path) == head
    (tmp_path / "code.py").write_text("x = 2\n", encoding="utf-8")
    assert tracking.git_commit(tmp_path) == f"{head}-dirty"


def test_integration_config_and_raw_data_pointer_feed_tracking():
    """config.yaml names the W&B project and model; the raw data's DVC pointer gives a real md5."""
    settings = load_config(CONFIG_PATH, required_sections=("paths", "wandb"))
    wandb_settings = settings["wandb"]
    assert isinstance(wandb_settings["enabled"], bool)
    assert wandb_settings["project"] == "ridequote-trip-time"
    assert wandb_settings["model_name"]
    md5 = tracking.dvc_md5(CONFIG_PATH.parent / settings["paths"]["raw_data"])
    assert len(md5) == 32 and int(md5, 16) >= 0
