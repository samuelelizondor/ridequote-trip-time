"""Tests for src/tracking.py: the W&B switches, the lineage helpers and what reaches W&B.

Unit tests use recording fakes (tests/conftest.py), never the network; the integration tests read
the real config.yaml, the real DVC pointer and a real Git repository in tmp_path.
"""

import re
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
        "run_name": "01-test-baseline",
        "tags": ["test"],
        "model_name": "test_model",
        "prediction_job_type": "prediction-logs",
        "prediction_table": "prediction_logs",
    }
}
LINEAGE = {"git_commit": "abc123", "raw_data_md5": "0" * 32}
PREDICTION_ROWS = [
    {"trip_id": "a", "passenger_count": 1.0, "predicted_duration_min": 5.9},
    {"trip_id": "b", "passenger_count": None, "predicted_duration_min": 30.4},
]
SERVING = {"model_version": "test_model:v0", "git_commit": "abc123"}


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
    assert sent["name"] == "01-test-baseline"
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


def test_unit_prediction_batch_is_one_table_in_its_own_run(monkeypatch, fake_wandb):
    """One batch: a new run (job type prediction-logs) holding one table row per prediction."""
    monkeypatch.setenv("WANDB_ENTITY", "test-entity")

    sent = tracking.log_prediction_batch(SETTINGS, PREDICTION_ROWS, SERVING)

    assert sent is True
    assert fake_wandb.init_kwargs["entity"] == "test-entity"
    assert fake_wandb.init_kwargs["project"] == "test-project"
    assert fake_wandb.init_kwargs["job_type"] == "prediction-logs"
    assert fake_wandb.init_kwargs["config"] == SERVING
    assert fake_wandb.init_kwargs["reinit"] == "create_new"
    table = fake_wandb.logged["prediction_logs"]
    assert table.columns == ["trip_id", "passenger_count", "predicted_duration_min"]
    assert table.data == [["a", 1.0, 5.9], ["b", None, 30.4]]
    assert fake_wandb.exit_code == 0


def test_unit_prediction_batch_is_skipped_when_tracking_is_off(monkeypatch, fake_wandb):
    """No rows, wandb.enabled false or WANDB_MODE=disabled: nothing is sent, nothing breaks."""
    switched_off = {"wandb": {**SETTINGS["wandb"], "enabled": False}}

    assert tracking.log_prediction_batch(SETTINGS, [], SERVING) is False
    assert (
        tracking.log_prediction_batch(switched_off, PREDICTION_ROWS, SERVING) is False
    )
    monkeypatch.setenv("WANDB_MODE", "disabled")
    assert tracking.log_prediction_batch(SETTINGS, PREDICTION_ROWS, SERVING) is False
    assert not fake_wandb.init_kwargs


def test_unit_prediction_batch_without_a_key_warns_instead_of_failing(
    monkeypatch, fake_wandb, caplog
):
    """Online without WANDB_API_KEY: the batch is dropped with a warning; serving goes on."""
    monkeypatch.delenv("WANDB_API_KEY")

    with caplog.at_level("WARNING", logger="src.tracking"):
        sent = tracking.log_prediction_batch(SETTINGS, PREDICTION_ROWS, SERVING)

    assert sent is False
    assert "WANDB_API_KEY is not set" in caplog.text
    assert not fake_wandb.init_kwargs


def test_unit_failed_upload_is_logged_not_raised(monkeypatch, fake_wandb, caplog):
    """W&B unreachable: the error is logged and the API keeps answering."""

    def unreachable(**kwargs):
        raise tracking.wandb.errors.CommError("network down")

    monkeypatch.setattr(tracking.wandb, "init", unreachable)
    with caplog.at_level("ERROR", logger="src.tracking"):
        sent = tracking.log_prediction_batch(SETTINGS, PREDICTION_ROWS, SERVING)

    assert sent is False
    assert "network down" in caplog.text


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
    """config.yaml names the W&B project, model and prediction logs; the raw data's DVC pointer
    gives a real md5."""
    settings = load_config(CONFIG_PATH, required_sections=("paths", "wandb", "api"))
    wandb_settings = settings["wandb"]
    assert isinstance(wandb_settings["enabled"], bool)
    assert wandb_settings["project"] == "ridequote-trip-time"
    assert wandb_settings["model_name"]
    assert wandb_settings["prediction_job_type"] != wandb_settings["job_type"]
    assert wandb_settings["prediction_table"]
    # A readable run name: a number, then the model; its role (baseline or candidate) is a tag
    roles = {"baseline", "candidate"} & set(wandb_settings["tags"])
    assert re.fullmatch(r"\d{2}-[a-z0-9.-]+", wandb_settings["run_name"])
    assert len(roles) == 1 and roles.pop() in wandb_settings["run_name"]
    assert settings["api"]["log_batch_size"] == 20
    md5 = tracking.dvc_md5(CONFIG_PATH.parent / settings["paths"]["raw_data"])
    assert len(md5) == 32 and int(md5, 16) >= 0
