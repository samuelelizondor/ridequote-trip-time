"""Tests for the release scripts: scripts/fetch_prod_model.py and scripts/smoke_test.py.

fetch_prod_model: a fake W&B client stands in for wandb.Api(), so no test needs an account; the
registry logic itself is tested in tests/test_registry.py.
smoke_test: these unit tests replay a sleeping, broken or outdated service; tests/test_api.py runs
the same checks against the real API.
"""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.config import CONFIG_PATH, load_config

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
SETTINGS = load_config(CONFIG_PATH)
SAMPLE = json.loads((SCRIPTS / "sample_request.json").read_text(encoding="utf-8"))
HEALTHY = {
    "status": "ok",
    "model_loaded": True,
    "model_version": "trip_time_model:v1",
    "git_commit": "abc1234",
}


def load_script(name: str):
    """Import scripts/<name>.py as a module (scripts/ is a folder of tools, not a package)."""
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def fetch():
    return load_script("fetch_prod_model")


@pytest.fixture
def smoke():
    return load_script("smoke_test")


class FakeApi:
    """One model version that carries one alias, like the W&B registry."""

    def __init__(self, version="v1", alias="prod"):
        self.version, self.alias, self.requests = version, alias, []

    def artifact(self, name, type=None):  # same keywords as wandb.Api().artifact
        self.requests.append(name)
        if not name.endswith(f":{self.alias}"):
            raise ValueError(f"artifact membership {name!r} not found")

        def download(root):
            (Path(root) / Path(SETTINGS["paths"]["model"]).name).write_bytes(b"model")
            return root

        return SimpleNamespace(version=self.version, download=download)


@pytest.fixture
def release_env(fetch, tmp_path, monkeypatch):
    """A release job's environment: entity set, a GITHUB_OUTPUT file, no developer .env."""
    monkeypatch.setattr(fetch, "REPO_ROOT", tmp_path)
    monkeypatch.setenv("WANDB_ENTITY", "test-entity")
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "github_output.txt"))
    return tmp_path


def test_unit_fetch_bakes_the_prod_version_and_hands_it_to_the_workflow(
    fetch, release_env, capsys
):
    """prod resolves to one concrete version: file saved, version printed and in GITHUB_OUTPUT."""
    api = FakeApi(version="v1")
    output = release_env / "models" / "model.joblib"

    version = fetch.main(["--output", str(output)], api=api)

    assert version == "trip_time_model:v1"
    assert api.requests == ["test-entity/ridequote-trip-time/trip_time_model:prod"]
    assert output.read_bytes() == b"model"
    output_file = release_env / "github_output.txt"
    assert output_file.read_text() == "model_version=trip_time_model:v1\n"
    assert "prod -> trip_time_model:v1" in capsys.readouterr().out


def test_unit_fetch_writes_where_the_dockerfile_copies_the_model(fetch, release_env):
    """Without --output the model lands on paths.model, the file the image build copies."""
    fetch.main([], api=FakeApi())
    assert (release_env / SETTINGS["paths"]["model"]).read_bytes() == b"model"
    dockerfile = (SCRIPTS.parent / "Dockerfile").read_text()
    assert f"COPY {SETTINGS['paths']['model']} " in dockerfile


def test_unit_fetch_reads_dotenv_without_overriding_the_environment(
    fetch, release_env, monkeypatch
):
    """On a laptop .env supplies WANDB_ENTITY; in a release job the job's value wins."""
    (release_env / ".env").write_text("WANDB_ENTITY=laptop-entity\n")
    api = FakeApi()
    fetch.main(["--output", str(release_env / "model.joblib")], api=api)
    monkeypatch.delenv("WANDB_ENTITY")
    fetch.main(["--output", str(release_env / "model.joblib")], api=api)
    assert [name.split("/")[0] for name in api.requests] == [
        "test-entity",
        "laptop-entity",
    ]


def test_unit_fetch_stops_when_no_version_carries_the_alias(fetch, release_env):
    """No version carries the alias: LookupError, nothing written for docker build to copy."""
    with pytest.raises(LookupError, match="alias 'staging'"):
        fetch.main(["--alias", "staging"], api=FakeApi(alias="prod"))
    assert not (release_env / SETTINGS["paths"]["model"]).exists()
    assert not (release_env / "github_output.txt").exists()


class FakeService:
    """Replays answers per path, like a service that sleeps, wakes up or runs old code."""

    def __init__(self, health_answers, predict_answer=None):
        self.health_answers, self.predict_answer = list(health_answers), predict_answer
        self.calls = []

    def send(self, url, payload=None, timeout=60):
        self.calls.append(url.rsplit("/", 1)[-1])
        if not url.endswith("/health"):
            return self.predict_answer
        # The last answer repeats: a service stays as it ends up
        many = len(self.health_answers) > 1
        return self.health_answers.pop(0) if many else self.health_answers[0]


class FakeClock:
    """time.monotonic and time.sleep in one: sleeping moves the clock, so no test waits."""

    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def _quotes(payload=SAMPLE, model_version="trip_time_model:v1", minutes=12.5):
    """A /predict answer that quotes every booking of payload, in order."""
    predictions = [
        {"trip_id": booking["trip_id"], "predicted_duration_min": minutes}
        for booking in payload["bookings"]
    ]
    body = {"model_version": model_version, "predictions": predictions}
    return 200, body, {"x-correlation-id": "id-1"}


def _run(smoke, service, *extra):
    """Run the smoke test against a fake service with a fake clock; return the clock."""
    clock = FakeClock()
    arguments = ["--url", "https://ridequote.test/", "--interval", "5", *extra]
    smoke.run(arguments, send=service.send, sleep=clock.sleep, clock=clock.monotonic)
    return clock


def test_unit_smoke_test_waits_for_a_sleeping_service(smoke):
    """Refused connections and 503 are retried until /health answers 200 on the new commit."""
    service = FakeService(
        [
            (0, "connection refused", {}),
            (503, {"detail": "model not loaded"}, {}),
            (200, {**HEALTHY, "git_commit": "old0000"}, {}),
            (200, HEALTHY, {}),
        ],
        _quotes(),
    )
    clock = _run(smoke, service, "--expect-commit", "abc1234")
    assert service.calls == ["health"] * 4 + ["predict"]
    assert clock.now == 15


@pytest.mark.parametrize(
    ("health", "extra", "message"),
    [
        (HEALTHY, ["--expect-commit", "new9999"], "not healthy on commit new9999"),
        (
            HEALTHY,
            ["--expect-model-version", "trip_time_model:v0"],
            "serves trip_time_model:v1, expected trip_time_model:v0",
        ),
    ],
)
def test_unit_smoke_test_fails_on_the_wrong_release(smoke, health, extra, message):
    """Old code still live after the timeout, or the wrong model baked in: the release fails."""
    service = FakeService([(200, health, {})], _quotes())
    with pytest.raises(smoke.SmokeTestError, match=message):
        _run(smoke, service, "--timeout", "60", *extra)


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        ((422, {"detail": "bad zone"}, {}), "/predict answered 422"),
        (
            (200, {"model_version": "trip_time_model:v1", "predictions": []}, {}),
            "0 quotes for 3",
        ),
        (
            _quotes(minutes=0.0),
            "not a positive number of minutes",
        ),
        (
            _quotes(model_version="trip_time_model:v0"),
            "/predict used trip_time_model:v0 but /health reports trip_time_model:v1",
        ),
    ],
)
def test_unit_smoke_test_fails_on_bad_quotes(smoke, answer, message):
    """A healthy service must also quote: every booking, in order, a positive trip time."""
    service = FakeService([(200, HEALTHY, {})], answer)
    with pytest.raises(smoke.SmokeTestError, match=message):
        _run(smoke, service)


def test_unit_smoke_test_reports_failures_as_a_failed_step(smoke, monkeypatch):
    """Run from a workflow, a failed check exits non-zero with the reason, not a traceback."""

    def broken_run(argv=None):
        raise smoke.SmokeTestError("service down")

    monkeypatch.setattr(smoke, "run", broken_run)
    with pytest.raises(SystemExit, match="SMOKE TEST FAILED: service down"):
        smoke.main()
