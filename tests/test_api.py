"""Tests for src/api.py: the booking contract, /health, /predict and where the model comes from.

The real pipeline runs once on tiny data (tests/test_main.py helpers) and the API serves the model
it saved, so a live quote can be compared with the batch quote of the same booking. TestClient
runs the API's startup; W&B is replaced by a fake download, so no test needs the network.
"""

import importlib.util
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src import api
from src import main as pipeline
from tests.test_main import _loosen_gates, _write_inputs

SAMPLE_REQUEST = Path(api.PROJECT_ROOT) / "scripts" / "sample_request.json"
VALID_BOOKING = {
    "trip_id": "2024-02-0000001",
    "tpep_pickup_datetime": "2024-02-24 07:34:17",
    "passenger_count": 1.0,
    "PULocationID": 79,
    "DOLocationID": 119,
}


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    """Run python -m src.main once on tiny data (gates loosened); return its root and bookings."""
    root = tmp_path_factory.mktemp("served")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("WANDB_MODE", "disabled")
        bookings = _write_inputs(root)
        patch.setattr(pipeline, "PROJECT_ROOT", root)
        _loosen_gates(patch)
        pipeline.main()
    return root, bookings


@pytest.fixture
def start_api(monkeypatch):
    """Start the API (its startup runs) on a project folder; no .env, image or W&B settings."""
    for name in ("MODEL_SOURCE", "MODEL_VERSION", "WANDB_MODEL_ALIAS", "GIT_COMMIT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("RENDER_GIT_COMMIT", raising=False)

    def start(root: Path, **client_options) -> TestClient:
        monkeypatch.setattr(api, "PROJECT_ROOT", root)
        return TestClient(api.app, **client_options)

    return start


@pytest.fixture
def sent_batches(monkeypatch):
    """Record each prediction-log batch the API hands to tracking, instead of sending it to W&B."""
    batches = []

    def record(settings, rows, serving):
        batches.append((rows, serving))
        return True

    monkeypatch.setattr(api.tracking, "log_prediction_batch", record)
    return batches


@pytest.fixture
def client(served, start_api):
    """An API serving the model the tiny pipeline run saved."""
    with start_api(served[0]) as test_client:
        yield test_client


def _body(bookings: pd.DataFrame) -> dict:
    """The /predict request for these bookings, as a client would send it."""
    return {"bookings": json.loads(bookings.to_json(orient="records"))}


def test_unit_booking_contract_is_strict():
    """Only booking-time fields with exact types; extra, missing or mistyped fields are refused."""
    assert api.Booking(**VALID_BOOKING).PULocationID == 79
    assert (
        api.Booking(**{**VALID_BOOKING, "passenger_count": None}).passenger_count
        is None
    )
    refused = [
        {**VALID_BOOKING, "fare_amount": 12.5},
        {key: value for key, value in VALID_BOOKING.items() if key != "trip_id"},
        {
            key: value
            for key, value in VALID_BOOKING.items()
            if key != "passenger_count"
        },
        {**VALID_BOOKING, "PULocationID": "79"},
        {**VALID_BOOKING, "trip_id": 1},
    ]
    for booking in refused:
        with pytest.raises(ValidationError):
            api.Booking(**booking)


def test_unit_api_adds_no_ml_logic():
    """api.py never fits; it scores through run_inference(), like the batch pipeline."""
    source = Path(api.__file__).read_text(encoding="utf-8")
    assert ".fit(" not in source
    assert "run_inference(" in source


def test_integration_live_quotes_match_the_batch_quotes(client, served):
    """The same bookings, quoted live and by python -m src.main, get the same minutes, in order."""
    root, bookings = served
    batch = pd.read_csv(root / pipeline.SETTINGS["paths"]["predictions"])
    prediction_column = pipeline.SETTINGS["output"]["prediction_column"]

    response = client.post("/predict", json=_body(bookings))

    assert response.status_code == 200
    quotes = response.json()["predictions"]
    assert [quote["trip_id"] for quote in quotes] == list(batch["trip_id"])
    live = [quote[prediction_column] for quote in quotes]
    assert live == pytest.approx(list(batch[prediction_column]))


def test_integration_sample_request_gets_one_quote_per_booking(client):
    """scripts/sample_request.json (the grader's request): 200, one floored quote per booking."""
    sample = json.loads(SAMPLE_REQUEST.read_text(encoding="utf-8"))

    response = client.post("/predict", json=sample)

    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == "local"
    assert [quote["trip_id"] for quote in body["predictions"]] == [
        booking["trip_id"] for booking in sample["bookings"]
    ]
    floor = pipeline.SETTINGS["cleaning"]["min_minutes"]
    assert all(
        quote["predicted_duration_min"] >= floor for quote in body["predictions"]
    )


def test_integration_unknown_passenger_counts_are_still_quoted(client):
    """passenger_count null on every booking (unknown at booking): still numeric, still quoted."""
    bookings = [
        {**VALID_BOOKING, "passenger_count": None, "trip_id": f"t{i}"} for i in range(2)
    ]

    response = client.post("/predict", json={"bookings": bookings})

    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 2


@pytest.mark.parametrize(
    "bookings, extra",
    [
        ([{**VALID_BOOKING, "fare_amount": 12.5}], {}),
        ([{k: v for k, v in VALID_BOOKING.items() if k != "DOLocationID"}], {}),
        ([{**VALID_BOOKING, "PULocationID": "seventy-nine"}], {}),
        ([], {}),
        ([VALID_BOOKING], {"debug": True}),
        ([{**VALID_BOOKING, "PULocationID": 999}], {}),
        ([{**VALID_BOOKING, "tpep_pickup_datetime": "24/02/2024 07:34"}], {}),
        ([{**VALID_BOOKING, "passenger_count": -1.0}], {}),
    ],
    ids=[
        "extra-field",
        "missing-field",
        "wrong-type",
        "no-bookings",
        "extra-top-level-key",
        "zone-out-of-range",
        "unreadable-pickup-time",
        "negative-passengers",
    ],
)
def test_integration_invalid_bookings_get_422(client, bookings, extra):
    """The contract (Pydantic) and the data checks (validate.py) both answer 422, never a quote."""
    response = client.post("/predict", json={"bookings": bookings, **extra})

    assert response.status_code == 422
    assert "predictions" not in response.json()


def test_integration_health_reports_the_model_version_and_commit(
    served, start_api, monkeypatch
):
    """/health: 200 with the version baked into the image and the release commit."""
    monkeypatch.setenv("MODEL_VERSION", "trip_time_model:v3")
    monkeypatch.setenv("RENDER_GIT_COMMIT", "render-commit")
    with start_api(served[0]) as client:
        render = client.get("/health").json()
        monkeypatch.setenv("GIT_COMMIT", "image-commit")
        image = client.get("/health")
        quote = client.post("/predict", json={"bookings": [VALID_BOOKING]}).json()

    assert render["git_commit"] == "render-commit"
    assert image.status_code == 200
    assert image.json() == {
        "status": "ok",
        "model_loaded": True,
        "model_version": "trip_time_model:v3",
        "git_commit": "image-commit",
    }
    assert quote["model_version"] == "trip_time_model:v3"


def test_integration_no_model_answers_503(tmp_path, start_api):
    """Nothing to load: the API still starts, /health and /predict answer 503 with the reason."""
    with start_api(tmp_path) as client:
        health = client.get("/health")
        predict = client.post("/predict", json={"bookings": [VALID_BOOKING]})

    assert health.status_code == 503
    assert health.json()["detail"]["model_loaded"] is False
    assert predict.status_code == 503


def test_integration_unknown_model_source_answers_503(served, start_api, monkeypatch):
    """A typo in MODEL_SOURCE loads nothing rather than guessing."""
    monkeypatch.setenv("MODEL_SOURCE", "s3")
    with start_api(served[0]) as client:
        assert client.get("/health").status_code == 503


def test_integration_unexpected_errors_answer_500(served, start_api, monkeypatch):
    """A bug while scoring is a 500, not a 422 that blames the caller."""

    def broken(*args, **kwargs):
        raise RuntimeError("bug in scoring")

    monkeypatch.setattr(api, "run_inference", broken)
    with start_api(served[0], raise_server_exceptions=False) as client:
        response = client.post("/predict", json={"bookings": [VALID_BOOKING]})

    assert response.status_code == 500


def test_integration_registry_source_serves_the_aliased_version(
    served, start_api, monkeypatch
):
    """MODEL_SOURCE=wandb: the model comes from the alias (prod unless set), with its version."""
    root = served[0]
    aliases = []

    def fake_download(settings, alias, output, api=None):
        aliases.append(alias)
        shutil.copyfile(root / settings["paths"]["model"], output)
        return f"{settings['wandb']['model_name']}:v0"

    monkeypatch.setenv("MODEL_SOURCE", "WandB")
    monkeypatch.setattr(api.registry, "download_by_alias", fake_download)
    with start_api(root) as client:
        health = client.get("/health").json()
    monkeypatch.setenv("WANDB_MODEL_ALIAS", "candidate")
    with start_api(root) as client:
        client.get("/health")

    assert health["model_version"] == "trip_time_model:v0"
    assert aliases == ["prod", "candidate"]


def test_integration_every_answer_carries_a_correlation_id(client):
    """Each response has its own X-Correlation-ID, matching the request's log line."""
    first = client.get("/")
    second = client.get("/")

    assert first.status_code == 200 and "/docs" in first.json()["message"]
    assert first.headers["X-Correlation-ID"] != second.headers["X-Correlation-ID"]


def test_integration_predictions_are_logged_in_batches(
    served, start_api, sent_batches, monkeypatch
):
    """Rows wait in memory until api.log_batch_size is reached; then the whole buffer goes."""
    monkeypatch.setitem(api.SETTINGS["api"], "log_batch_size", 3)
    monkeypatch.setenv("MODEL_VERSION", "trip_time_model:v0")
    monkeypatch.setenv("GIT_COMMIT", "release-commit")
    first = [{**VALID_BOOKING, "trip_id": f"t{i}"} for i in range(2)]
    second = [
        {**VALID_BOOKING, "trip_id": f"t{i}", "passenger_count": None} for i in (2, 3)
    ]

    with start_api(served[0]) as client:
        answer = client.post("/predict", json={"bookings": first})
        waiting = len(sent_batches)
        client.post("/predict", json={"bookings": second})
        sent_while_serving = len(sent_batches)

    assert waiting == 0
    assert sent_while_serving == len(sent_batches) == 1
    rows, serving = sent_batches[0]
    assert [row["trip_id"] for row in rows] == ["t0", "t1", "t2", "t3"]
    assert serving == {
        "model_version": "trip_time_model:v0",
        "git_commit": "release-commit",
    }
    first_row, quote = rows[0], answer.json()["predictions"][0]
    assert first_row["predicted_duration_min"] == quote["predicted_duration_min"]
    assert first_row["correlation_id"] == answer.headers["X-Correlation-ID"]
    assert first_row["model_version"] == "trip_time_model:v0"
    assert {key: first_row[key] for key in VALID_BOOKING} == first[0]
    assert rows[2]["passenger_count"] is None
    assert first_row["latency_ms"] >= 0 and first_row["logged_at"].endswith("+00:00")


def test_integration_shutdown_sends_the_waiting_logs(served, start_api, sent_batches):
    """Fewer rows than the batch size are not lost: stopping the API sends them."""
    with start_api(served[0]) as client:
        client.post("/predict", json={"bookings": [VALID_BOOKING]})
        waiting = len(sent_batches)

    assert waiting == 0
    assert len(sent_batches) == 1 and len(sent_batches[0][0]) == 1


def test_integration_refused_bookings_are_not_logged(served, start_api, sent_batches):
    """A 422 answer quotes nothing, so it logs nothing, not even at shutdown."""
    unknown_zone = {**VALID_BOOKING, "PULocationID": 999}
    with start_api(served[0]) as client:
        client.post("/predict", json={"bookings": [unknown_zone]})
        client.post(
            "/predict", json={"bookings": [{**VALID_BOOKING, "fare_amount": 9.5}]}
        )

    assert sent_batches == []


def test_integration_monitoring_request_fills_exactly_one_log_batch(
    served, start_api, sent_batches
):
    """scripts/monitoring_request.json (the live demo): one request, one full batch sent to W&B.

    Its correlation ID is on every row, so the response header, the W&B table and the server log
    line can be matched.
    """
    request = SAMPLE_REQUEST.with_name("monitoring_request.json")
    monitoring = json.loads(request.read_text(encoding="utf-8"))
    bookings = monitoring["bookings"]
    assert len(bookings) == api.SETTINGS["api"]["log_batch_size"]
    assert len({booking["trip_id"] for booking in bookings}) == len(bookings)

    with start_api(served[0]) as client:
        response = client.post("/predict", json=monitoring)
        sent_while_serving = len(sent_batches)

    assert response.status_code == 200
    assert sent_while_serving == len(sent_batches) == 1
    rows, _ = sent_batches[0]
    assert [row["trip_id"] for row in rows] == [b["trip_id"] for b in bookings]
    correlation_id = response.headers["X-Correlation-ID"]
    assert {row["correlation_id"] for row in rows} == {correlation_id}


def test_integration_smoke_test_script_passes_against_the_api(client, capsys):
    """scripts/smoke_test.py, the release check, passes against the real API: health, quotes."""
    script = SAMPLE_REQUEST.with_name("smoke_test.py")
    spec = importlib.util.spec_from_file_location("smoke_test", script)
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)

    def send(url, payload=None, timeout=60):
        path = "/" + url.rsplit("/", 1)[-1]
        response = client.post(path, json=payload) if payload else client.get(path)
        return response.status_code, response.json(), dict(response.headers)

    smoke.run(
        ["--url", "http://testserver", "--expect-model-version", "local"], send=send
    )
    output = capsys.readouterr().out
    assert "SMOKE TEST PASSED" in output and "3 quotes" in output
    assert "correlation id" in output
