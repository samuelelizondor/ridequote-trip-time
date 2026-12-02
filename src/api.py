"""Prediction API: quote trip times for bookings over HTTP (FastAPI, Pydantic contract).

Inputs: POST /predict with a list of bookings (booking-time fields only); config.yaml; the zone
table; the model from models/model.joblib (MODEL_SOURCE=local, the default and the release image)
or from W&B by alias (MODEL_SOURCE=wandb, WANDB_MODEL_ALIAS, default prod).
Outputs: one predicted_duration_min per booking, in request order, with the model version;
GET /health says whether a model is loaded, which version, and the code's Git commit; every
quote is kept in memory and sent to W&B in batches of api.log_batch_size (src/tracking.py).
Why: no ML logic here. Every booking takes the batch path (clean_dataframe, validate_dataframe,
run_inference) with the model main.py trained, so live and batch quotes cannot drift apart.
Run: uvicorn src.api:app --reload, then open http://127.0.0.1:8000/docs (the only UI).
"""

import logging
import os
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from src import config, contract, registry, tracking, utils
from src.clean_data import clean_dataframe
from src.infer import run_inference
from src.logger import configure_logging
from src.validate import validate_dataframe

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

API_SECTIONS = (
    "paths",
    "problem",
    "cleaning",
    "features",
    "validation",
    "output",
    "logging",
    "wandb",
    "api",
)
SETTINGS = config.load_config(config.CONFIG_PATH, required_sections=API_SECTIONS)

EXAMPLE_BOOKING = {
    "trip_id": "2024-02-0000001",
    "tpep_pickup_datetime": "2024-02-24 07:34:17",
    "passenger_count": 1.0,
    "PULocationID": 141,
    "DOLocationID": 162,
}


class Booking(BaseModel):
    """One booking, with only what is known when the rider books.

    Field names match the bookings CSV, so the API and the batch pipeline read the same columns.
    strict: no silent conversions ("141" is not a zone); extra="forbid": any other field, such as
    a fare or a meter distance known only after the trip, is refused with 422.
    """

    model_config = ConfigDict(
        extra="forbid", strict=True, json_schema_extra={"examples": [EXAMPLE_BOOKING]}
    )

    trip_id: str = Field(
        min_length=1, description="The caller's booking ID, echoed back"
    )
    tpep_pickup_datetime: str = Field(
        description="Requested pickup time, YYYY-MM-DD HH:MM:SS"
    )
    passenger_count: float | None = Field(description="Riders; null when unknown")
    PULocationID: int = Field(description="Pickup zone ID (NYC TLC taxi zones)")
    DOLocationID: int = Field(description="Drop-off zone ID (NYC TLC taxi zones)")


class PredictRequest(BaseModel):
    """A batch of bookings; one quote comes back per booking, in the same order."""

    model_config = ConfigDict(extra="forbid", strict=True)

    bookings: list[Booking] = Field(
        min_length=1, max_length=SETTINGS["api"]["max_bookings_per_request"]
    )


class Quote(BaseModel):
    """One quoted booking: the caller's ID and the predicted trip time in minutes."""

    trip_id: str
    predicted_duration_min: float


class PredictResponse(BaseModel):
    """The quotes plus the concrete model version that produced them (audit and rollback)."""

    model_version: str
    predictions: list[Quote]


class HealthResponse(BaseModel):
    """Is a model loaded, which version, and which commit the running code was built from."""

    status: str
    model_loaded: bool
    model_version: str
    git_commit: str


def git_commit() -> str:
    """The commit the running code came from: baked into the image, set by Render, or "local"."""
    return os.getenv("GIT_COMMIT") or os.getenv("RENDER_GIT_COMMIT") or "local"


def _load_model() -> tuple:
    """Load the model once at startup, from the image's file or from W&B by alias.

    Inputs: MODEL_SOURCE (local by default, or wandb); MODEL_VERSION (set in the release image);
    WANDB_MODEL_ALIAS (default prod).
    Outputs: (model, model_version); ValueError for an unknown MODEL_SOURCE.
    Why: the release image always serves its baked file; wandb lets a laptop serve prod directly.
    """
    source = os.getenv("MODEL_SOURCE", "local").strip().lower()
    if source == registry.SOURCE_NAME:
        alias = os.getenv("WANDB_MODEL_ALIAS") or "prod"
        with tempfile.TemporaryDirectory() as folder:
            model_path = Path(folder) / Path(SETTINGS["paths"]["model"]).name
            version = registry.download_by_alias(SETTINGS, alias, model_path)
            return utils.load_model(model_path), version
    if source != "local":
        raise ValueError(f"MODEL_SOURCE must be local or wandb, got {source!r}")
    model = utils.load_model(PROJECT_ROOT / SETTINGS["paths"]["model"])
    return model, os.getenv("MODEL_VERSION") or "local"


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Startup: read .env, log to the terminal, load the zone table and the model once.
    Shutdown: send the prediction logs still waiting in memory.

    A failed load keeps the API up without a model, so /health can answer 503 with the reason
    instead of the container crashing silently.
    """
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    log_settings = SETTINGS["logging"]
    configure_logging(log_settings["level"], log_settings["format"])
    state = application.state
    state.model, state.zone_table, state.model_version = None, None, "not loaded"
    state.prediction_logs, state.log_lock = [], threading.Lock()
    try:
        state.zone_table = utils.load_csv(
            PROJECT_ROOT / SETTINGS["paths"]["zone_table"]
        )
        state.model, state.model_version = _load_model()
        logger.info(
            "API ready: serving %s, commit %s", state.model_version, git_commit()
        )
    except (OSError, ValueError, LookupError) as exc:
        state.model = None
        logger.error("API started without a model: %s", exc)
    yield
    waiting = _take_logs(state, force=True)
    if waiting:
        tracking.log_prediction_batch(SETTINGS, waiting, _serving_labels(state))


app = FastAPI(
    title="RideQuote trip-time API",
    description="Quotes the trip time, in minutes, for NYC yellow-taxi bookings.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """One log line per request (path, status, milliseconds, model) with a correlation ID.

    The same ID goes back in the X-Correlation-ID header, so a caller's complaint can be matched
    to its log line.
    """
    correlation_id = str(uuid.uuid4())
    request.state.correlation_id = correlation_id
    started = time.perf_counter()
    response = await call_next(request)
    logger.info(
        "%s %s -> %s in %.1f ms | model %s | id %s",
        request.method,
        request.url.path,
        response.status_code,
        (time.perf_counter() - started) * 1000,
        getattr(request.app.state, "model_version", "not loaded"),
        correlation_id,
    )
    response.headers["X-Correlation-ID"] = correlation_id
    return response


@app.get("/")
def root() -> dict[str, str]:
    """Point visitors to the interactive documentation."""
    return {
        "message": "RideQuote trip-time API: open /docs to try it (GET /health, POST /predict)"
    }


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """200 with the model version and commit when a model is loaded; 503 otherwise.

    Used by the Docker health check, Render and the release smoke test.
    """
    state = request.app.state
    loaded = state.model is not None
    body = HealthResponse(
        status="ok" if loaded else "model not loaded",
        model_loaded=loaded,
        model_version=state.model_version,
        git_commit=git_commit(),
    )
    if not loaded:
        raise HTTPException(status_code=503, detail=body.model_dump())
    return body


def _quote(bookings: list[Booking], model, zone_table: pd.DataFrame) -> list[Quote]:
    """Clean, validate and score the bookings exactly as main.py quotes a bookings CSV."""
    frame = pd.DataFrame([booking.model_dump() for booking in bookings])
    # A CSV of empty passenger counts reads as NaN floats; JSON nulls must match that type
    frame = frame.astype({"passenger_count": "float64"})
    cleaned = clean_dataframe(frame, zone_table=zone_table, rules=SETTINGS["cleaning"])
    validate_dataframe(
        cleaned, **contract.validation_arguments(SETTINGS, training=False)
    )
    scored = run_inference(
        model,
        cleaned[contract.feature_columns(SETTINGS)],
        min_prediction=contract.prediction_floor(SETTINGS),
    )
    minutes = scored["prediction"].round(SETTINGS["output"]["decimals"])
    trip_ids = cleaned[SETTINGS["problem"]["id_column"]]
    return [
        Quote(trip_id=trip_id, predicted_duration_min=float(value))
        for trip_id, value in zip(trip_ids, minutes)
    ]


def _serving_labels(state) -> dict[str, str]:
    """The model version and Git commit this API runs, stored with each prediction-log batch."""
    return {"model_version": state.model_version, "git_commit": git_commit()}


def _take_logs(state, force: bool = False) -> list[dict]:
    """Empty the buffer and return its rows once it holds api.log_batch_size rows.

    force (shutdown) returns whatever is waiting. The lock keeps two requests answered at the
    same time from sending, or losing, the same rows.
    """
    with state.log_lock:
        waiting = state.prediction_logs
        if not waiting:
            return []
        if len(waiting) < SETTINGS["api"]["log_batch_size"] and not force:
            return []
        state.prediction_logs = []
    return waiting


def _keep_logs(
    request: Request, bookings: list[Booking], quotes: list[Quote], latency_ms: float
) -> list[dict]:
    """Add one row per quoted booking to the buffer; return a full batch to send, or []."""
    state = request.app.state
    logged_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = [
        {
            "logged_at": logged_at,
            "correlation_id": request.state.correlation_id,
            "model_version": state.model_version,
            **booking.model_dump(),
            "predicted_duration_min": quote.predicted_duration_min,
            "latency_ms": round(latency_ms, 1),
        }
        for booking, quote in zip(bookings, quotes)
    ]
    with state.log_lock:
        state.prediction_logs.extend(rows)
    return _take_logs(state)


@app.post("/predict", response_model=PredictResponse)
def predict(
    body: PredictRequest, request: Request, background_tasks: BackgroundTasks
) -> PredictResponse:
    """Quote every booking; 422 for bookings the data checks refuse, 503 without a model.

    Pydantic answers 422 before this runs when the contract is broken (extra, missing or
    mistyped fields); validate.py answers 422 for values out of range, such as an unknown zone.
    Quotes are logged; a full batch is sent to W&B after the response, so callers never wait.
    """
    state = request.app.state
    if state.model is None:
        raise HTTPException(
            status_code=503, detail="No model loaded; see /health and the startup log"
        )
    started = time.perf_counter()
    try:
        quotes = _quote(body.bookings, state.model, state.zone_table)
    except (TypeError, ValueError) as exc:
        logger.warning("Refused %s booking(s): %s", len(body.bookings), exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    latency_ms = (time.perf_counter() - started) * 1000
    batch = _keep_logs(request, body.bookings, quotes, latency_ms)
    if batch:
        background_tasks.add_task(
            tracking.log_prediction_batch, SETTINGS, batch, _serving_labels(state)
        )
    return PredictResponse(model_version=state.model_version, predictions=quotes)
