"""Orchestrator: run the whole pipeline with one command, python -m src.main.

Inputs: config.yaml (read through src/config.py); .env (W&B key, entity, mode); raw trips,
zone table, bookings.
Outputs: data/processed/clean.csv, models/model.joblib, reports/predictions.csv; one W&B run
with metrics and gate results, and a registered model version when every gate is met.
Flow: load, clean, validate, split by time, train, check the validation gates and the test gate;
only if every gate is met: save the model, then clean, validate and quote the new bookings.
Why: one entry point; main.py only calls other modules and owns the order and the split.
"""

import logging
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

from src import (
    clean_data,
    config,
    evaluate,
    features,
    infer,
    load_data,
    tracking,
    train,
    utils,
    validate,
)
from src.logger import configure_logging

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

CONFIG_SECTIONS = (
    "paths",
    "problem",
    "split",
    "cleaning",
    "features",
    "recipe",
    "model",
    "validation",
    "business",
    "quality_gates",
    "test_gate",
    "output",
    "logging",
    "wandb",
)
# Every setting lives in config.yaml; the paths inside it are resolved at run time.
SETTINGS = config.load_config(config.CONFIG_PATH, required_sections=CONFIG_SECTIONS)


class ReleaseBlockedError(Exception):
    """A quality gate or the test gate is not met: the run stops before the model is saved."""


def _path(key: str) -> Path:
    """Resolve SETTINGS["paths"][key] against PROJECT_ROOT at run time (tests patch the root)."""
    return PROJECT_ROOT / SETTINGS["paths"][key]


def _feature_columns() -> list[str]:
    """All model inputs, in group order: numeric, categorical, target-encoded."""
    groups = SETTINGS["features"]
    return groups["numeric"] + groups["categorical"] + groups["target_encoded"]


def _validation_arguments(training: bool) -> dict:
    """Arguments for validate_dataframe; each column name and range comes from SETTINGS once."""
    problem, cleaning = SETTINGS["problem"], SETTINGS["cleaning"]
    feature_columns = _feature_columns()
    target = problem["target_column"] if training else None
    contract = [problem["id_column"], problem["time_column"]] + (
        [target] if training else []
    )
    zones = cleaning["columns"]
    return {
        "required_columns": feature_columns,
        "target_column": target,
        "non_negative_columns": SETTINGS["validation"]["non_negative_columns"],
        "valid_zone_range": SETTINGS["validation"]["valid_zone_range"],
        "target_range": (
            [cleaning["min_minutes"], cleaning["max_minutes"]] if training else None
        ),
        "allowed_columns": contract + feature_columns,
        "zone_columns": [zones["pickup_zone"], zones["dropoff_zone"]],
        "numeric_columns": SETTINGS["features"]["numeric"]
        + [zones["pickup_zone"], zones["dropoff_zone"]],
    }


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float,
    val_size: float,
    random_state: int,
    stratify: bool,
    shuffle: bool = True,
) -> tuple:
    """Split into train, validation and test; sizes are shares of the whole dataset.

    Inputs: X, y; test_size and val_size as shares of all rows; random_state; stratify
    (classification); shuffle=False keeps row order, so a time-sorted X gives a time split.
    Outputs: X_train, X_val, X_test, y_train, y_val, y_test.
    Why: split before anything is fitted; production always predicts the future.
    """
    logger.info(
        "Splitting %s rows: test %.0f%%, validation %.0f%%",
        len(X),
        test_size * 100,
        val_size * 100,
    )
    if not 0 < test_size < 1 or not 0 < val_size < 1 or test_size + val_size >= 1:
        raise ValueError(
            "test_size and val_size must be in (0, 1) and sum to less than 1"
        )
    if stratify and not shuffle:
        raise ValueError(
            "stratify needs shuffle=True; a time-ordered split cannot be stratified"
        )
    random_state = random_state if shuffle else None  # no randomness without shuffling
    x_rest, x_test, y_rest, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        shuffle=shuffle,
        stratify=y if stratify else None,
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_rest,
        y_rest,
        test_size=val_size / (1 - test_size),
        random_state=random_state,
        shuffle=shuffle,
        stratify=y_rest if stratify else None,
    )
    return x_train, x_val, x_test, y_train, y_val, y_test


def check_quality_gate(metrics: dict[str, float], gate: dict) -> str:
    """Compare one validation metric with its release gate.

    Inputs: metrics, {metric_key: value} from evaluate_model; gate, one SETTINGS["quality_gates"]
    entry with metric_key, comparison (">=", "<=" or "between") and threshold.
    Outputs: "met", "not met" or "not set" (threshold is None); ValueError if the metric is
    missing or the comparison is unknown.
    Why: the release rule lives in config.yaml; a missing threshold never counts as a pass.
    """
    key, comparison, threshold = (
        gate["metric_key"],
        gate["comparison"],
        gate["threshold"],
    )
    if key not in metrics:
        raise ValueError(f"Gate metric '{key}' not in the metrics: {sorted(metrics)}")
    if threshold is None:
        return "not set"
    value = metrics[key]
    if comparison == ">=":
        return "met" if value >= threshold else "not met"
    if comparison == "<=":
        return "met" if value <= threshold else "not met"
    if comparison == "between":
        low, high = threshold
        return "met" if low <= value <= high else "not met"
    raise ValueError(f"Unknown comparison '{comparison}'; use '>=', '<=' or 'between'")


def check_quality_gates(metrics: dict[str, float], gates: list[dict]) -> dict[str, str]:
    """Check every release gate against the validation metrics.

    Inputs: metrics, {metric_key: value} from evaluate_model; gates, SETTINGS["quality_gates"].
    Outputs: {metric_key: "met" | "not met" | "not set"}, one entry per gate.
    Why: main.py reports every gate by name, so a failed gate is never hidden.
    """
    return {gate["metric_key"]: check_quality_gate(metrics, gate) for gate in gates}


def _prepare_training_data(zone_table: pd.DataFrame) -> pd.DataFrame:
    """Load and clean the raw trips (training mode), validate them, save the processed data."""
    raw = load_data.load_raw_data(_path("raw_data"))
    cleaned = clean_data.clean_dataframe(
        raw,
        target_column=SETTINGS["problem"]["target_column"],
        zone_table=zone_table,
        rules=SETTINGS["cleaning"],
    )
    validate.validate_dataframe(cleaned, **_validation_arguments(training=True))
    utils.save_csv(cleaned, _path("processed_data"))
    return cleaned


def _split_by_time(cleaned: pd.DataFrame) -> tuple:
    """Sort trips by pickup time, separate inputs from the target, split before any fitting."""
    problem = SETTINGS["problem"]
    pickup = pd.to_datetime(
        cleaned[problem["time_column"]], format=SETTINGS["cleaning"]["datetime_format"]
    )
    ordered = cleaned.iloc[pickup.argsort(kind="stable").to_numpy()].reset_index(
        drop=True
    )
    return split_data(
        ordered[_feature_columns()],
        ordered[problem["target_column"]],
        stratify=problem["problem_type"] == "classification",
        **SETTINGS["split"],
    )


def _fit_model(x_train: pd.DataFrame, y_train: pd.Series):
    """Build the unfitted recipe and train the model on the training split only."""
    groups, seed = SETTINGS["features"], SETTINGS["split"]["random_state"]
    recipe = features.get_feature_preprocessor(
        groups["numeric"],
        groups["categorical"],
        groups["target_encoded"],
        random_state=seed,
        target_encoder_folds=SETTINGS["recipe"]["target_encoder_folds"],
    )
    return train.train_model(
        x_train,
        y_train,
        recipe,
        SETTINGS["problem"]["problem_type"],
        SETTINGS["model"],
        seed,
    )


def _check_release_gates(model, splits: tuple, wb_run=None) -> bool:
    """Log every gate, validation then test (met / NOT met, never hidden); True if all met."""
    _, x_val, x_test, _, y_val, y_test = splits
    problem_type, business = SETTINGS["problem"]["problem_type"], SETTINGS["business"]
    val_metrics = evaluate.evaluate_model(model, x_val, y_val, problem_type, **business)
    status = check_quality_gates(val_metrics, SETTINGS["quality_gates"])
    tracking.log_metrics(wb_run, val_metrics, "val")
    tracking.log_metrics(
        wb_run, {key: result == "met" for key, result in status.items()}, "gates"
    )
    for key, result in status.items():
        logger.log(
            logging.INFO if result == "met" else logging.WARNING,
            "Gate %s: %.3f -> %s",
            key,
            val_metrics[key],
            result.upper(),
        )
    all_met = all(result == "met" for result in status.values())
    logger.log(
        logging.INFO if all_met else logging.WARNING,
        "Validation gates: %s",
        "all met" if all_met else "NOT met",
    )
    test_met = _check_test_gate(model, x_test, y_test, val_metrics["mae"], wb_run)
    return all_met and test_met


def _check_test_gate(
    model, x_test: pd.DataFrame, y_test: pd.Series, val_mae: float, wb_run=None
) -> bool:
    """Test gate: test mae must stay within the agreed ratio of validation mae; True if met."""
    problem_type, business = SETTINGS["problem"]["problem_type"], SETTINGS["business"]
    test_metrics = evaluate.evaluate_model(
        model, x_test, y_test, problem_type, **business
    )
    ratio = test_metrics["mae"] / val_mae
    limit = SETTINGS["test_gate"]["max_test_to_val_mae"]
    met = ratio <= limit
    tracking.log_metrics(wb_run, test_metrics, "test")
    tracking.log_metrics(wb_run, {"test_to_val_mae": ratio, "test": met}, "gates")
    logger.log(
        logging.INFO if met else logging.WARNING,
        "Test gate: %s (test/validation mae %.2f, limit %s)",
        "met" if met else "NOT met",
        ratio,
        limit,
    )
    return met


def _quote_bookings(model, zone_table: pd.DataFrame) -> pd.DataFrame:
    """Clean, validate and quote the new bookings; save them with the trip ID first."""
    problem, output = SETTINGS["problem"], SETTINGS["output"]
    bookings = load_data.load_raw_data(_path("inference_data"))
    cleaned = clean_data.clean_dataframe(
        bookings, zone_table=zone_table, rules=SETTINGS["cleaning"]
    )
    validate.validate_dataframe(cleaned, **_validation_arguments(training=False))
    regression = problem["problem_type"] == "regression"
    floor = SETTINGS["cleaning"]["min_minutes"] if regression else None
    scored = infer.run_inference(
        model, cleaned[_feature_columns()], min_prediction=floor
    )
    quotes = cleaned[[problem["id_column"]] + output["context_columns"]].copy()
    quotes[output["prediction_column"]] = scored["prediction"].round(output["decimals"])
    utils.save_csv(quotes, _path("predictions"))
    return quotes


def run(wb_run=None, lineage: dict | None = None) -> None:
    """Run every pipeline step in order, from raw trips to quoted bookings.

    Inputs: wb_run, the W&B run or None (tracking off); lineage, the Git commit and raw-data md5
    stored on the model version; paths and settings come from SETTINGS (config.yaml).
    Outputs: None; saves the processed data, the model and the predictions to SETTINGS["paths"]
    and registers the model in W&B; raises ReleaseBlockedError, before the model is saved or
    registered, if any gate is not met.
    Why: one place owns the order, and a model that fails a gate never reaches models/ or a quote.
    """
    logger.info("RideQuote pipeline: start")
    zone_table = utils.load_csv(_path("zone_table"))
    cleaned = _prepare_training_data(zone_table)
    splits = _split_by_time(cleaned)
    model = _fit_model(splits[0], splits[3])
    if not _check_release_gates(model, splits, wb_run):
        raise ReleaseBlockedError(
            "a quality gate is not met; no model saved, no bookings quoted"
        )
    logger.info("Release approved: every gate met")
    utils.save_model(model, _path("model"))
    tracking.log_model(
        wb_run, _path("model"), SETTINGS["wandb"]["model_name"], lineage or {}
    )
    _quote_bookings(model, zone_table)
    for key in ("processed_data", "model", "predictions"):
        logger.info("Saved %s: %s", key, _path(key))


def main() -> None:
    """Entry point for python -m src.main: load .env, set up logging and W&B, run the pipeline.

    Inputs: none; reads config.yaml through SETTINGS and secrets from .env (shell values win).
    Outputs: None; exits with code 1 after logging "Release blocked" (a gate not met) or
    "Pipeline stopped" (TypeError, ValueError, OSError or KeyError); the W&B run is closed
    either way, as failed when the exit code is 1.
    Why: a failed gate or bad data stops the run with one logged error and an exit code that
    dvc repro and CI can check, and W&B keeps a record of every run, blocked ones included.
    """
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    log_settings = SETTINGS["logging"]
    configure_logging(log_settings["level"], log_settings["format"], _path("log_file"))
    logger.info("Using config %s", config.CONFIG_PATH)
    lineage = {
        "git_commit": tracking.git_commit(PROJECT_ROOT),
        "raw_data_md5": tracking.dvc_md5(_path("raw_data")),
    }
    wb_run, exit_code = None, 1
    try:
        wb_run = tracking.start_run(SETTINGS, lineage)
        run(wb_run, lineage)
        exit_code = 0
    except ReleaseBlockedError as exc:
        logger.error("Release blocked: %s", exc)
        raise SystemExit(1) from exc
    except (TypeError, ValueError, OSError, KeyError) as exc:
        logger.exception("Pipeline stopped: %s", exc)
        raise SystemExit(1) from exc
    finally:
        tracking.finish_run(wb_run, exit_code)


if __name__ == "__main__":
    main()
