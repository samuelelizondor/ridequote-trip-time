"""Booking contract: the inputs, checks and quote floor that every quote path derives from config.

Inputs: settings, the dict read from config.yaml (problem, features, cleaning, validation).
Outputs: the model's input columns, the validate_dataframe arguments and the regression floor.
Used by: main.py (training and batch quotes) and api.py (live quotes).
Why: one definition, so a booking quoted live and the same booking quoted in a batch pass the
same checks and reach the model with the same columns (no training-serving skew).
"""


def feature_columns(settings: dict) -> list[str]:
    """All model inputs, in group order: numeric, categorical, target-encoded."""
    groups = settings["features"]
    return groups["numeric"] + groups["categorical"] + groups["target_encoded"]


def validation_arguments(settings: dict, training: bool) -> dict:
    """Arguments for validate_dataframe; each column name and range comes from settings once.

    Inputs: settings; training, True for labelled trips (adds the target and its range).
    Outputs: keyword arguments for validate.validate_dataframe.
    Why: training, batch quotes and the API check data with exactly the same rules.
    """
    problem, cleaning = settings["problem"], settings["cleaning"]
    features = feature_columns(settings)
    target = problem["target_column"] if training else None
    allowed = [problem["id_column"], problem["time_column"]] + (
        [target] if training else []
    )
    zones = [cleaning["columns"]["pickup_zone"], cleaning["columns"]["dropoff_zone"]]
    return {
        "required_columns": features,
        "target_column": target,
        "non_negative_columns": settings["validation"]["non_negative_columns"],
        "valid_zone_range": settings["validation"]["valid_zone_range"],
        "target_range": (
            [cleaning["min_minutes"], cleaning["max_minutes"]] if training else None
        ),
        "allowed_columns": allowed + features,
        "zone_columns": zones,
        "numeric_columns": settings["features"]["numeric"] + zones,
    }


def prediction_floor(settings: dict) -> float | None:
    """Lowest regression quote: the shortest trip kept in training; None for classifiers."""
    if settings["problem"]["problem_type"] == "regression":
        return settings["cleaning"]["min_minutes"]
    return None
