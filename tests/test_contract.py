"""Tests for src/contract.py: the inputs, checks and quote floor that main.py and api.py share.

Unit tests use small settings dicts; the integration test reads the real config.yaml.
"""

from src import contract
from src.config import CONFIG_PATH, load_config


def _make_settings(problem_type: str = "regression") -> dict:
    """Settings shaped like config.yaml, cut down to what contract.py reads."""
    return {
        "problem": {
            "problem_type": problem_type,
            "target_column": "duration_min",
            "id_column": "trip_id",
            "time_column": "pickup_time",
        },
        "features": {
            "numeric": ["km"],
            "categorical": ["borough"],
            "target_encoded": ["pickup_zone"],
        },
        "cleaning": {
            "columns": {"pickup_zone": "pu", "dropoff_zone": "do"},
            "min_minutes": 1.0,
            "max_minutes": 180.0,
        },
        "validation": {"non_negative_columns": ["km"], "valid_zone_range": [1, 265]},
    }


def test_unit_feature_columns_keep_group_order():
    """Numeric, then categorical, then target-encoded: the order the model was trained on."""
    assert contract.feature_columns(_make_settings()) == [
        "km",
        "borough",
        "pickup_zone",
    ]


def test_unit_validation_arguments_differ_only_by_the_target():
    """Training adds the target and its range; inference allows no target column."""
    settings = _make_settings()
    training = contract.validation_arguments(settings, training=True)
    inference = contract.validation_arguments(settings, training=False)

    assert training["target_column"] == "duration_min"
    assert training["target_range"] == [1.0, 180.0]
    assert "duration_min" in training["allowed_columns"]
    assert inference["target_column"] is None and inference["target_range"] is None
    assert inference["allowed_columns"] == [
        "trip_id",
        "pickup_time",
        "km",
        "borough",
        "pickup_zone",
    ]
    assert inference["zone_columns"] == ["pu", "do"]
    assert inference["numeric_columns"] == ["km", "pu", "do"]
    for key in ("required_columns", "non_negative_columns", "valid_zone_range"):
        assert training[key] == inference[key]


def test_unit_prediction_floor_applies_to_regression_only():
    """Regression quotes are floored at the shortest trip kept in training; classifiers are not."""
    assert contract.prediction_floor(_make_settings("regression")) == 1.0
    assert contract.prediction_floor(_make_settings("classification")) is None


def test_integration_contract_reads_the_real_config():
    """config.yaml feeds every helper: 16 inputs, both zone columns checked, a 1-minute floor."""
    settings = load_config(CONFIG_PATH)
    arguments = contract.validation_arguments(settings, training=False)

    assert len(contract.feature_columns(settings)) == 16
    assert arguments["zone_columns"] == ["PULocationID", "DOLocationID"]
    assert contract.prediction_floor(settings) == settings["cleaning"]["min_minutes"]
