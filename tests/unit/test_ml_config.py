"""Unit tests for financial machine learning configuration."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from quantscope.ml.config import MLConfig


def test_default_configuration():
    config = MLConfig()

    assert config.forecast_horizon == 21
    assert config.periods_per_year == 252
    assert config.feature_windows == (5, 10, 21, 63)
    assert config.train_fraction == 0.60
    assert config.validation_fraction == 0.20
    assert config.test_fraction == pytest.approx(0.20)
    assert config.min_train_samples == 126
    assert config.min_evaluation_samples == 30
    assert config.ewma_decay == 0.94
    assert config.random_seed == 42
    assert config.price_field == "adjusted_close"


def test_derived_observation_requirements():
    config = MLConfig()

    assert config.maximum_feature_window == 63
    assert config.minimum_feature_observations == 64
    assert config.minimum_supervised_observations == 85


def test_custom_configuration():
    config = MLConfig(
        forecast_horizon=5,
        feature_windows=(2, 5, 10),
        train_fraction=0.70,
        validation_fraction=0.15,
        price_field="close",
    )

    assert config.maximum_feature_window == 10
    assert config.minimum_feature_observations == 11
    assert config.minimum_supervised_observations == 16
    assert config.test_fraction == pytest.approx(0.15)


def test_immutable_configuration():
    config = MLConfig()

    with pytest.raises(FrozenInstanceError):
        config.forecast_horizon = 5


def test_configuration_replacement():
    original = MLConfig()

    updated = replace(
        original,
        forecast_horizon=5,
    )

    assert original.forecast_horizon == 21
    assert updated.forecast_horizon == 5


def test_numpy_integer_configuration():
    config = MLConfig(
        forecast_horizon=np.int64(5),
        periods_per_year=np.int64(252),
        feature_windows=(np.int64(5), np.int64(10)),
        random_seed=np.int64(42),
    )

    assert type(config.forecast_horizon) is int
    assert type(config.periods_per_year) is int
    assert type(config.feature_windows[0]) is int
    assert type(config.random_seed) is int


@pytest.mark.parametrize(
    "field, value",
    [
        ("forecast_horizon", 0),
        ("forecast_horizon", -5),
        ("forecast_horizon", 253),
        ("forecast_horizon", 1.5),
        ("forecast_horizon", True),
        ("forecast_horizon", None),
        ("forecast_horizon", "21"),
        ("periods_per_year", 0),
        ("periods_per_year", 1_000_001),
        ("periods_per_year", False),
        ("periods_per_year", 252.5),
        ("feature_windows", []),
        ("feature_windows", [5, 10]),
        ("feature_windows", ()),
        ("feature_windows", (1, 5)),
        ("feature_windows", (5, 253)),
        ("feature_windows", (5, 5)),
        ("feature_windows", (10, 5)),
        ("feature_windows", (False, 5)),
        ("feature_windows", tuple(range(2, 13))),
        ("train_fraction", 0.0),
        ("train_fraction", 1.0),
        ("train_fraction", -0.5),
        ("train_fraction", True),
        ("train_fraction", np.nan),
        ("train_fraction", np.inf),
        ("train_fraction", "0.60"),
        ("validation_fraction", 0.0),
        ("validation_fraction", 1.0),
        ("validation_fraction", 0.50),
        ("validation_fraction", False),
        ("min_train_samples", 1),
        ("min_train_samples", 50_001),
        ("min_train_samples", 10.5),
        ("min_evaluation_samples", 0),
        ("min_evaluation_samples", True),
        ("min_evaluation_samples", 50_001),
        ("ewma_decay", 0.0),
        ("ewma_decay", 1.0),
        ("ewma_decay", -0.1),
        ("ewma_decay", np.nan),
        ("ewma_decay", False),
        ("random_seed", -1),
        ("random_seed", 2**32),
        ("random_seed", 1.5),
        ("random_seed", True),
        ("price_field", "open"),
        ("price_field", None),
        ("price_field", []),
    ],
)
def test_invalid_configuration(field, value):
    with pytest.raises(ValueError):
        MLConfig(**{field: value})


def test_no_remaining_test_fraction():
    with pytest.raises(ValueError):
        MLConfig(
            train_fraction=0.75,
            validation_fraction=0.25,
        )


@pytest.mark.parametrize(
    "observation_count",
    [85, 100, 1258, 50_000],
)
def test_valid_observation_count(observation_count):
    config = MLConfig()

    assert config.validate_observation_count(observation_count) == observation_count


@pytest.mark.parametrize(
    "observation_count",
    [0, 84, 50_001, True, 100.5, None],
)
def test_invalid_observation_count(observation_count):
    config = MLConfig()

    with pytest.raises(ValueError):
        config.validate_observation_count(observation_count)
