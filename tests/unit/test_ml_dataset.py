"""Unit tests for supervised volatility datasets."""

from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

from quantscope.ml.config import MLConfig
from quantscope.ml.dataset import build_volatility_dataset
from quantscope.ml.features import build_volatility_features
from quantscope.ml.targets import calculate_forward_realized_volatility


@pytest.fixture
def prices():
    generator = np.random.default_rng(42)

    returns = generator.normal(
        0.0005,
        0.015,
        size=499,
    )

    values = np.concatenate(
        [
            [100.0],
            100.0 * np.exp(np.cumsum(returns)),
        ]
    )

    return pd.Series(
        values,
        index=pd.bdate_range(
            "2020-01-02",
            periods=500,
        ),
        name="SPY",
    )


def test_default_dataset_dimensions(prices):
    dataset = build_volatility_dataset(prices)

    assert dataset.sample_count == 416
    assert dataset.feature_count == 20
    assert dataset.X.shape == (416, 20)
    assert dataset.y.shape == (416,)
    assert dataset.prediction_ready_count == 21
    assert dataset.inference_features.shape == (21, 20)


@pytest.mark.parametrize("horizon", [1, 5, 10, 21, 63])
def test_configurable_horizons(prices, horizon):
    config = MLConfig(forecast_horizon=horizon)

    dataset = build_volatility_dataset(
        prices,
        config,
    )

    assert dataset.sample_count == 500 - 63 - horizon
    assert dataset.prediction_ready_count == horizon


def test_feature_and_target_alignment(prices):
    dataset = build_volatility_dataset(prices)

    assert dataset.X.index.equals(dataset.y.index)
    assert dataset.X.index.equals(dataset.target_end_dates.index)


def test_independent_feature_reconciliation(prices):
    dataset = build_volatility_dataset(prices)

    expected = build_volatility_features(prices).loc[dataset.X.index]

    pd.testing.assert_frame_equal(
        dataset.X,
        expected,
    )


def test_independent_target_reconciliation(prices):
    dataset = build_volatility_dataset(prices)

    expected = calculate_forward_realized_volatility(prices).loc[dataset.y.index]

    pd.testing.assert_series_equal(
        dataset.y,
        expected,
    )


@pytest.mark.parametrize("horizon", [1, 5, 21])
def test_target_availability_dates(prices, horizon):
    config = MLConfig(forecast_horizon=horizon)

    dataset = build_volatility_dataset(
        prices,
        config,
    )

    for feature_date, target_date in dataset.target_end_dates.items():
        position = prices.index.get_loc(feature_date)

        assert target_date == prices.index[position + horizon]


def test_historical_metadata(prices):
    dataset = build_volatility_dataset(prices)

    assert dataset.historical_start == prices.index[0]
    assert dataset.historical_end == prices.index[-1]
    assert dataset.historical_observation_count == 500

    assert dataset.first_sample_date == prices.index[63]
    assert dataset.last_sample_date == prices.index[-22]


def test_inference_dates(prices):
    dataset = build_volatility_dataset(prices)

    assert dataset.inference_features.index.equals(prices.index[-21:])

    assert dataset.X.index.intersection(dataset.inference_features.index).empty


def test_latest_features(prices):
    dataset = build_volatility_dataset(prices)

    latest = dataset.latest_features

    assert latest.shape == (1, 20)
    assert latest.index[0] == prices.index[-1]
    assert latest.notna().all().all()


def test_latest_features_are_independent(prices):
    dataset = build_volatility_dataset(prices)

    latest = dataset.latest_features
    original = dataset.latest_features.copy()

    latest.iloc[0, 0] = 999.0

    pd.testing.assert_frame_equal(
        dataset.latest_features,
        original,
    )


def test_dataset_frame(prices):
    dataset = build_volatility_dataset(prices)

    frame = dataset.to_frame()

    assert frame.shape == (416, 22)
    assert "forward_volatility_21" in frame.columns
    assert "target_end_date" in frame.columns


def test_custom_feature_windows(prices):
    config = MLConfig(
        feature_windows=(2, 5),
        forecast_horizon=10,
    )

    dataset = build_volatility_dataset(
        prices,
        config,
    )

    assert dataset.feature_count == 12
    assert dataset.sample_count == 485


def test_input_not_modified(prices):
    original = prices.copy(deep=True)

    build_volatility_dataset(prices)

    pd.testing.assert_series_equal(
        prices,
        original,
    )


def test_constant_prices(prices):
    dataset = build_volatility_dataset(prices * 0.0 + 100.0)

    assert (dataset.y == 0.0).all()
    assert (dataset.X.to_numpy() == 0.0).all()


def test_frozen_dataset(prices):
    dataset = build_volatility_dataset(prices)

    with pytest.raises(FrozenInstanceError):
        dataset.historical_observation_count = 1


def test_minimum_supervised_observations(prices):
    dataset = build_volatility_dataset(prices.iloc[:85])

    assert dataset.sample_count == 1
    assert dataset.prediction_ready_count == 21


def test_insufficient_supervised_observations(prices):
    with pytest.raises(ValueError):
        build_volatility_dataset(prices.iloc[:84])


def test_invalid_config(prices):
    with pytest.raises(ValueError):
        build_volatility_dataset(
            prices,
            config={},
        )


@pytest.mark.parametrize("value", [0.0, -1.0, np.nan, np.inf])
def test_invalid_prices(prices, value):
    invalid = prices.copy()
    invalid.iloc[10] = value

    with pytest.raises(ValueError):
        build_volatility_dataset(invalid)


def test_missing_calendar_dates(prices):
    irregular = prices.drop(prices.index[[70, 71, 100, 200]])

    dataset = build_volatility_dataset(irregular)

    for feature_date, target_end in dataset.target_end_dates.items():
        position = irregular.index.get_loc(feature_date)

        assert target_end == irregular.index[position + 21]
