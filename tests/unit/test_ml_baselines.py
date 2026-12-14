"""Tests for statistical volatility forecasting baselines."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pandas as pd
import pytest

from quantscope.ml.baselines import (
    BASELINE_NAMES,
    HistoricalMeanBaseline,
    build_baseline_forecasts,
    calculate_ewma_volatility,
    calculate_historical_volatility,
    fit_historical_mean,
)
from quantscope.ml.config import MLConfig
from quantscope.ml.dataset import build_volatility_dataset
from quantscope.ml.features import build_volatility_features
from quantscope.ml.splitting import split_volatility_dataset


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
        index=pd.bdate_range("2020-01-02", periods=500),
        name="SPY",
    )


@pytest.mark.parametrize("horizon", [1, 5, 10, 21, 63])
def test_historical_volatility_formula(prices, horizon):
    config = MLConfig(forecast_horizon=horizon)

    result = calculate_historical_volatility(
        prices,
        config,
    )

    returns = np.diff(np.log(prices.to_numpy()))

    for position in range(horizon, len(prices)):
        expected = np.sqrt(252 * np.mean(returns[position - horizon : position] ** 2))

        assert result.iloc[position] == pytest.approx(
            expected,
            abs=1e-12,
        )

    assert result.iloc[:horizon].isna().all()


def test_historical_volatility_feature_consistency(prices):
    config = MLConfig(forecast_horizon=21)

    baseline = calculate_historical_volatility(
        prices,
        config,
    )

    features = build_volatility_features(
        prices,
        config,
    )

    pd.testing.assert_series_equal(
        baseline,
        features["realized_volatility_21"],
        check_names=False,
    )


@pytest.mark.parametrize("decay", [0.8, 0.94, 0.99])
def test_ewma_independent_formula(prices, decay):
    config = MLConfig(ewma_decay=decay)

    result = calculate_ewma_volatility(
        prices,
        config,
    )

    returns = np.diff(np.log(prices.to_numpy()))

    variance = returns[0] ** 2

    expected = [np.sqrt(252 * variance)]

    for value in returns[1:]:
        variance = decay * variance + (1.0 - decay) * value**2

        expected.append(np.sqrt(252 * variance))

    assert pd.isna(result.iloc[0])

    np.testing.assert_allclose(
        result.iloc[1:],
        expected,
        atol=1e-12,
    )


def test_ewma_feature_consistency(prices):
    result = calculate_ewma_volatility(prices)

    features = build_volatility_features(prices)

    pd.testing.assert_series_equal(
        result,
        features["ewma_volatility"],
        check_names=False,
    )


@pytest.mark.parametrize(
    "calculator",
    [
        calculate_historical_volatility,
        calculate_ewma_volatility,
    ],
)
def test_future_information_excluded(prices, calculator):
    original = calculator(prices)

    modified = prices.copy()
    modified.iloc[250:] *= 2.0

    updated = calculator(modified)

    pd.testing.assert_series_equal(
        original.iloc[:250],
        updated.iloc[:250],
    )

    assert updated.iloc[250] > original.iloc[250]


@pytest.mark.parametrize(
    "calculator",
    [
        calculate_historical_volatility,
        calculate_ewma_volatility,
    ],
)
def test_prefix_equivalence(prices, calculator):
    full = calculator(prices)

    truncated = calculator(prices.iloc[:250])

    pd.testing.assert_series_equal(
        full.iloc[:250],
        truncated,
    )


@pytest.mark.parametrize(
    "calculator",
    [
        calculate_historical_volatility,
        calculate_ewma_volatility,
    ],
)
def test_constant_prices(prices, calculator):
    constant = prices * 0.0 + 100.0

    result = calculator(constant)

    assert (result.dropna() == 0.0).all()


@pytest.mark.parametrize(
    "calculator",
    [
        calculate_historical_volatility,
        calculate_ewma_volatility,
    ],
)
def test_custom_annualization(prices, calculator):
    config = MLConfig()

    alternative = replace(
        config,
        periods_per_year=365,
    )

    first = calculator(prices, config)

    second = calculator(prices, alternative)

    np.testing.assert_allclose(
        second,
        first * np.sqrt(365 / 252),
        equal_nan=True,
    )


def test_historical_mean_fitting():
    targets = pd.Series([0.1, 0.2, 0.3])

    model = fit_historical_mean(targets)

    assert model.mean_volatility == pytest.approx(0.2)


def test_historical_mean_predictions():
    model = HistoricalMeanBaseline(0.25)

    index = pd.bdate_range("2024-01-02", periods=10)

    result = model.predict(index)

    assert result.index.equals(index)
    assert result.name == "historical_mean"
    assert (result == 0.25).all()


def test_zero_mean_targets():
    model = fit_historical_mean(pd.Series([0.0, 0.0, 0.0]))

    assert model.mean_volatility == 0.0


def test_frozen_mean_model():
    model = HistoricalMeanBaseline(0.2)

    with pytest.raises(FrozenInstanceError):
        model.mean_volatility = 0.5


@pytest.mark.parametrize(
    "value",
    [-1.0, np.nan, np.inf, -np.inf, True, "0.2"],
)
def test_invalid_mean_model(value):
    with pytest.raises(ValueError):
        HistoricalMeanBaseline(value)


@pytest.mark.parametrize(
    "values",
    [
        [],
        [-1.0, 0.2],
        [np.nan, 0.2],
        [np.inf, 0.2],
        ["0.1", "0.2"],
        [True, False],
        [1.0 + 2.0j],
    ],
)
def test_invalid_training_targets(values):
    with pytest.raises(ValueError):
        fit_historical_mean(pd.Series(values))


def test_non_series_training_targets():
    with pytest.raises(ValueError):
        fit_historical_mean([0.1, 0.2])


def test_insufficient_historical_window(prices):
    config = MLConfig(forecast_horizon=252)

    with pytest.raises(ValueError):
        calculate_historical_volatility(
            prices.iloc[:100],
            config,
        )


def test_combined_forecasts(prices):
    dataset = build_volatility_dataset(prices)

    split = split_volatility_dataset(dataset)

    result = build_baseline_forecasts(
        prices,
        split.validation.X.index,
        split.train.y,
    )

    assert tuple(result.columns) == BASELINE_NAMES

    assert result.index.equals(split.validation.X.index)

    assert result.shape == (
        split.validation.sample_count,
        3,
    )

    assert np.isfinite(result.to_numpy()).all()

    assert (result.to_numpy() >= 0.0).all()

    np.testing.assert_allclose(
        result["historical_mean"],
        split.train.y.mean(),
    )


def test_combined_forecast_formula(prices):
    dates = prices.index[100:120]

    result = build_baseline_forecasts(
        prices,
        dates,
        pd.Series([0.1, 0.3]),
    )

    pd.testing.assert_series_equal(
        result["historical_volatility"],
        calculate_historical_volatility(prices).loc[dates],
    )

    pd.testing.assert_series_equal(
        result["ewma"],
        calculate_ewma_volatility(prices).loc[dates],
    )


def test_incomplete_history_rejected(prices):
    with pytest.raises(ValueError):
        build_baseline_forecasts(
            prices,
            prices.index[:10],
            pd.Series([0.2]),
        )


def test_unknown_prediction_dates(prices):
    dates = pd.bdate_range(
        "2030-01-01",
        periods=5,
    )

    with pytest.raises(ValueError):
        build_baseline_forecasts(
            prices,
            dates,
            pd.Series([0.2]),
        )


@pytest.mark.parametrize(
    "index",
    [
        pd.Index([1, 2]),
        pd.DatetimeIndex([]),
        pd.DatetimeIndex([pd.NaT]),
        pd.DatetimeIndex(["2024-01-02", "2024-01-02"]),
        pd.DatetimeIndex(["2024-01-03", "2024-01-02"]),
        pd.date_range("2024-01-01", periods=2, tz="UTC"),
    ],
)
def test_invalid_forecast_dates(index):
    model = HistoricalMeanBaseline(0.2)

    with pytest.raises(ValueError):
        model.predict(index)


def test_inputs_not_modified(prices):
    original = prices.copy(deep=True)

    targets = pd.Series([0.1, 0.2, 0.3])
    original_targets = targets.copy(deep=True)

    build_baseline_forecasts(
        prices,
        prices.index[100:200],
        targets,
    )

    pd.testing.assert_series_equal(prices, original)

    pd.testing.assert_series_equal(
        targets,
        original_targets,
    )
