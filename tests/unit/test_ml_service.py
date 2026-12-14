"""Tests for the application-facing volatility forecasting service."""

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from quantscope.ml.baselines import BASELINE_NAMES
from quantscope.ml.config import MLConfig
from quantscope.ml.dataset import build_volatility_dataset
from quantscope.ml.models import MODEL_NAMES
from quantscope.ml.service import (
    SUPPORTED_FORECAST_MODELS,
    forecast_market_volatility,
    forecast_volatility,
    research_market_volatility,
)


@pytest.fixture(scope="module")
def prices():
    generator = np.random.default_rng(42)

    returns = generator.normal(
        loc=0.0003,
        scale=0.015 + 0.008 * np.sin(np.arange(599) / 30.0),
    )

    return pd.Series(
        np.concatenate(
            [
                [100.0],
                100.0 * np.exp(np.cumsum(returns)),
            ]
        ),
        index=pd.bdate_range(
            "2020-01-02",
            periods=600,
        ),
        name="SPY",
    )


@pytest.fixture(scope="module")
def config():
    return MLConfig(
        forecast_horizon=5,
        feature_windows=(5, 10, 21),
        min_train_samples=100,
        min_evaluation_samples=20,
    )


@pytest.fixture(scope="module")
def results(prices, config):
    return {
        name: forecast_volatility(
            prices,
            config,
            symbol="SPY",
            model_name=name,
            training_window=200,
        )
        for name in SUPPORTED_FORECAST_MODELS
    }


@pytest.mark.parametrize("name", SUPPORTED_FORECAST_MODELS)
def test_supported_forecasts(results, name):
    result = results[name]

    assert result.symbol == "SPY"
    assert result.model_name == name
    assert np.isfinite(result.forecast_volatility)
    assert result.forecast_volatility >= 0.0
    assert result.training_sample_count == 200


@pytest.mark.parametrize("name", SUPPORTED_FORECAST_MODELS)
def test_forecast_chronology(results, prices, name):
    result = results[name]

    assert result.forecast_origin == prices.index[-1]
    assert result.training_start <= result.training_end

    assert result.training_end < result.training_target_end < result.forecast_origin


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_trained_model_available(results, name):
    result = results[name]

    assert result.trained_model is not None
    assert result.is_machine_learning
    assert result.trained_model.name == name


@pytest.mark.parametrize("name", BASELINE_NAMES)
def test_baseline_requires_no_estimator(results, name):
    result = results[name]

    assert result.trained_model is None
    assert not result.is_machine_learning

    assert result.forecast_volatility == pytest.approx(result.baseline_forecasts[name])


@pytest.mark.parametrize("name", SUPPORTED_FORECAST_MODELS)
def test_json_summary(results, name):
    result = results[name]

    encoded = json.dumps(
        result.summary(),
        allow_nan=False,
    )

    decoded = json.loads(encoded)

    assert decoded["model"] == name
    assert decoded["symbol"] == "SPY"
    assert decoded["historical_research_only"] is True

    assert decoded["forecast_horizon"] == 5

    assert decoded["forecast_percentage"] == pytest.approx(decoded["forecast_volatility"] * 100.0)


def test_symbol_normalization(prices, config):
    result = forecast_volatility(
        prices,
        config,
        symbol=" spy ",
        training_window=200,
    )

    assert result.symbol == "SPY"


def test_default_model(prices, config):
    result = forecast_volatility(
        prices,
        config,
        symbol="SPY",
        training_window=200,
    )

    assert result.model_name == "ewma"


def test_default_configuration(prices):
    result = forecast_volatility(
        prices,
        symbol="SPY",
    )

    assert result.config == MLConfig()
    assert result.training_window == 504


def test_full_training_history(prices, config):
    result = forecast_volatility(
        prices,
        config,
        symbol="SPY",
        training_window=None,
    )

    dataset = build_volatility_dataset(prices, config)

    eligible = dataset.target_end_dates[dataset.target_end_dates < prices.index[-1]]

    assert result.training_sample_count == len(eligible)
    assert result.training_window is None

    assert result.training_start == eligible.index[0]


def test_exact_rolling_training_dates(
    prices,
    config,
    results,
):
    dataset = build_volatility_dataset(prices, config)

    eligible = dataset.target_end_dates[dataset.target_end_dates < prices.index[-1]].iloc[-200:]

    result = results["ridge"]

    assert result.training_start == eligible.index[0]
    assert result.training_end == eligible.index[-1]
    assert result.training_target_end == eligible.max()


def test_mean_baseline_reconciliation(
    prices,
    config,
    results,
):
    dataset = build_volatility_dataset(prices, config)

    eligible = dataset.target_end_dates[dataset.target_end_dates < prices.index[-1]].index[-200:]

    expected = dataset.y.loc[eligible].mean()

    result = results["historical_mean"]

    assert result.forecast_volatility == pytest.approx(expected)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_estimator_prediction_reconciliation(
    prices,
    config,
    results,
    name,
):
    dataset = build_volatility_dataset(prices, config)

    result = results[name]

    expected = result.trained_model.predict(dataset.latest_features).iloc[0]

    assert result.forecast_volatility == expected


def test_historical_metadata(results, prices):
    result = results["ridge"]

    assert result.historical_start == prices.index[0]
    assert result.historical_end == prices.index[-1]
    assert result.historical_observation_count == len(prices)


def test_constant_prices(prices, config):
    constant = prices * 0.0 + 100.0

    result = forecast_volatility(
        constant,
        config,
        symbol="SPY",
        model_name="ridge",
        training_window=200,
    )

    assert result.forecast_volatility == 0.0


def test_input_not_modified(prices, config):
    original = prices.copy(deep=True)

    forecast_volatility(
        prices,
        config,
        symbol="SPY",
        model_name="ridge",
        training_window=200,
    )

    pd.testing.assert_series_equal(prices, original)


@pytest.mark.parametrize(
    "model",
    ["unknown", "", None, 42, []],
)
def test_invalid_model(prices, config, model):
    with pytest.raises(ValueError):
        forecast_volatility(
            prices,
            config,
            symbol="SPY",
            model_name=model,
        )


@pytest.mark.parametrize(
    "window",
    [0, -1, True, 99, 200.5, 50_001, "200"],
)
def test_invalid_training_window(
    prices,
    config,
    window,
):
    with pytest.raises(ValueError):
        forecast_volatility(
            prices,
            config,
            symbol="SPY",
            training_window=window,
        )


@pytest.mark.parametrize("symbol", [None, 42, [], "", " "])
def test_invalid_symbol(prices, config, symbol):
    with pytest.raises(ValueError):
        forecast_volatility(
            prices,
            config,
            symbol=symbol,
        )


def test_invalid_configuration(prices):
    with pytest.raises(ValueError):
        forecast_volatility(
            prices,
            config={},
            symbol="SPY",
        )


def test_insufficient_training_labels(prices, config):
    with pytest.raises(
        ValueError,
        match="Insufficient eligible labels",
    ):
        forecast_volatility(
            prices.iloc[:100],
            config,
            symbol="SPY",
            training_window=200,
        )


def test_database_forecast_wrapper(
    prices,
    config,
    monkeypatch,
):
    calls = []

    def retrieve(symbols, start, end, *, price_field):
        calls.append((symbols, start, end, price_field))

        return prices.to_frame("SPY")

    monkeypatch.setattr(
        "quantscope.ml.service.get_price_matrix",
        retrieve,
    )

    start = date(2020, 1, 1)
    end = date(2025, 1, 1)

    result = forecast_market_volatility(
        " spy ",
        start,
        end,
        config,
        model_name="ridge",
        training_window=200,
    )

    assert calls == [
        (
            ["SPY"],
            start,
            end,
            config.price_field,
        )
    ]

    expected = forecast_volatility(
        prices,
        config,
        symbol="SPY",
        model_name="ridge",
        training_window=200,
    )

    assert result.forecast_volatility == pytest.approx(expected.forecast_volatility)


def test_database_research_wrapper(
    prices,
    config,
    monkeypatch,
):
    sentinel = object()

    def retrieve(symbols, start, end, *, price_field):
        assert symbols == ["SPY"]
        assert price_field == config.price_field

        return prices.to_frame("SPY")

    def research(
        series,
        current,
        *,
        retrain_interval,
        rolling_train_samples,
    ):
        pd.testing.assert_series_equal(series, prices)

        assert current == config
        assert retrain_interval == 30
        assert rolling_train_samples == 200

        return sentinel

    monkeypatch.setattr(
        "quantscope.ml.service.get_price_matrix",
        retrieve,
    )

    monkeypatch.setattr(
        "quantscope.ml.service.run_volatility_experiment",
        research,
    )

    result = research_market_volatility(
        "SPY",
        date(2020, 1, 1),
        date(2025, 1, 1),
        config,
        retrain_interval=30,
        rolling_train_samples=200,
    )

    assert result is sentinel
