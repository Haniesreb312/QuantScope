"""PostgreSQL integration tests for financial volatility forecasting."""

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from quantscope.analytics.exceptions import AnalyticsError
from quantscope.analytics.market_data import get_price_matrix
from quantscope.ml.config import MLConfig
from quantscope.ml.dataset import build_volatility_dataset
from quantscope.ml.metrics import compare_volatility_forecasts
from quantscope.ml.persistence import (
    load_volatility_model,
    save_volatility_model,
)
from quantscope.ml.service import (
    SUPPORTED_FORECAST_MODELS,
    forecast_market_volatility,
    forecast_volatility,
    research_market_volatility,
)

START = date(2020, 1, 1)
END = date(2023, 1, 1)
OBSERVATION_COUNT = 600


@pytest.fixture
def config():
    """Compact configuration for database integration tests."""
    return MLConfig(
        forecast_horizon=5,
        feature_windows=(5, 10, 21),
        min_train_samples=100,
        min_evaluation_samples=20,
    )


@pytest.fixture
def market_prices(database_engine):
    """Populate only the isolated test database."""
    generator = np.random.default_rng(42)

    returns = generator.normal(
        loc=0.0003,
        scale=0.015 + 0.008 * np.sin(np.arange(OBSERVATION_COUNT - 1) / 30.0),
    )

    prices = pd.Series(
        np.concatenate(
            [
                [100.0],
                100.0 * np.exp(np.cumsum(returns)),
            ]
        ),
        index=pd.bdate_range(
            "2020-01-02",
            periods=OBSERVATION_COUNT,
            name="trading_date",
        ),
        name="SPY",
    )

    insert_asset = text(
        """
        INSERT INTO market.assets (
            symbol,
            name,
            asset_type,
            sector,
            currency
        )
        VALUES (
            :symbol,
            :name,
            :asset_type,
            :sector,
            :currency
        )
        RETURNING asset_id
        """
    )

    insert_price = text(
        """
        INSERT INTO market.daily_prices (
            asset_id,
            trading_date,
            open,
            high,
            low,
            close,
            adjusted_close,
            volume,
            dividends,
            stock_splits,
            source
        )
        VALUES (
            :asset_id,
            :trading_date,
            :open,
            :high,
            :low,
            :close,
            :adjusted_close,
            :volume,
            :dividends,
            :stock_splits,
            :source
        )
        """
    )

    with database_engine.begin() as connection:
        identity = connection.execute(text("SELECT current_database(), current_user")).one()

        assert tuple(identity) == (
            "quantscope_test",
            "quantscope_test_user",
        )

        asset_id = connection.execute(
            insert_asset,
            {
                "symbol": "SPY",
                "name": "Synthetic SPY",
                "asset_type": "etf",
                "sector": "Test",
                "currency": "USD",
            },
        ).scalar_one()

        records = []

        for trading_date, value in prices.items():
            price = float(value)

            records.append(
                {
                    "asset_id": asset_id,
                    "trading_date": trading_date.date(),
                    "open": price,
                    "high": price,
                    "low": price,
                    "close": price,
                    "adjusted_close": price,
                    "volume": 1_000_000,
                    "dividends": 0.0,
                    "stock_splits": 0.0,
                    "source": "synthetic_test",
                }
            )

        connection.execute(insert_price, records)

    return prices


def test_database_price_reconciliation(market_prices):
    retrieved = get_price_matrix(
        ["SPY"],
        START,
        END,
    )["SPY"]

    assert len(retrieved) == OBSERVATION_COUNT

    np.testing.assert_array_equal(
        retrieved.to_numpy(),
        market_prices.to_numpy(),
    )

    assert list(retrieved.index.date) == list(market_prices.index.date)


@pytest.mark.parametrize("model_name", SUPPORTED_FORECAST_MODELS)
def test_database_forecasting(
    market_prices,
    config,
    model_name,
):
    result = forecast_market_volatility(
        "SPY",
        START,
        END,
        config,
        model_name=model_name,
        training_window=200,
    )

    assert result.symbol == "SPY"
    assert result.model_name == model_name
    assert result.historical_observation_count == OBSERVATION_COUNT
    assert result.training_sample_count == 200

    assert result.forecast_origin == market_prices.index[-1]

    assert np.isfinite(result.forecast_volatility)
    assert result.forecast_volatility >= 0.0

    assert result.training_end < result.training_target_end < result.forecast_origin


@pytest.mark.parametrize("model_name", SUPPORTED_FORECAST_MODELS)
def test_database_and_direct_forecasts_reconcile(
    market_prices,
    config,
    model_name,
):
    database_result = forecast_market_volatility(
        "SPY",
        START,
        END,
        config,
        model_name=model_name,
        training_window=200,
    )

    direct_result = forecast_volatility(
        market_prices,
        config,
        symbol="SPY",
        model_name=model_name,
        training_window=200,
    )

    assert database_result.forecast_volatility == pytest.approx(
        direct_result.forecast_volatility,
        abs=1e-12,
        rel=1e-12,
    )

    assert database_result.training_target_end == direct_result.training_target_end

    assert database_result.training_sample_count == direct_result.training_sample_count


def test_symbol_normalization(market_prices, config):
    result = forecast_market_volatility(
        " spy ",
        START,
        END,
        config,
        training_window=200,
    )

    assert result.symbol == "SPY"


def test_json_serialization(market_prices, config):
    result = forecast_market_volatility(
        "SPY",
        START,
        END,
        config,
        model_name="ridge",
        training_window=200,
    )

    payload = json.loads(
        json.dumps(
            result.summary(),
            allow_nan=False,
        )
    )

    assert payload["symbol"] == "SPY"
    assert payload["model"] == "ridge"
    assert payload["historical_research_only"] is True

    assert payload["forecast_horizon"] == 5


def test_all_eligible_training_history(
    market_prices,
    config,
):
    result = forecast_market_volatility(
        "SPY",
        START,
        END,
        config,
        model_name="historical_mean",
        training_window=None,
    )

    dataset = build_volatility_dataset(
        market_prices,
        config,
    )

    eligible = dataset.target_end_dates[dataset.target_end_dates < market_prices.index[-1]]

    assert result.training_sample_count == len(eligible)

    assert result.forecast_volatility == pytest.approx(dataset.y.loc[eligible.index].mean())


def test_database_research_pipeline(market_prices, config):
    result = research_market_volatility(
        "SPY",
        START,
        END,
        config,
        retrain_interval=63,
        rolling_train_samples=200,
    )

    assert result.selection.candidate_count == 18

    assert result.test_observation_count >= (config.min_evaluation_samples)

    assert result.test_forecasts.index.equals(result.test_actual.index)

    assert np.isfinite(result.test_forecasts.to_numpy()).all()

    assert (
        result.test_training_history["training_target_end"]
        < result.test_training_history["prediction_start"]
    ).all()

    assert result.test_training_history["prediction_count"].sum() == result.test_observation_count

    expected = compare_volatility_forecasts(
        result.test_actual,
        result.test_forecasts,
    )

    pd.testing.assert_frame_equal(
        result.test_metrics,
        expected,
    )

    json.dumps(result.summary(), allow_nan=False)


def test_database_model_persistence(
    market_prices,
    config,
    tmp_path,
):
    result = forecast_market_volatility(
        "SPY",
        START,
        END,
        config,
        model_name="ridge",
        training_window=200,
    )

    destination = save_volatility_model(
        result.trained_model,
        tmp_path / "spy_ridge",
    )

    restored = load_volatility_model(
        destination,
        trusted=True,
    )

    prices = get_price_matrix(
        ["SPY"],
        START,
        END,
        price_field=config.price_field,
    )["SPY"]

    dataset = build_volatility_dataset(
        prices,
        config,
    )

    prediction = restored.predict(dataset.latest_features)

    assert prediction.iloc[0] == result.forecast_volatility


def test_missing_asset(market_prices, config):
    with pytest.raises(AnalyticsError):
        forecast_market_volatility(
            "UNKNOWN",
            START,
            END,
            config,
        )


def test_invalid_date_range(market_prices, config):
    with pytest.raises(AnalyticsError):
        forecast_market_volatility(
            "SPY",
            END,
            START,
            config,
        )


def test_insufficient_historical_data(
    market_prices,
    config,
):
    with pytest.raises(ValueError):
        forecast_market_volatility(
            "SPY",
            START,
            date(2020, 3, 1),
            config,
            model_name="ridge",
            training_window=200,
        )


def test_forecasting_does_not_modify_database(
    market_prices,
    config,
    database_engine,
):
    def database_snapshot():
        with database_engine.connect() as connection:
            rows = connection.execute(
                text(
                    """
                    SELECT *
                    FROM market.daily_prices
                    ORDER BY asset_id, trading_date
                    """
                )
            ).all()

        return rows

    before = database_snapshot()

    forecast_market_volatility(
        "SPY",
        START,
        END,
        config,
        model_name="ridge",
        training_window=200,
    )

    after = database_snapshot()

    assert before == after
    assert len(after) == OBSERVATION_COUNT
