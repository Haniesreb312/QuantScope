"""End-to-end REST API tests against isolated PostgreSQL."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.orm import Session

from quantscope.analytics.service import (
    AnalyticsConfig,
    analyze_market,
)
from quantscope.api.config import get_api_settings
from quantscope.api.main import create_app
from quantscope.database.repositories import (
    get_asset_count,
    get_daily_price_count,
    upsert_assets,
    upsert_daily_prices,
)
from quantscope.ml.config import MLConfig
from quantscope.ml.service import forecast_market_volatility

SYMBOLS = ["SPY", "AAPL", "GLD"]

OBSERVATIONS = 1200

START = date(2020, 1, 1)
END = date(2025, 1, 1)

MARKET_REQUEST = {
    "symbols": SYMBOLS,
    "start": START.isoformat(),
    "end": END.isoformat(),
}

ML_REQUEST = {
    "symbol": "SPY",
    "start": START.isoformat(),
    "end": END.isoformat(),
}


@pytest.fixture
def historical_prices():
    """Generate deterministic synthetic financial observations."""

    time = np.arange(
        OBSERVATIONS,
        dtype=float,
    )

    volatility = 0.012 + 0.006 * np.sin(time * 0.04)

    returns = np.column_stack(
        [
            0.0007 + volatility * np.sin(time * 0.8) + 0.003 * np.cos(time * 1.3),
            0.0010 + 1.4 * volatility * np.cos(time * 0.9) + 0.004 * np.sin(time * 0.3),
            0.0004 + 0.008 * np.sin(time * 1.2) + 0.002 * np.cos(time * 0.2),
        ]
    )

    return pd.DataFrame(
        100.0
        * np.exp(
            np.cumsum(
                returns,
                axis=0,
            )
        ),
        columns=SYMBOLS,
        index=pd.bdate_range(
            "2020-01-02",
            periods=OBSERVATIONS,
            name="date",
        ),
    )


@pytest.fixture
def populated_database(
    database_engine,
    historical_prices,
):
    """Populate only the explicitly isolated test database."""

    with database_engine.begin() as connection:
        identity = connection.execute(text("SELECT current_database(), current_user")).one()

        assert tuple(identity) == (
            "quantscope_test",
            "quantscope_test_user",
        )

    with Session(database_engine) as session:
        asset_ids = upsert_assets(session)

        records = []

        for symbol in SYMBOLS:
            for timestamp, price in historical_prices[symbol].items():
                value = float(price)

                records.append(
                    {
                        "asset_id": asset_ids[symbol],
                        "trading_date": timestamp.date(),
                        "open": value,
                        "high": value,
                        "low": value,
                        "close": value,
                        "adjusted_close": value,
                        "volume": 100_000,
                        "dividends": 0.0,
                        "stock_splits": 0.0,
                        "source": "synthetic_api_test",
                    }
                )

        affected = upsert_daily_prices(
            session,
            records,
        )

        session.commit()

        assert affected == (len(SYMBOLS) * OBSERVATIONS)

        assert get_daily_price_count(session) == (len(SYMBOLS) * OBSERVATIONS)

        assert get_asset_count(session) == len(asset_ids)

    return database_engine


@pytest.fixture
def client(populated_database):
    """Create the actual application without mocked services."""

    get_api_settings.cache_clear()

    try:
        with TestClient(create_app()) as test_client:
            yield test_client

    finally:
        get_api_settings.cache_clear()


def test_health_and_readiness(client):
    health = client.get("/health")

    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    readiness = client.get("/ready")

    assert readiness.status_code == 200
    assert readiness.json()["database"] == "connected"


def test_assets_from_postgresql(client):
    response = client.get("/api/v1/assets")

    assert response.status_code == 200

    payload = response.json()

    assets = {asset["symbol"]: asset for asset in payload["assets"]}

    assert payload["count"] == len(assets)

    for symbol in SYMBOLS:
        assert assets[symbol]["observation_count"] == (OBSERVATIONS)


def test_asset_details(client, historical_prices):
    response = client.get("/api/v1/assets/spy")

    assert response.status_code == 200

    asset = response.json()

    assert asset["symbol"] == "SPY"

    assert asset["observation_count"] == OBSERVATIONS

    assert asset["first_date"] == (historical_prices.index[0].date().isoformat())

    assert asset["last_date"] == (historical_prices.index[-1].date().isoformat())


def test_market_prices_exact_reconciliation(
    client,
    historical_prices,
):
    response = client.get(
        "/api/v1/market/prices",
        params={
            "symbols": SYMBOLS,
            "start": START.isoformat(),
            "end": END.isoformat(),
        },
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["count"] == (len(SYMBOLS) * OBSERVATIONS)

    frame = pd.DataFrame(payload["observations"])

    for symbol in SYMBOLS:
        actual = frame.loc[frame["symbol"] == symbol].sort_values("date")

        np.testing.assert_array_equal(
            actual["adjusted_close"].to_numpy(),
            historical_prices[symbol].to_numpy(),
        )

        assert actual["source"].eq("synthetic_api_test").all()


def test_market_date_filter(client):
    response = client.get(
        "/api/v1/market/prices",
        params={
            "symbols": ["SPY"],
            "start": "2020-01-02",
            "end": "2020-01-03",
        },
    )

    assert response.status_code == 200

    observations = response.json()["observations"]

    assert len(observations) == 1
    assert observations[0]["date"] == "2020-01-02"


def test_analytics_from_postgresql(client):
    response = client.post(
        "/api/v1/analytics",
        json=MARKET_REQUEST,
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["asset_count"] == len(SYMBOLS)

    assert payload["price_observations"] == OBSERVATIONS

    assert payload["return_observations"] == (OBSERVATIONS - 1)

    direct = analyze_market(
        SYMBOLS,
        START,
        END,
        AnalyticsConfig(),
    )

    actual = pd.DataFrame(payload["summary"]).set_index("symbol").reindex(direct.summary.index)

    for column in direct.summary.columns:
        np.testing.assert_allclose(
            actual[column].to_numpy(),
            direct.summary[column].to_numpy(),
            rtol=1e-12,
            atol=1e-12,
        )

    np.testing.assert_array_equal(
        payload["prices"]["values"],
        direct.prices.to_numpy(),
    )


def test_portfolio_from_postgresql(client):
    response = client.post(
        "/api/v1/portfolio/optimize",
        json={
            **MARKET_REQUEST,
            "method": "minimum_variance",
            "initial_capital": 100_000.0,
            "constraints": {
                "max_weight": 0.60,
            },
            "include_frontier": True,
            "frontier_points": 10,
        },
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["asset_count"] == len(SYMBOLS)

    assert sum(payload["weights"].values()) == (pytest.approx(1.0))

    assert max(payload["weights"].values()) <= (0.60 + 1e-8)

    assert sum(payload["capital_allocations"].values()) == pytest.approx(100_000.0)

    assert payload["frontier"] is not None

    assert payload["performance"]["final_wealth"] > 0.0

    assert payload["risk"]["portfolio_volatility"] > 0.0


@pytest.mark.parametrize(
    "method",
    ["gbm", "historical_bootstrap"],
)
def test_simulation_from_postgresql(client, method):
    response = client.post(
        "/api/v1/simulation",
        json={
            **MARKET_REQUEST,
            "method": method,
            "num_simulations": 200,
            "horizon": 21,
            "seed": "18446744073709551615",
        },
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["asset_count"] == len(SYMBOLS)

    assert payload["simulation_count"] == 200

    assert payload["effective_seed"] == ("18446744073709551615")

    assert payload["historical_price_observations"] == (OBSERVATIONS)

    assert len(payload["wealth_percentiles"]["values"]) == 22

    assert sum(row["count"] for row in payload["terminal_wealth_histogram"]) == 200


def test_backtesting_from_postgresql(client):
    response = client.post(
        "/api/v1/backtesting",
        json={
            **MARKET_REQUEST,
            "method": "equal_weight",
            "rebalance_frequency": "monthly",
            "benchmark_symbol": "SPY",
            "include_details": True,
        },
    )

    assert response.status_code == 200

    payload = response.json()

    summary = payload["summary"]
    details = payload["details"]

    assert summary["benchmark_name"] == "SPY"

    assert summary["evaluation_returns"] > 0

    assert len(details["allocations"]) == (summary["allocation_count"])

    for allocation in details["allocations"]:
        assert (
            allocation["training_end_date"]
            <= allocation["signal_date"]
            < allocation["execution_date"]
        )

    assert details["walk_forward"]["final_wealth"] == (pytest.approx(summary["final_wealth"]))


@pytest.mark.parametrize(
    "model",
    ["ewma", "ridge"],
)
def test_ml_forecasting_from_postgresql(
    client,
    model,
):
    response = client.post(
        "/api/v1/ml/forecast",
        json={
            **ML_REQUEST,
            "model": model,
            "forecast_horizon": 21,
            "training_window": 504,
        },
    )

    assert response.status_code == 200

    actual = response.json()

    direct = forecast_market_volatility(
        "SPY",
        START,
        END,
        MLConfig(),
        model_name=model,
        training_window=504,
    )

    for field, value in direct.summary().items():
        if isinstance(value, float):
            assert actual[field] == pytest.approx(
                value,
                rel=1e-12,
                abs=1e-12,
            )
        else:
            assert actual[field] == value

    assert actual["live_forecast"] is False

    assert actual["training_target_end"] < actual["forecast_origin"]


def test_ml_research_from_postgresql(client):
    response = client.post(
        "/api/v1/ml/research",
        json={
            **ML_REQUEST,
            "forecast_horizon": 21,
            "retrain_interval": 126,
            "rolling_train_samples": 504,
        },
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["summary"]["candidate_count"] == 18

    assert len(payload["validation_candidates"]) == 18

    assert payload["test_actual"]["index"] == payload["test_forecasts"]["index"]

    for record in payload["test_training_history"]:
        assert record["training_target_end"] < record["prediction_start"]


def test_feature_importance_from_postgresql(client):
    response = client.post(
        "/api/v1/ml/importance",
        json={
            **ML_REQUEST,
            "model": "ridge",
            "repeats": 1,
        },
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["feature_count"] == 20

    assert len(payload["native_importance"]) == 20

    assert len(payload["permutation_importance"]) == 20

    assert payload["reserved_test_used"] is False

    assert payload["training_target_end"] < payload["validation_start"]


def test_unknown_asset_from_postgresql(client):
    response = client.get("/api/v1/assets/UNKNOWN")

    assert response.status_code == 404

    assert response.json()["error"]["code"] == ("not_found")


def test_unknown_market_data_from_postgresql(client):
    response = client.post(
        "/api/v1/analytics",
        json={
            **MARKET_REQUEST,
            "symbols": ["UNKNOWN"],
        },
    )

    assert response.status_code == 404

    assert response.json()["error"]["code"] == ("market_data_not_found")


def test_invalid_request_does_not_modify_database(
    client,
    populated_database,
):
    with Session(populated_database) as session:
        before = (
            get_asset_count(session),
            get_daily_price_count(session),
        )

    response = client.post(
        "/api/v1/simulation",
        json={
            **MARKET_REQUEST,
            "num_simulations": 100_000,
        },
    )

    assert response.status_code == 422

    assert response.json()["error"]["code"] == ("workload_limit_exceeded")

    with Session(populated_database) as session:
        after = (
            get_asset_count(session),
            get_daily_price_count(session),
        )

    assert before == after


def test_financial_calculations_do_not_modify_database(
    client,
    populated_database,
):
    """Verify that successful calculations are read-only."""

    def snapshot():
        with populated_database.connect() as connection:
            assets = connection.execute(text("SELECT * FROM market.assets ORDER BY asset_id")).all()

            prices = connection.execute(
                text("SELECT * FROM market.daily_prices ORDER BY asset_id, trading_date")
            ).all()

        return assets, prices

    before = snapshot()

    cases = [
        (
            "/api/v1/analytics",
            MARKET_REQUEST,
        ),
        (
            "/api/v1/portfolio/optimize",
            {
                **MARKET_REQUEST,
                "include_frontier": False,
            },
        ),
        (
            "/api/v1/simulation",
            {
                **MARKET_REQUEST,
                "num_simulations": 100,
                "horizon": 10,
            },
        ),
        (
            "/api/v1/backtesting",
            MARKET_REQUEST,
        ),
        (
            "/api/v1/ml/forecast",
            ML_REQUEST,
        ),
    ]

    for path, request in cases:
        response = client.post(
            path,
            json=request,
        )

        assert response.status_code == 200, (
            path,
            response.text,
        )

    after = snapshot()

    assert before == after
