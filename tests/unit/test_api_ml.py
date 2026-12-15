"""Tests for historical volatility forecasting endpoints."""

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from quantscope.analytics.exceptions import MarketDataNotFoundError
from quantscope.api.config import get_api_settings
from quantscope.api.main import create_app
from quantscope.ml.config import MLConfig
from quantscope.ml.service import forecast_volatility

URL = "/api/v1/ml/forecast"

BASE_REQUEST = {
    "symbol": "SPY",
    "start": "2020-01-01",
    "end": "2023-01-01",
}

MODELS = [
    "historical_volatility",
    "historical_mean",
    "ewma",
    "ridge",
    "random_forest",
    "gradient_boosting",
]


@pytest.fixture
def prices():
    time = np.arange(600, dtype=float)

    returns = (
        0.0004
        + (0.012 + 0.006 * np.sin(time * 0.04)) * np.sin(time * 0.8)
        + 0.003 * np.cos(time * 1.3)
    )

    return pd.DataFrame(
        {
            "SPY": 100.0 * np.exp(np.cumsum(returns)),
        },
        index=pd.bdate_range(
            "2020-01-02",
            periods=600,
        ),
    )


@pytest.fixture
def market_service(monkeypatch, prices):
    service = Mock(return_value=prices.copy())

    monkeypatch.setattr(
        "quantscope.api.services.ml.get_price_matrix",
        service,
    )

    return service


@pytest.fixture
def client(monkeypatch, market_service):
    get_api_settings.cache_clear()

    monkeypatch.setattr(
        "quantscope.api.main.dispose_engine",
        Mock(),
    )

    with TestClient(
        create_app(),
        raise_server_exceptions=False,
    ) as test_client:
        yield test_client

    get_api_settings.cache_clear()


@pytest.mark.parametrize("model", MODELS)
def test_forecast_reconciliation(client, prices, model):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "model": model,
        },
    )

    assert response.status_code == 200, response.text

    actual = response.json()

    expected = forecast_volatility(
        prices["SPY"],
        MLConfig(),
        symbol="SPY",
        model_name=model,
        training_window=504,
    ).summary()

    for field, value in expected.items():
        assert actual[field] == value

    assert actual["live_forecast"] is False
    assert actual["historical_research_only"] is True

    assert actual["training_target_end"] < actual["forecast_origin"]


def test_symbol_normalization(client):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "symbol": " spy ",
        },
    )

    assert response.status_code == 200
    assert response.json()["symbol"] == "SPY"
    assert response.json()["configuration"]["symbol"] == "SPY"


@pytest.mark.parametrize("horizon", [5, 21, 63])
def test_forecast_horizons(client, horizon):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "forecast_horizon": horizon,
        },
    )

    assert response.status_code == 200, response.text

    assert response.json()["forecast_horizon"] == horizon


def test_all_eligible_training_history(client):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "training_window": None,
        },
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["training_window"] is None
    assert payload["training_samples"] > 504


def test_reproducibility(client):
    request = {
        **BASE_REQUEST,
        "model": "ridge",
    }

    first = client.post(URL, json=request)
    second = client.post(URL, json=request)

    assert first.status_code == 200
    assert second.status_code == 200

    assert first.json() == second.json()


def test_custom_configuration(client):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "forecast_horizon": 10,
            "feature_windows": [5, 10, 21],
            "training_window": 200,
            "periods_per_year": 250,
            "ewma_decay": 0.90,
            "random_seed": 123,
            "price_field": "close",
        },
    )

    assert response.status_code == 200, response.text

    payload = response.json()

    assert payload["forecast_horizon"] == 10
    assert payload["training_samples"] == 200
    assert payload["periods_per_year"] == 250
    assert payload["price_field"] == "close"


@pytest.mark.parametrize(
    "changes",
    [
        {"symbol": ""},
        {"symbol": "INVALID SYMBOL"},
        {"model": "unknown"},
        {"start": "invalid"},
        {"start": "2023-01-01"},
        {"forecast_horizon": 0},
        {"forecast_horizon": 253},
        {"forecast_horizon": True},
        {"periods_per_year": 0},
        {"training_window": 125},
        {"training_window": 5001},
        {"training_window": True},
        {"feature_windows": []},
        {"feature_windows": [5, 5]},
        {"feature_windows": [21, 5]},
        {"feature_windows": [1, 5]},
        {"feature_windows": [True, 5]},
        {"ewma_decay": 0.0},
        {"ewma_decay": 1.0},
        {"random_seed": -1},
        {"random_seed": 2**32},
        {"price_field": "volume"},
        {"unexpected_field": True},
    ],
)
def test_invalid_requests(client, market_service, changes):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            **changes,
        },
    )

    assert response.status_code == 422, response.text

    assert response.json()["error"]["code"] == ("validation_error")

    market_service.assert_not_called()


def test_history_workload_limit(client, market_service):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "start": "1900-01-01",
        },
    )

    assert response.status_code == 422

    assert response.json()["error"]["code"] == ("workload_limit_exceeded")

    market_service.assert_not_called()


def test_insufficient_history(
    client,
    market_service,
    prices,
):
    market_service.return_value = prices.iloc[:50]

    response = client.post(URL, json=BASE_REQUEST)

    assert response.status_code == 422

    assert response.json()["error"]["code"] == ("insufficient_data")


def test_unknown_asset(client, market_service):
    market_service.side_effect = MarketDataNotFoundError("Private details")

    response = client.post(URL, json=BASE_REQUEST)

    assert response.status_code == 404

    assert response.json()["error"]["code"] == ("market_data_not_found")

    assert "Private details" not in response.text


def test_unexpected_error(client, market_service):
    market_service.side_effect = RuntimeError("Private details")

    response = client.post(URL, json=BASE_REQUEST)

    assert response.status_code == 500
    assert "Private details" not in response.text


def test_openapi_schema(client):
    schema = client.get("/openapi.json").json()

    operation = schema["paths"][URL]["post"]

    assert "requestBody" in operation

    for status_code in ["200", "404", "422", "503", "500"]:
        assert status_code in operation["responses"]
