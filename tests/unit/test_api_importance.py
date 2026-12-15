"""Tests for historical model interpretation endpoints."""

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from quantscope.analytics.exceptions import MarketDataNotFoundError
from quantscope.api.config import get_api_settings
from quantscope.api.main import create_app

URL = "/api/v1/ml/importance"

BASE_REQUEST = {
    "symbol": "SPY",
    "start": "2020-01-01",
    "end": "2025-01-01",
    "repeats": 1,
}


@pytest.fixture
def prices():
    time = np.arange(1000, dtype=float)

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
            periods=len(time),
        ),
    )


@pytest.fixture
def market_service(monkeypatch, prices):
    service = Mock(return_value=prices.copy())

    monkeypatch.setattr(
        "quantscope.api.services.importance.get_price_matrix",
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


@pytest.mark.parametrize(
    "model",
    [
        "ridge",
        "random_forest",
        "gradient_boosting",
    ],
)
def test_feature_importance_models(client, model):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "model": model,
        },
    )

    assert response.status_code == 200, response.text

    payload = response.json()

    assert payload["model"] == model
    assert payload["feature_count"] == 20

    assert len(payload["permutation_importance"]) == 20

    assert payload["evaluation_partition"] == "validation"
    assert payload["reserved_test_used"] is False
    assert payload["causal_interpretation"] is False

    assert payload["training_target_end"] < payload["validation_start"]

    assert payload["original_validation_rmse"] >= 0.0

    if model == "gradient_boosting":
        assert payload["native_importance"] is None
        assert payload["native_importance_available"] is False

    else:
        assert len(payload["native_importance"]) == 20
        assert payload["native_importance_available"] is True


def test_permutation_importance_order(client):
    response = client.post(URL, json=BASE_REQUEST)

    assert response.status_code == 200, response.text

    records = response.json()["permutation_importance"]

    values = [record["importance_mean"] for record in records]

    assert values == sorted(values, reverse=True)

    assert np.isfinite(values).all()


def test_training_window(client):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "training_window": 252,
        },
    )

    assert response.status_code == 200, response.text

    assert response.json()["training_samples"] == 252


def test_symbol_normalization(client):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "symbol": " spy ",
        },
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["symbol"] == "SPY"
    assert payload["configuration"]["symbol"] == "SPY"


def test_reproducibility(client):
    first = client.post(URL, json=BASE_REQUEST)
    second = client.post(URL, json=BASE_REQUEST)

    assert first.status_code == 200
    assert second.status_code == 200

    assert first.json() == second.json()


@pytest.mark.parametrize(
    "changes",
    [
        {"symbol": ""},
        {"symbol": "INVALID SYMBOL"},
        {"model": "ewma"},
        {"model": "unknown"},
        {"forecast_horizon": 0},
        {"forecast_horizon": 10},
        {"training_window": 125},
        {"training_window": 1009},
        {"training_window": True},
        {"repeats": 0},
        {"repeats": 6},
        {"repeats": True},
        {"random_seed": -1},
        {"random_seed": 2**32},
        {"price_field": "volume"},
        {"start": "2025-01-01"},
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


def test_insufficient_history(client, market_service, prices):
    market_service.return_value = prices.iloc[:100]

    response = client.post(URL, json=BASE_REQUEST)

    assert response.status_code == 422

    assert response.json()["error"]["code"] == ("insufficient_data")


def test_insufficient_purged_partitions(
    client,
    market_service,
    prices,
):
    market_service.return_value = prices.iloc[:500]

    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "forecast_horizon": 63,
        },
    )

    assert response.status_code == 422

    assert response.json()["error"]["code"] == ("insufficient_data")


def test_observation_limit(client, market_service):
    market_service.return_value = pd.DataFrame(
        {"SPY": np.linspace(100.0, 200.0, 2001)},
        index=pd.bdate_range(
            "2020-01-02",
            periods=2001,
        ),
    )

    response = client.post(URL, json=BASE_REQUEST)

    assert response.status_code == 422

    assert response.json()["error"]["code"] == ("workload_limit_exceeded")


def test_unknown_asset(client, market_service):
    market_service.side_effect = MarketDataNotFoundError("Private details")

    response = client.post(URL, json=BASE_REQUEST)

    assert response.status_code == 404

    assert response.json()["error"]["code"] == ("market_data_not_found")


def test_openapi_schema(client):
    schema = client.get("/openapi.json").json()

    operation = schema["paths"][URL]["post"]

    assert "requestBody" in operation

    for status_code in ["200", "404", "422", "503", "500"]:
        assert status_code in operation["responses"]
