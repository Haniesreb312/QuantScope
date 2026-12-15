"""Tests for the historical ML research API."""

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from quantscope.analytics.exceptions import MarketDataNotFoundError
from quantscope.api.config import get_api_settings
from quantscope.api.main import create_app

URL = "/api/v1/ml/research"

BASE_REQUEST = {
    "symbol": "SPY",
    "start": "2020-01-01",
    "end": "2025-01-01",
}


@pytest.fixture
def prices():
    time = np.arange(1258, dtype=float)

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
        "quantscope.api.services.research.get_price_matrix",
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


def test_research_experiment(client):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "symbol": " spy ",
            "retrain_interval": 126,
        },
    )

    assert response.status_code == 200, response.text

    payload = response.json()
    summary = payload["summary"]

    assert payload["configuration"]["symbol"] == "SPY"

    assert summary["candidate_count"] == 18

    assert len(payload["validation_candidates"]) == 18

    assert summary["test_rmse"] >= 0.0

    assert summary["baseline_test_rmse"] >= 0.0

    assert payload["historical_research_only"] is True

    assert payload["chronological_evaluation"] is True

    assert payload["live_forecast"] is False

    assert payload["selection_metric"] == "rmse"

    assert len(payload["test_actual"]["values"]) == (summary["test_observations"])

    assert payload["test_actual"]["index"] == payload["test_forecasts"]["index"]

    assert "selected" in payload["test_forecasts"]["columns"]

    assert "validation_selected_baseline" in payload["test_forecasts"]["columns"]

    for record in payload["test_training_history"]:
        assert record["training_target_end"] < record["prediction_start"]


@pytest.mark.parametrize(
    "changes",
    [
        {"symbol": ""},
        {"symbol": "INVALID SYMBOL"},
        {"start": "invalid"},
        {"start": "2025-01-01"},
        {"forecast_horizon": 0},
        {"forecast_horizon": 10},
        {"forecast_horizon": 252},
        {"price_field": "volume"},
        {"retrain_interval": 1},
        {"retrain_interval": 127},
        {"retrain_interval": True},
        {"rolling_train_samples": 125},
        {"rolling_train_samples": 1009},
        {"rolling_train_samples": True},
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


def test_insufficient_observations(
    client,
    market_service,
    prices,
):
    market_service.return_value = prices.iloc[:100]

    response = client.post(
        URL,
        json=BASE_REQUEST,
    )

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


def test_observation_workload_limit(
    client,
    market_service,
):
    market_service.return_value = pd.DataFrame(
        {
            "SPY": np.linspace(
                100.0,
                200.0,
                2001,
            )
        },
        index=pd.bdate_range(
            "2020-01-02",
            periods=2001,
        ),
    )

    response = client.post(
        URL,
        json=BASE_REQUEST,
    )

    assert response.status_code == 422

    assert response.json()["error"]["code"] == ("workload_limit_exceeded")


def test_unknown_asset(client, market_service):
    market_service.side_effect = MarketDataNotFoundError("Private details")

    response = client.post(
        URL,
        json=BASE_REQUEST,
    )

    assert response.status_code == 404

    assert response.json()["error"]["code"] == ("market_data_not_found")

    assert "Private details" not in response.text


def test_unexpected_error(client, market_service):
    market_service.side_effect = RuntimeError("Private details")

    response = client.post(
        URL,
        json=BASE_REQUEST,
    )

    assert response.status_code == 500

    assert "Private details" not in response.text


def test_openapi_schema(client):
    schema = client.get("/openapi.json").json()

    operation = schema["paths"][URL]["post"]

    assert "requestBody" in operation

    for status_code in ["200", "404", "422", "503", "500"]:
        assert status_code in operation["responses"]
