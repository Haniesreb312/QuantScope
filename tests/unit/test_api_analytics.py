"""Tests for the historical financial analytics API."""

from datetime import date
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from quantscope.analytics.exceptions import (
    AnalyticsCalculationError,
    InsufficientDataError,
    MarketDataNotFoundError,
)
from quantscope.analytics.service import (
    AnalyticsConfig,
    analyze_prices,
)
from quantscope.api.config import (
    APISettings,
    get_api_settings,
)
from quantscope.api.main import create_app
from quantscope.api.serialization import frame_to_matrix
from quantscope.database.exceptions import DatabaseConnectionError

URL = "/api/v1/analytics"

BASE_REQUEST = {
    "symbols": ["SPY", "AAPL"],
    "start": "2024-01-01",
    "end": "2025-01-01",
}

MATRIX_NAMES = [
    "prices",
    "simple_returns",
    "log_returns",
    "cumulative_returns",
    "wealth_index",
    "drawdowns",
    "covariance",
    "annualized_covariance",
    "pearson_correlation",
    "spearman_correlation",
]


@pytest.fixture
def prices():
    return pd.DataFrame(
        {
            "SPY": [
                100.0,
                103.0,
                101.0,
                105.0,
                102.0,
                107.0,
                104.0,
                110.0,
            ],
            "AAPL": [
                100.0,
                98.0,
                104.0,
                102.0,
                108.0,
                105.0,
                109.0,
                112.0,
            ],
        },
        index=pd.bdate_range(
            "2024-01-02",
            periods=8,
            name="date",
        ),
    )


@pytest.fixture
def market_service(monkeypatch, prices):
    def analyze_market(
        symbols,
        start,
        end,
        config,
    ):
        return analyze_prices(
            prices.loc[:, symbols],
            config,
        )

    service = Mock(side_effect=analyze_market)

    monkeypatch.setattr(
        "quantscope.api.services.analytics.analyze_market",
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

    application = create_app()

    application.dependency_overrides[get_api_settings] = lambda: APISettings(_env_file=None)

    with TestClient(
        application,
        raise_server_exceptions=False,
    ) as test_client:
        yield test_client

    get_api_settings.cache_clear()


def test_analytics_endpoint(client):
    response = client.post(
        URL,
        json=BASE_REQUEST,
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["symbols"] == ["SPY", "AAPL"]
    assert payload["asset_count"] == 2

    assert payload["price_observations"] == 8
    assert payload["return_observations"] == 7

    assert payload["historical_research_only"] is True

    assert payload["first_observation"] == "2024-01-02"
    assert payload["last_observation"] == "2024-01-11"


def test_default_analytics_configuration(
    client,
    market_service,
):
    response = client.post(
        URL,
        json=BASE_REQUEST,
    )

    assert response.status_code == 200

    market_service.assert_called_once_with(
        symbols=["SPY", "AAPL"],
        start=date(2024, 1, 1),
        end=date(2025, 1, 1),
        config=AnalyticsConfig(),
    )


def test_custom_configuration(
    client,
    market_service,
):
    request = {
        **BASE_REQUEST,
        "price_field": "close",
        "periods_per_year": 250,
        "annual_risk_free_rate": 0.04,
        "confidence_level": 0.99,
        "initial_investment": 25000.0,
    }

    response = client.post(
        URL,
        json=request,
    )

    assert response.status_code == 200

    expected = AnalyticsConfig(
        price_field="close",
        periods_per_year=250,
        annual_risk_free_rate=0.04,
        confidence_level=0.99,
        initial_investment=25000.0,
    )

    assert market_service.call_args.kwargs["config"] == expected

    payload = response.json()

    assert payload["price_field"] == "close"
    assert payload["periods_per_year"] == 250
    assert payload["annual_risk_free_rate"] == 0.04
    assert payload["confidence_level"] == 0.99
    assert payload["initial_investment"] == 25000.0


def test_symbol_normalization(client):
    request = {
        **BASE_REQUEST,
        "symbols": [" spy ", "aapl", "SPY"],
    }

    response = client.post(
        URL,
        json=request,
    )

    assert response.status_code == 200

    assert response.json()["symbols"] == [
        "SPY",
        "AAPL",
    ]


def test_requested_asset_order(client):
    request = {
        **BASE_REQUEST,
        "symbols": ["AAPL", "SPY"],
    }

    response = client.post(
        URL,
        json=request,
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["symbols"] == ["AAPL", "SPY"]

    assert payload["prices"]["columns"] == [
        "AAPL",
        "SPY",
    ]

    assert [item["symbol"] for item in payload["summary"]] == ["AAPL", "SPY"]


def test_single_asset_analysis(client):
    request = {
        **BASE_REQUEST,
        "symbols": ["SPY"],
    }

    response = client.post(
        URL,
        json=request,
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["asset_count"] == 1

    assert len(payload["summary"]) == 1

    assert payload["pearson_correlation"]["values"][0][0] == (pytest.approx(1.0))


def test_financial_summary_reconciliation(client, prices):
    response = client.post(
        URL,
        json=BASE_REQUEST,
    )

    assert response.status_code == 200

    actual = pd.DataFrame(response.json()["summary"]).set_index("symbol")

    expected = analyze_prices(prices).summary

    assert set(actual.columns) == set(expected.columns)

    for column in expected.columns:
        np.testing.assert_array_equal(
            actual[column].to_numpy(),
            expected[column].to_numpy(),
        )


@pytest.mark.parametrize(
    "matrix_name",
    MATRIX_NAMES,
)
def test_financial_matrix_reconciliation(
    client,
    prices,
    matrix_name,
):
    response = client.post(
        URL,
        json=BASE_REQUEST,
    )

    assert response.status_code == 200

    result = analyze_prices(prices)

    expected = frame_to_matrix(getattr(result, matrix_name))

    actual = response.json()[matrix_name]

    assert actual["index"] == expected["index"]
    assert actual["columns"] == expected["columns"]

    np.testing.assert_array_equal(
        np.asarray(actual["values"], dtype="float64"),
        np.asarray(expected["values"], dtype="float64"),
    )


def test_final_wealth_reconciliation(client):
    response = client.post(
        URL,
        json=BASE_REQUEST,
    )

    assert response.status_code == 200

    payload = response.json()

    final_values = payload["wealth_index"]["values"][-1]

    assert payload["summary"][0]["final_wealth"] == (final_values[0])

    assert payload["summary"][1]["final_wealth"] == (final_values[1])


def test_custom_initial_investment(client):
    request = {
        **BASE_REQUEST,
        "initial_investment": 20000.0,
    }

    response = client.post(
        URL,
        json=request,
    )

    assert response.status_code == 200

    values = response.json()["wealth_index"]["values"]

    assert values[0] == [20000.0, 20000.0]


@pytest.mark.parametrize(
    "changes",
    [
        {"symbols": []},
        {"symbols": "SPY"},
        {"symbols": [123]},
        {"symbols": ["INVALID SYMBOL"]},
        {"start": "invalid"},
        {"start": "2025-01-01"},
        {"start": "2026-01-01"},
        {"price_field": "volume"},
        {"periods_per_year": 0},
        {"periods_per_year": 366},
        {"annual_risk_free_rate": -1.0},
        {"annual_risk_free_rate": 1.01},
        {"confidence_level": 0.0},
        {"confidence_level": 1.0},
        {"initial_investment": 0.0},
        {"initial_investment": -100.0},
        {"initial_investment": 1_000_000_001.0},
        {"unexpected_field": True},
    ],
)
def test_invalid_analytics_requests(
    client,
    market_service,
    changes,
):
    request = {
        **BASE_REQUEST,
        **changes,
    }

    response = client.post(
        URL,
        json=request,
    )

    assert response.status_code == 422

    assert response.json()["error"]["code"] == ("validation_error")

    market_service.assert_not_called()


def test_missing_request_body(
    client,
    market_service,
):
    response = client.post(URL)

    assert response.status_code == 422

    market_service.assert_not_called()


def test_missing_required_date(
    client,
    market_service,
):
    response = client.post(
        URL,
        json={
            "symbols": ["SPY"],
            "start": "2024-01-01",
        },
    )

    assert response.status_code == 422

    market_service.assert_not_called()


def test_malformed_json(
    client,
    market_service,
):
    response = client.post(
        URL,
        content="{invalid JSON",
        headers={
            "Content-Type": "application/json",
        },
    )

    assert response.status_code == 422

    market_service.assert_not_called()


def test_asset_workload_limit(
    client,
    market_service,
):
    client.app.dependency_overrides[get_api_settings] = lambda: APISettings(
        _env_file=None,
        max_assets=1,
    )

    response = client.post(
        URL,
        json=BASE_REQUEST,
    )

    assert response.status_code == 422

    assert response.json()["error"]["code"] == ("workload_limit_exceeded")

    market_service.assert_not_called()


def test_history_workload_limit(
    client,
    market_service,
):
    request = {
        **BASE_REQUEST,
        "start": "1900-01-01",
    }

    response = client.post(
        URL,
        json=request,
    )

    assert response.status_code == 422

    assert response.json()["error"]["code"] == ("workload_limit_exceeded")

    market_service.assert_not_called()


@pytest.mark.parametrize(
    ("exception", "status_code", "code"),
    [
        (
            MarketDataNotFoundError("Private details"),
            404,
            "market_data_not_found",
        ),
        (
            InsufficientDataError("Private details"),
            422,
            "insufficient_data",
        ),
        (
            AnalyticsCalculationError("Private details"),
            422,
            "calculation_failed",
        ),
        (
            DatabaseConnectionError("Private details"),
            503,
            "database_unavailable",
        ),
        (
            RuntimeError("Private details"),
            500,
            "internal_error",
        ),
    ],
)
def test_financial_error_mapping(
    client,
    market_service,
    exception,
    status_code,
    code,
):
    market_service.side_effect = exception

    response = client.post(
        URL,
        json=BASE_REQUEST,
    )

    assert response.status_code == status_code

    assert response.json()["error"]["code"] == code

    assert "Private details" not in response.text


def test_analytics_openapi_schema(client):
    schema = client.get("/openapi.json").json()

    operation = schema["paths"][URL]["post"]

    assert "requestBody" in operation

    responses = operation["responses"]

    for status_code in [
        "200",
        "404",
        "422",
        "503",
        "500",
    ]:
        assert status_code in responses
