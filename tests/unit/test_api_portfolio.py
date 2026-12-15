"""Tests for the historical portfolio optimization API."""

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from quantscope.analytics.exceptions import MarketDataNotFoundError
from quantscope.api.config import APISettings, get_api_settings
from quantscope.api.main import create_app
from quantscope.portfolio.service import (
    PortfolioConfig,
    analyze_portfolio,
)

URL = "/api/v1/portfolio/optimize"

BASE_REQUEST = {
    "symbols": ["SPY", "AAPL", "GLD"],
    "start": "2024-01-01",
    "end": "2025-01-01",
    "include_frontier": False,
}


@pytest.fixture
def prices():
    time = np.arange(60, dtype=float)

    returns = np.column_stack(
        [
            0.0007 + 0.012 * np.sin(time * 0.7),
            0.0012 + 0.019 * np.cos(time * 0.9),
            0.0004 + 0.008 * np.sin(time * 1.2),
        ]
    )

    values = 100.0 * np.exp(np.cumsum(returns, axis=0))

    return pd.DataFrame(
        values,
        columns=["SPY", "AAPL", "GLD"],
        index=pd.bdate_range(
            "2024-01-02",
            periods=60,
            name="date",
        ),
    )


@pytest.fixture
def market_service(monkeypatch, prices):
    def get_price_matrix(symbols, start, end, price_field):
        return prices.loc[:, symbols].copy()

    service = Mock(side_effect=get_price_matrix)

    monkeypatch.setattr(
        "quantscope.api.services.portfolio.get_price_matrix",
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


def test_equal_weight_portfolio(client):
    response = client.post(URL, json=BASE_REQUEST)

    assert response.status_code == 200, response.text

    payload = response.json()

    assert payload["method"] == "equal_weight"
    assert payload["asset_count"] == 3

    assert payload["price_observations"] == 60
    assert payload["return_observations"] == 59

    assert payload["optimization"] is None
    assert payload["frontier"] is None

    assert payload["in_sample_optimization"] is False
    assert payload["historical_research_only"] is True

    for weight in payload["weights"].values():
        assert weight == pytest.approx(1.0 / 3.0)


@pytest.mark.parametrize(
    "method",
    [
        "equal_weight",
        "minimum_variance",
        "maximum_sharpe",
    ],
)
def test_portfolio_engine_reconciliation(
    client,
    prices,
    method,
):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "method": method,
        },
    )

    assert response.status_code == 200, response.text

    payload = response.json()

    expected = analyze_portfolio(
        prices,
        PortfolioConfig(
            method=method,
            include_frontier=False,
        ),
    )

    np.testing.assert_allclose(
        [payload["weights"][symbol] for symbol in expected.weights.index],
        expected.weights.to_numpy(),
        atol=1e-10,
        rtol=1e-10,
    )

    assert payload["expected_portfolio_return"] == (
        pytest.approx(expected.expected_portfolio_return)
    )

    assert payload["expected_portfolio_volatility"] == (
        pytest.approx(expected.expected_portfolio_volatility)
    )


def test_custom_weight_portfolio(client):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "method": "custom_weight",
            "custom_weights": {
                "spy": 0.50,
                "aapl": 0.30,
                "gld": 0.20,
            },
        },
    )

    assert response.status_code == 200, response.text

    payload = response.json()

    assert payload["weights"] == pytest.approx(
        {
            "SPY": 0.50,
            "AAPL": 0.30,
            "GLD": 0.20,
        }
    )

    assert payload["capital_allocations"] == pytest.approx(
        {
            "SPY": 5000.0,
            "AAPL": 3000.0,
            "GLD": 2000.0,
        }
    )


def test_target_return_portfolio(client, prices):
    baseline = analyze_portfolio(
        prices,
        PortfolioConfig(include_frontier=False),
    )

    target = (baseline.minimum_feasible_return + baseline.maximum_feasible_return) / 2.0

    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "method": "target_return",
            "target_return": target,
        },
    )

    assert response.status_code == 200, response.text

    payload = response.json()

    assert payload["expected_portfolio_return"] == (pytest.approx(target, abs=1e-8))

    assert payload["optimization"]["method"] == ("target_return")


def test_efficient_frontier(client):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "method": "maximum_sharpe",
            "include_frontier": True,
            "frontier_points": 10,
        },
    )

    assert response.status_code == 200, response.text

    frontier = response.json()["frontier"]

    assert frontier is not None
    assert frontier["requested_points"] == 10
    assert 1 <= frontier["point_count"] <= 10

    assert len(frontier["points"]["values"]) == (frontier["point_count"])

    weights = np.asarray(frontier["weights"]["values"])

    np.testing.assert_allclose(
        weights.sum(axis=1),
        1.0,
        atol=1e-8,
    )


def test_constrained_portfolio(client):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "method": "minimum_variance",
            "constraints": {
                "min_weight": 0.10,
                "max_weight": 0.50,
            },
        },
    )

    assert response.status_code == 200, response.text

    weights = response.json()["weights"].values()

    assert all(0.10 - 1e-8 <= weight <= 0.50 + 1e-8 for weight in weights)


def test_symbol_normalization(client):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "symbols": [" spy ", "aapl", "GLD", "SPY"],
        },
    )

    assert response.status_code == 200

    assert response.json()["symbols"] == [
        "SPY",
        "AAPL",
        "GLD",
    ]


def test_custom_financial_configuration(
    client,
    market_service,
):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "strategy": "buy_and_hold",
            "initial_capital": 25000.0,
            "annual_risk_free_rate": 0.02,
            "confidence_level": 0.99,
            "price_field": "close",
            "expected_return_method": "exponential",
            "exponential_span": 20,
        },
    )

    assert response.status_code == 200, response.text

    payload = response.json()

    assert payload["strategy"] == "buy_and_hold"
    assert payload["initial_capital"] == 25000.0
    assert payload["annual_risk_free_rate"] == 0.02
    assert payload["confidence_level"] == 0.99
    assert payload["expected_return_method"] == "exponential"

    assert market_service.call_args.kwargs["price_field"] == "close"


def test_capital_reconciliation(client):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "initial_capital": 100000.0,
        },
    )

    assert response.status_code == 200

    payload = response.json()

    assert sum(payload["weights"].values()) == (pytest.approx(1.0))

    assert sum(payload["capital_allocations"].values()) == (pytest.approx(100000.0))


def test_risk_contribution_reconciliation(client):
    response = client.post(URL, json=BASE_REQUEST)

    assert response.status_code == 200

    summary = response.json()["asset_summary"]

    total = sum(asset["percentage_risk_contribution"] for asset in summary)

    assert total == pytest.approx(1.0)


@pytest.mark.parametrize(
    "changes",
    [
        {"symbols": []},
        {"symbols": ["INVALID SYMBOL"]},
        {"start": "2025-01-01"},
        {"method": "unknown"},
        {"strategy": "unknown"},
        {"initial_capital": 0.0},
        {"initial_capital": True},
        {"periods_per_year": 0},
        {"periods_per_year": True},
        {"confidence_level": 1.0},
        {"annual_risk_free_rate": -1.0},
        {"price_field": "volume"},
        {"expected_return_method": "unknown"},
        {"exponential_span": 1},
        {"frontier_points": 101},
        {"include_frontier": "true"},
        {"constraints": {"min_weight": -0.10}},
        {"constraints": {"max_weight": 1.10}},
        {
            "constraints": {
                "min_weight": 0.60,
                "max_weight": 0.50,
            },
        },
        {"constraints": {"max_weight": 0.20}},
        {"constraints": {"min_weight": 0.40}},
        {"method": "custom_weight"},
        {"method": "target_return"},
        {"target_return": 0.10},
        {"custom_weights": {"SPY": 1.0}},
        {
            "method": "custom_weight",
            "custom_weights": {
                "SPY": 0.50,
                "AAPL": 0.50,
            },
        },
        {
            "method": "custom_weight",
            "custom_weights": {
                "SPY": 0.30,
                "spy": 0.10,
                "AAPL": 0.30,
                "GLD": 0.30,
            },
        },
        {
            "method": "custom_weight",
            "custom_weights": {
                "SPY": 0.20,
                "AAPL": 0.20,
                "GLD": 0.20,
            },
        },
        {
            "method": "custom_weight",
            "custom_weights": {
                "SPY": -0.10,
                "AAPL": 0.60,
                "GLD": 0.50,
            },
        },
        {"unexpected_field": True},
    ],
)
def test_invalid_portfolio_requests(
    client,
    market_service,
    changes,
):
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


def test_asset_workload_limit(
    client,
    market_service,
):
    client.app.dependency_overrides[get_api_settings] = lambda: APISettings(
        _env_file=None,
        max_assets=2,
    )

    response = client.post(URL, json=BASE_REQUEST)

    assert response.status_code == 422

    assert response.json()["error"]["code"] == ("workload_limit_exceeded")

    market_service.assert_not_called()


def test_history_workload_limit(
    client,
    market_service,
):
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

    response = client.post(URL, json=BASE_REQUEST)

    assert response.status_code == 500

    assert response.json()["error"]["code"] == ("internal_error")

    assert "Private details" not in response.text


def test_portfolio_openapi_schema(client):
    schema = client.get("/openapi.json").json()

    operation = schema["paths"][URL]["post"]

    assert "requestBody" in operation

    for status_code in ["200", "404", "422", "503", "500"]:
        assert status_code in operation["responses"]


def test_historical_performance_response(client, prices):
    response = client.post(URL, json=BASE_REQUEST)

    assert response.status_code == 200, response.text

    payload = response.json()["performance"]

    expected = analyze_portfolio(
        prices,
        PortfolioConfig(include_frontier=False),
    ).performance

    assert payload["final_wealth"] == pytest.approx(expected.final_wealth)

    assert payload["total_return"] == pytest.approx(expected.total_return)

    assert payload["max_drawdown"] == pytest.approx(expected.max_drawdown)

    for name in [
        "returns",
        "wealth",
        "cumulative_returns",
        "drawdowns",
    ]:
        np.testing.assert_array_equal(
            [point["value"] for point in payload[name]],
            getattr(expected, name).to_numpy(),
        )


def test_portfolio_diversification_response(client, prices):
    response = client.post(URL, json=BASE_REQUEST)

    assert response.status_code == 200, response.text

    actual = response.json()["risk"]

    expected = analyze_portfolio(
        prices,
        PortfolioConfig(include_frontier=False),
    ).risk_contributions

    for name in [
        "portfolio_variance",
        "portfolio_volatility",
        "weighted_asset_volatility",
        "diversification_ratio",
        "concentration_index",
        "effective_asset_count",
        "largest_weight",
    ]:
        assert actual[name] == pytest.approx(getattr(expected, name))

    for symbol, value in expected.contributions["marginal_risk_contribution"].items():
        assert actual["marginal_risk_contributions"][symbol] == (pytest.approx(value))
