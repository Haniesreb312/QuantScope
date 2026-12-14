"""Tests for chronological historical backtesting endpoints."""

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from quantscope.analytics.exceptions import MarketDataNotFoundError
from quantscope.api.config import get_api_settings
from quantscope.api.main import create_app
from quantscope.api.serialization import to_json_safe
from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.service import run_backtest

URL = "/api/v1/backtesting"

BASE_REQUEST = {
    "symbols": ["SPY", "AAPL", "GLD"],
    "start": "2020-01-01",
    "end": "2022-01-01",
}


@pytest.fixture
def prices():
    time = np.arange(300, dtype=float)

    returns = np.column_stack(
        [
            0.0010 + 0.009 * np.sin(time * 0.7),
            0.0015 + 0.015 * np.cos(time * 0.9),
            0.0008 + 0.006 * np.sin(time * 1.2),
            0.0006 + 0.007 * np.cos(time * 0.5),
        ]
    )

    return pd.DataFrame(
        100.0 * np.exp(np.cumsum(returns, axis=0)),
        columns=["SPY", "AAPL", "GLD", "TLT"],
        index=pd.bdate_range(
            "2020-01-02",
            periods=300,
        ),
    )


@pytest.fixture
def market_service(monkeypatch, prices):
    def get_price_matrix(symbols, start, end, price_field):
        return prices.loc[:, symbols].copy()

    service = Mock(side_effect=get_price_matrix)

    monkeypatch.setattr(
        "quantscope.api.services.backtesting.get_price_matrix",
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
    "method",
    ["equal_weight", "minimum_variance", "maximum_sharpe"],
)
def test_engine_reconciliation(client, prices, method):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "method": method,
        },
    )

    assert response.status_code == 200, response.text

    actual = response.json()["summary"]

    expected = run_backtest(
        prices.loc[:, BASE_REQUEST["symbols"]],
        BacktestConfig(method=method),
    ).summary()

    for field, value in to_json_safe(expected).items():
        if isinstance(value, float):
            assert actual[field] == pytest.approx(value)
        else:
            assert actual[field] == value


def test_custom_weights(client):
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
            "include_details": True,
        },
    )

    assert response.status_code == 200, response.text

    payload = response.json()

    for allocation in payload["details"]["allocations"]:
        assert allocation["weights"] == pytest.approx(
            {
                "SPY": 0.50,
                "AAPL": 0.30,
                "GLD": 0.20,
            }
        )


def test_buy_and_hold(client):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "rebalance_frequency": "never",
        },
    )

    assert response.status_code == 200

    summary = response.json()["summary"]

    assert summary["allocation_count"] == 1
    assert summary["rebalance_count"] == 0


def test_expanding_window(client):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "window_type": "expanding",
        },
    )

    assert response.status_code == 200

    assert response.json()["summary"]["window_type"] == ("expanding")


@pytest.mark.parametrize(
    "benchmark",
    ["SPY", "TLT"],
)
def test_benchmark_comparison(client, benchmark):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "benchmark_symbol": benchmark,
        },
    )

    assert response.status_code == 200, response.text

    payload = response.json()

    assert payload["summary"]["benchmark_name"] == benchmark
    assert payload["summary"]["benchmark_final_wealth"] > 0
    assert payload["summary"]["asset_count"] == 3


def test_no_benchmark(client):
    response = client.post(URL, json=BASE_REQUEST)

    assert response.status_code == 200

    assert response.json()["summary"]["benchmark_name"] is None


def test_optional_details(client):
    response = client.post(URL, json=BASE_REQUEST)

    assert response.status_code == 200
    assert response.json()["details"] is None


def test_detailed_response(client):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "include_details": True,
        },
    )

    assert response.status_code == 200, response.text

    payload = response.json()

    details = payload["details"]
    summary = payload["summary"]

    assert len(details["allocations"]) == summary["allocation_count"]

    assert len(details["transactions"]) == summary["allocation_count"]

    assert details["walk_forward"]["fold_count"] == (summary["walk_forward_fold_count"])

    for allocation in details["allocations"]:
        assert (
            allocation["training_end_date"]
            <= allocation["signal_date"]
            < allocation["execution_date"]
        )

        assert sum(allocation["weights"].values()) == (pytest.approx(1.0))

    assert sum(row["transaction_cost"] for row in details["transactions"]) == pytest.approx(
        summary["total_transaction_cost"]
    )

    assert details["walk_forward"]["final_wealth"] == (pytest.approx(summary["final_wealth"]))


def test_zero_transaction_costs(client):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "transaction_cost_bps": 0.0,
        },
    )

    assert response.status_code == 200

    assert response.json()["summary"]["total_transaction_cost"] == 0.0


def test_symbol_normalization(client):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "symbols": ["spy", "aapl", "GLD", "SPY"],
            "benchmark_symbol": " tlt ",
        },
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["symbols"] == ["SPY", "AAPL", "GLD"]
    assert payload["benchmark_symbol"] == "TLT"


@pytest.mark.parametrize(
    "changes",
    [
        {"symbols": []},
        {"symbols": ["INVALID SYMBOL"]},
        {"method": "unsupported"},
        {"window_type": "unsupported"},
        {"lookback": 0},
        {"lookback": 30},
        {"lookback": True},
        {"execution_delay": 0},
        {"execution_delay": True},
        {"rebalance_frequency": "unsupported"},
        {"transaction_cost_bps": -1.0},
        {"transaction_cost_bps": 10000.0},
        {"initial_capital": 0.0},
        {"initial_capital": True},
        {"confidence_level": 1.0},
        {"constraints": {"max_weight": 0.10}},
        {"method": "custom_weight"},
        {"method": "target_return"},
        {"target_return": 0.10},
        {"fallback_policy": "unsupported"},
        {"fallback_policy": "minimum_variance"},
        {"custom_weights": {"SPY": 1.0}},
        {
            "method": "custom_weight",
            "custom_weights": {"SPY": 1.0},
        },
        {
            "method": "custom_weight",
            "custom_weights": {
                "SPY": 0.20,
                "spy": 0.20,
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
        {"benchmark_symbol": "INVALID SYMBOL"},
        {"start": "2022-01-01"},
        {"price_field": "volume"},
        {"include_details": "true"},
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


def test_insufficient_history(
    client,
    market_service,
    prices,
):
    market_service.side_effect = None

    market_service.return_value = prices.loc[
        :,
        BASE_REQUEST["symbols"],
    ].iloc[:30]

    response = client.post(URL, json=BASE_REQUEST)

    assert response.status_code == 422

    assert response.json()["error"]["code"] == ("insufficient_data")


def test_unknown_asset(client, market_service):
    market_service.side_effect = MarketDataNotFoundError("Private details")

    response = client.post(URL, json=BASE_REQUEST)

    assert response.status_code == 404

    assert response.json()["error"]["code"] == ("market_data_not_found")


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


def test_openapi_schema(client):
    schema = client.get("/openapi.json").json()

    operation = schema["paths"][URL]["post"]

    assert "requestBody" in operation

    for status_code in ["200", "404", "422", "503", "500"]:
        assert status_code in operation["responses"]
