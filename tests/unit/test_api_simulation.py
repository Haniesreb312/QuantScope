"""Tests for the Monte Carlo simulation API."""

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from quantscope.analytics.exceptions import MarketDataNotFoundError
from quantscope.api.config import APISettings, get_api_settings
from quantscope.api.main import create_app
from quantscope.simulation.config import SimulationConfig
from quantscope.simulation.service import simulate_portfolio

URL = "/api/v1/simulation"

BASE_REQUEST = {
    "symbols": ["SPY", "AAPL", "GLD"],
    "start": "2024-01-01",
    "end": "2025-01-01",
    "num_simulations": 100,
    "horizon": 21,
    "seed": 42,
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

    return pd.DataFrame(
        100.0 * np.exp(np.cumsum(returns, axis=0)),
        columns=["SPY", "AAPL", "GLD"],
        index=pd.bdate_range(
            "2024-01-02",
            periods=60,
        ),
    )


@pytest.fixture
def market_service(monkeypatch, prices):
    def get_price_matrix(symbols, start, end, price_field):
        return prices.loc[:, symbols].copy()

    service = Mock(side_effect=get_price_matrix)

    monkeypatch.setattr(
        "quantscope.api.services.simulation.get_price_matrix",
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


@pytest.mark.parametrize(
    "method",
    ["gbm", "historical_bootstrap"],
)
def test_simulation_engine_reconciliation(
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

    direct = simulate_portfolio(
        prices,
        SimulationConfig(
            method=method,
            num_simulations=100,
            horizon=21,
            seed=42,
        ),
    )

    for field, value in payload["statistics"].items():
        assert value == pytest.approx(getattr(direct.statistics, field))

    for field, value in payload["risk"].items():
        assert value == pytest.approx(getattr(direct.risk, field))

    np.testing.assert_array_equal(
        payload["wealth_percentiles"]["values"],
        direct.statistics.wealth_percentiles.to_numpy(),
    )

    np.testing.assert_array_equal(
        payload["mean_wealth_path"],
        direct.statistics.mean_wealth_path.to_numpy(),
    )


def test_response_dimensions(client):
    response = client.post(URL, json=BASE_REQUEST)

    assert response.status_code == 200, response.text

    payload = response.json()

    assert payload["asset_count"] == 3
    assert payload["simulation_count"] == 100
    assert payload["horizon"] == 21

    assert payload["historical_price_observations"] == 60
    assert payload["historical_return_observations"] == 59

    assert len(payload["wealth_percentiles"]["values"]) == 22
    assert len(payload["mean_wealth_path"]) == 22

    assert len(payload["terminal_wealth_histogram"]) == 40

    assert "wealth_paths" not in payload
    assert payload["hypothetical_simulation"] is True


def test_reproducibility(client):
    first = client.post(URL, json=BASE_REQUEST)
    second = client.post(URL, json=BASE_REQUEST)

    assert first.status_code == 200
    assert second.status_code == 200

    assert first.json() == second.json()


def test_generated_seed(client):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "seed": None,
        },
    )

    assert response.status_code == 200, response.text

    seed = response.json()["effective_seed"]

    assert isinstance(seed, str)
    assert 0 <= int(seed) <= 2**64 - 1


@pytest.mark.parametrize(
    "scenario",
    [
        "baseline",
        "bull_market",
        "bear_market",
        "high_volatility",
        "severe_stress",
    ],
)
def test_predefined_scenarios(client, scenario):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "scenario": scenario,
        },
    )

    assert response.status_code == 200, response.text

    payload = response.json()

    assert payload["scenario"]["name"] == scenario

    assert payload["scenario"]["is_baseline"] == (scenario == "baseline")


def test_custom_scenario(client):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "custom_scenario": {
                "name": "custom_stress",
                "annual_log_drift_adjustment": -0.25,
                "volatility_multiplier": 1.8,
            },
        },
    )

    assert response.status_code == 200, response.text

    scenario = response.json()["scenario"]

    assert scenario["name"] == "custom_stress"
    assert scenario["annual_log_drift_adjustment"] == -0.25
    assert scenario["volatility_multiplier"] == 1.8


def test_custom_weights(client):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "weights": {
                "spy": 0.50,
                "AAPL": 0.30,
                "GLD": 0.20,
            },
        },
    )

    assert response.status_code == 200, response.text

    payload = response.json()

    assert payload["allocation_method"] == "custom_weight"

    assert payload["weights"] == pytest.approx(
        {
            "SPY": 0.50,
            "AAPL": 0.30,
            "GLD": 0.20,
        }
    )


@pytest.mark.parametrize(
    "method",
    ["minimum_variance", "maximum_sharpe"],
)
def test_optimized_allocations(client, method):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "allocation": {
                "method": method,
                "constraints": {"max_weight": 0.60},
            },
        },
    )

    assert response.status_code == 200, response.text

    payload = response.json()

    assert payload["allocation_method"] == method

    assert sum(payload["weights"].values()) == (pytest.approx(1.0))

    assert max(payload["weights"].values()) <= 0.60 + 1e-8


def test_buy_and_hold(client):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "strategy": "buy_and_hold",
        },
    )

    assert response.status_code == 200, response.text

    assert response.json()["strategy"] == "buy_and_hold"


def test_histogram_reconciliation(client):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "histogram_bins": 15,
        },
    )

    assert response.status_code == 200

    histogram = response.json()["terminal_wealth_histogram"]

    assert len(histogram) == 15

    assert sum(row["count"] for row in histogram) == 100


def test_single_simulation_optional_statistics(client):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "num_simulations": 1,
        },
    )

    assert response.status_code == 200, response.text

    stats = response.json()["statistics"]

    assert stats["terminal_wealth_std"] is None
    assert stats["terminal_return_std"] is None
    assert stats["wealth_standard_error"] is None
    assert stats["return_standard_error"] is None


@pytest.mark.parametrize(
    "changes",
    [
        {"symbols": []},
        {"symbols": ["INVALID SYMBOL"]},
        {"start": "2025-01-01"},
        {"method": "unsupported"},
        {"strategy": "unsupported"},
        {"num_simulations": 0},
        {"num_simulations": True},
        {"horizon": 0},
        {"horizon": True},
        {"initial_capital": 0.0},
        {"initial_capital": True},
        {"confidence_level": 1.0},
        {"target_return": -1.01},
        {"seed": -1},
        {"seed": True},
        {"seed": 2**53},
        {"batch_size": 0},
        {"price_field": "volume"},
        {"scenario": "unknown"},
        {"histogram_bins": 101},
        {"custom_scenario": {"volatility_multiplier": 6.0}},
        {
            "scenario": "bear_market",
            "custom_scenario": {"volatility_multiplier": 2.0},
        },
        {"weights": {}},
        {"weights": {"SPY": 1.0}},
        {
            "weights": {
                "SPY": 0.20,
                "spy": 0.20,
                "AAPL": 0.30,
                "GLD": 0.30,
            },
        },
        {
            "weights": {
                "SPY": 0.20,
                "AAPL": 0.20,
                "GLD": 0.20,
            },
        },
        {
            "weights": {
                "SPY": 0.40,
                "AAPL": 0.30,
                "GLD": 0.30,
            },
            "allocation": {"method": "minimum_variance"},
        },
        {"allocation": {"method": "target_return"}},
        {
            "allocation": {
                "method": "minimum_variance",
                "constraints": {"max_weight": 0.10},
            },
        },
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


@pytest.mark.parametrize(
    "changes",
    [
        {"num_simulations": 10_001},
        {"horizon": 253},
        {"symbols": ["SPY"] * 16},
        {"start": "1900-01-01"},
    ],
)
def test_api_workload_limits(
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

    assert response.status_code == 422

    assert response.json()["error"]["code"] == ("workload_limit_exceeded")

    market_service.assert_not_called()


def test_combined_engine_workload_limit(
    client,
    market_service,
):
    client.app.dependency_overrides[get_api_settings] = lambda: APISettings(
        _env_file=None,
        max_simulation_paths=100_000,
        max_simulation_horizon=2520,
    )

    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "num_simulations": 100_000,
            "horizon": 2520,
        },
    )

    assert response.status_code == 422

    assert response.json()["error"]["code"] == ("workload_limit_exceeded")

    market_service.assert_not_called()


def test_unknown_asset(client, market_service):
    market_service.side_effect = MarketDataNotFoundError("Private details")

    response = client.post(URL, json=BASE_REQUEST)

    assert response.status_code == 404

    assert response.json()["error"]["code"] == ("market_data_not_found")

    assert "Private details" not in response.text


def test_openapi_schema(client):
    schema = client.get("/openapi.json").json()

    operation = schema["paths"][URL]["post"]

    assert "requestBody" in operation

    for status_code in ["200", "404", "422", "503", "500"]:
        assert status_code in operation["responses"]


def test_full_range_string_seed(client):
    seed = str(2**64 - 1)

    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "seed": seed,
        },
    )

    assert response.status_code == 200, response.text

    payload = response.json()

    assert payload["effective_seed"] == seed
    assert payload["requested_seed"] == seed


def test_generated_seed_round_trip(client):
    original = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "seed": None,
        },
    )

    assert original.status_code == 200, original.text

    original_payload = original.json()

    repeated = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "seed": original_payload["effective_seed"],
        },
    )

    assert repeated.status_code == 200, repeated.text

    repeated_payload = repeated.json()

    original_payload.pop("requested_seed")
    repeated_payload.pop("requested_seed")

    assert repeated_payload == original_payload


@pytest.mark.parametrize(
    "seed",
    [
        "",
        "-1",
        "+42",
        "42.5",
        " 42",
        "abc",
        "４２",
        str(2**64),
        "0" * 21,
        True,
        42.5,
    ],
)
def test_invalid_string_seeds(client, market_service, seed):
    response = client.post(
        URL,
        json={
            **BASE_REQUEST,
            "seed": seed,
        },
    )

    assert response.status_code == 422

    market_service.assert_not_called()
