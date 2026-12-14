"""Tests for financial asset and market data endpoints."""

from datetime import date
from unittest.mock import Mock

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError

from quantscope.analytics.exceptions import (
    AnalyticsError,
    MarketDataNotFoundError,
)
from quantscope.api.config import (
    APISettings,
    get_api_settings,
)
from quantscope.api.main import create_app
from quantscope.api.schemas.market import AssetResponse

START = "2024-01-01"
END = "2025-01-01"

ASSETS_URL = "/api/v1/assets"
PRICES_URL = "/api/v1/market/prices"


@pytest.fixture
def asset():
    return AssetResponse(
        symbol="SPY",
        name="SPDR S&P 500 ETF Trust",
        asset_type="etf",
        sector="Broad Market",
        currency="USD",
        observation_count=2,
        first_date=date(2024, 1, 2),
        last_date=date(2024, 1, 3),
    )


@pytest.fixture
def historical_data():
    return pd.DataFrame(
        {
            "symbol": ["SPY", "SPY"],
            "date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "open": [100.0, 101.0],
            "high": [102.0, 104.0],
            "low": [99.0, 100.0],
            "close": [101.0, 103.0],
            "adjusted_close": [100.5, 102.5],
            "volume": [1000, 2000],
            "dividends": [0.0, 0.5],
            "stock_splits": [0.0, 0.0],
            "currency": ["USD", "USD"],
            "source": ["synthetic_test", "synthetic_test"],
        }
    )


@pytest.fixture
def client(monkeypatch, asset, historical_data):
    get_api_settings.cache_clear()

    monkeypatch.setattr(
        "quantscope.api.main.dispose_engine",
        Mock(),
    )

    monkeypatch.setattr(
        "quantscope.api.routes.assets.list_assets",
        Mock(return_value=[asset]),
    )

    monkeypatch.setattr(
        "quantscope.api.routes.market.get_historical_data",
        Mock(return_value=historical_data),
    )

    with TestClient(
        create_app(),
        raise_server_exceptions=False,
    ) as test_client:
        yield test_client

    get_api_settings.cache_clear()


def make_params(symbols=None, start=START, end=END):
    return {
        "symbols": symbols or ["SPY"],
        "start": start,
        "end": end,
    }


def test_list_assets(client):
    response = client.get(ASSETS_URL)

    assert response.status_code == 200

    payload = response.json()

    assert payload["count"] == 1
    assert payload["assets"][0]["symbol"] == "SPY"


def test_asset_metadata(client):
    response = client.get(f"{ASSETS_URL}/SPY")

    assert response.status_code == 200

    payload = response.json()

    assert payload["symbol"] == "SPY"
    assert payload["currency"] == "USD"
    assert payload["observation_count"] == 2

    assert payload["first_date"] == "2024-01-02"
    assert payload["last_date"] == "2024-01-03"


def test_asset_symbol_normalization(client, monkeypatch, asset):
    service = Mock(return_value=[asset])

    monkeypatch.setattr(
        "quantscope.api.routes.assets.list_assets",
        service,
    )

    response = client.get(f"{ASSETS_URL}/spy")

    assert response.status_code == 200

    service.assert_called_once_with("SPY")


def test_empty_asset_list(client, monkeypatch):
    monkeypatch.setattr(
        "quantscope.api.routes.assets.list_assets",
        Mock(return_value=[]),
    )

    response = client.get(ASSETS_URL)

    assert response.status_code == 200

    assert response.json() == {
        "count": 0,
        "assets": [],
    }


def test_unknown_asset(client, monkeypatch):
    monkeypatch.setattr(
        "quantscope.api.routes.assets.list_assets",
        Mock(return_value=[]),
    )

    response = client.get(f"{ASSETS_URL}/UNKNOWN")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_invalid_asset_symbol(client, monkeypatch):
    service = Mock()

    monkeypatch.setattr(
        "quantscope.api.routes.assets.list_assets",
        service,
    )

    response = client.get(f"{ASSETS_URL}/INVALID%20SYMBOL")

    assert response.status_code == 422

    service.assert_not_called()


def test_asset_database_error(client, monkeypatch):
    monkeypatch.setattr(
        "quantscope.api.routes.assets.list_assets",
        Mock(side_effect=SQLAlchemyError("private database details")),
    )

    response = client.get(ASSETS_URL)

    assert response.status_code == 503

    assert response.json()["error"]["code"] == ("database_unavailable")

    assert "private database details" not in response.text


def test_market_prices(client):
    response = client.get(
        PRICES_URL,
        params=make_params(),
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["symbols"] == ["SPY"]
    assert payload["start"] == START
    assert payload["end"] == END
    assert payload["count"] == 2
    assert payload["historical_research_only"] is True

    assert len(payload["observations"]) == 2


def test_market_price_precision(client):
    response = client.get(
        PRICES_URL,
        params=make_params(),
    )

    observations = response.json()["observations"]

    assert observations[0] == {
        "symbol": "SPY",
        "date": "2024-01-02",
        "open": 100.0,
        "high": 102.0,
        "low": 99.0,
        "close": 101.0,
        "adjusted_close": 100.5,
        "volume": 1000,
        "dividends": 0.0,
        "stock_splits": 0.0,
        "currency": "USD",
        "source": "synthetic_test",
    }


def test_market_service_arguments(
    client,
    monkeypatch,
    historical_data,
):
    service = Mock(return_value=historical_data)

    monkeypatch.setattr(
        "quantscope.api.routes.market.get_historical_data",
        service,
    )

    response = client.get(
        PRICES_URL,
        params=make_params(["spy", "SPY"]),
    )

    assert response.status_code == 200

    service.assert_called_once_with(
        ["SPY"],
        date(2024, 1, 1),
        date(2025, 1, 1),
    )


def test_multiple_assets(
    client,
    monkeypatch,
    historical_data,
):
    additional = historical_data.copy()
    additional["symbol"] = "AAPL"

    combined = pd.concat(
        [additional, historical_data],
        ignore_index=True,
    )

    monkeypatch.setattr(
        "quantscope.api.routes.market.get_historical_data",
        Mock(return_value=combined),
    )

    response = client.get(
        PRICES_URL,
        params=make_params(["SPY", "AAPL"]),
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["count"] == 4

    assert payload["symbols"] == [
        "SPY",
        "AAPL",
    ]


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"symbols": "SPY"},
        {
            "symbols": "SPY",
            "start": "invalid",
            "end": END,
        },
        {
            "symbols": "SPY",
            "start": END,
            "end": START,
        },
        {
            "symbols": "SPY",
            "start": START,
            "end": START,
        },
        {
            "symbols": "INVALID SYMBOL",
            "start": START,
            "end": END,
        },
    ],
)
def test_invalid_market_requests(
    client,
    monkeypatch,
    params,
):
    service = Mock()

    monkeypatch.setattr(
        "quantscope.api.routes.market.get_historical_data",
        service,
    )

    response = client.get(
        PRICES_URL,
        params=params,
    )

    assert response.status_code == 422

    assert response.json()["error"]["code"] == ("validation_error")

    service.assert_not_called()


def test_market_asset_limit(client, monkeypatch):
    service = Mock()

    monkeypatch.setattr(
        "quantscope.api.routes.market.get_historical_data",
        service,
    )

    client.app.dependency_overrides[get_api_settings] = lambda: APISettings(
        _env_file=None,
        max_assets=1,
    )

    response = client.get(
        PRICES_URL,
        params=make_params(["SPY", "AAPL"]),
    )

    assert response.status_code == 422

    assert response.json()["error"]["code"] == ("workload_limit_exceeded")

    service.assert_not_called()


def test_market_history_limit(client, monkeypatch):
    service = Mock()

    monkeypatch.setattr(
        "quantscope.api.routes.market.get_historical_data",
        service,
    )

    response = client.get(
        PRICES_URL,
        params=make_params(
            start="1900-01-01",
        ),
    )

    assert response.status_code == 422

    assert response.json()["error"]["code"] == ("workload_limit_exceeded")

    service.assert_not_called()


def test_market_data_not_found(client, monkeypatch):
    monkeypatch.setattr(
        "quantscope.api.routes.market.get_historical_data",
        Mock(side_effect=MarketDataNotFoundError("No historical observations.")),
    )

    response = client.get(
        PRICES_URL,
        params=make_params(["UNKNOWN"]),
    )

    assert response.status_code == 404

    assert response.json()["error"]["code"] == ("market_data_not_found")


def test_market_database_error(client, monkeypatch):
    monkeypatch.setattr(
        "quantscope.api.routes.market.get_historical_data",
        Mock(side_effect=SQLAlchemyError("private database details")),
    )

    response = client.get(
        PRICES_URL,
        params=make_params(),
    )

    assert response.status_code == 503

    assert response.json()["error"]["code"] == ("database_unavailable")


def test_market_wrapped_analytics_error(
    client,
    monkeypatch,
):
    monkeypatch.setattr(
        "quantscope.api.routes.market.get_historical_data",
        Mock(side_effect=AnalyticsError("private internal failure")),
    )

    response = client.get(
        PRICES_URL,
        params=make_params(),
    )

    assert response.status_code == 500
    assert "private internal failure" not in response.text


def test_invalid_market_response(
    client,
    monkeypatch,
    historical_data,
):
    frame = historical_data.copy()
    frame.loc[0, "close"] = float("nan")

    monkeypatch.setattr(
        "quantscope.api.routes.market.get_historical_data",
        Mock(return_value=frame),
    )

    response = client.get(
        PRICES_URL,
        params=make_params(),
    )

    assert response.status_code == 500

    assert response.json()["error"]["code"] == ("internal_error")


def test_market_response_schema(client):
    schema = client.get("/openapi.json").json()

    paths = schema["paths"]

    assert ASSETS_URL in paths
    assert f"{ASSETS_URL}/{{symbol}}" in paths
    assert PRICES_URL in paths

    responses = paths[PRICES_URL]["get"]["responses"]

    for status_code in ["200", "404", "422", "503", "500"]:
        assert status_code in responses
