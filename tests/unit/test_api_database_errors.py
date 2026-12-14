"""Tests for database failure propagation through the REST API."""

from datetime import date
from unittest.mock import MagicMock, Mock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError

from quantscope.analytics.exceptions import (
    AnalyticsError,
    MarketDataDatabaseError,
)
from quantscope.analytics.market_data import query_historical_data
from quantscope.api.config import get_api_settings
from quantscope.api.main import create_app

START = date(2020, 1, 1)
END = date(2025, 1, 1)


def test_specialized_error_preserves_analytics_contract():
    assert issubclass(
        MarketDataDatabaseError,
        AnalyticsError,
    )


def test_query_classifies_database_failure():
    session = MagicMock()

    session.execute.side_effect = SQLAlchemyError(
        "private database connection information",
    )

    with pytest.raises(
        MarketDataDatabaseError,
        match="Unable to retrieve historical market data",
    ) as error:
        query_historical_data(
            session,
            ["SPY"],
            START,
            END,
        )

    assert "private database connection information" not in str(error.value)


@pytest.fixture
def client(monkeypatch):
    get_api_settings.cache_clear()

    monkeypatch.setattr(
        "quantscope.api.main.dispose_engine",
        Mock(),
    )

    database_session = MagicMock()

    database_session.execute.side_effect = SQLAlchemyError(
        "private database connection information",
    )

    context = MagicMock()

    context.__enter__.return_value = database_session

    monkeypatch.setattr(
        "quantscope.analytics.market_data.session_scope",
        lambda: context,
    )

    with TestClient(
        create_app(),
        raise_server_exceptions=False,
    ) as test_client:
        yield test_client

    get_api_settings.cache_clear()


def test_market_prices_database_unavailable(client):
    response = client.get(
        "/api/v1/market/prices",
        params={
            "symbols": ["SPY"],
            "start": START.isoformat(),
            "end": END.isoformat(),
        },
    )

    assert response.status_code == 503, response.text

    assert response.json()["error"]["code"] == ("database_unavailable")

    assert "private database connection information" not in response.text


@pytest.mark.parametrize(
    "path",
    [
        "/api/v1/analytics",
        "/api/v1/portfolio/optimize",
        "/api/v1/simulation",
        "/api/v1/backtesting",
    ],
)
def test_financial_calculation_database_unavailable(
    client,
    path,
):
    response = client.post(
        path,
        json={
            "symbols": ["SPY", "AAPL"],
            "start": START.isoformat(),
            "end": END.isoformat(),
        },
    )

    assert response.status_code == 503, response.text

    assert response.json()["error"]["code"] == ("database_unavailable")


@pytest.mark.parametrize(
    "path",
    [
        "/api/v1/ml/forecast",
        "/api/v1/ml/research",
        "/api/v1/ml/importance",
    ],
)
def test_ml_database_unavailable(client, path):
    response = client.post(
        path,
        json={
            "symbol": "SPY",
            "start": START.isoformat(),
            "end": END.isoformat(),
        },
    )

    assert response.status_code == 503, response.text

    assert response.json()["error"]["code"] == ("database_unavailable")
