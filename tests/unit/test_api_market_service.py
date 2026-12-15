"""Tests for the application-facing asset metadata service."""

from datetime import date
from unittest.mock import MagicMock

import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import SQLAlchemyError

from quantscope.api.services.market import list_assets


@pytest.fixture
def row():
    return {
        "symbol": "SPY",
        "name": "SPDR S&P 500 ETF Trust",
        "asset_type": "etf",
        "sector": "Broad Market",
        "currency": "USD",
        "observation_count": 1258,
        "first_date": date(2020, 1, 2),
        "last_date": date(2024, 12, 31),
    }


@pytest.fixture
def session(monkeypatch, row):
    database_session = MagicMock()

    database_session.execute.return_value.mappings.return_value.all.return_value = [row]

    context = MagicMock()

    context.__enter__.return_value = database_session

    monkeypatch.setattr(
        "quantscope.api.services.market.session_scope",
        lambda: context,
    )

    return database_session


def test_list_assets(session):
    assets = list_assets()

    assert len(assets) == 1

    asset = assets[0]

    assert asset.symbol == "SPY"
    assert asset.observation_count == 1258

    assert asset.first_date == date(2020, 1, 2)
    assert asset.last_date == date(2024, 12, 31)

    session.execute.assert_called_once()


def test_filter_asset_by_symbol(session):
    assets = list_assets("SPY")

    assert assets[0].symbol == "SPY"

    statement = session.execute.call_args.args[0]

    compiled = statement.compile(dialect=postgresql.dialect())

    assert "SPY" in compiled.params.values()

    assert "WHERE" in str(compiled).upper()


def test_asset_query_aggregates_observations(session):
    list_assets()

    statement = session.execute.call_args.args[0]

    sql = str(statement.compile(dialect=postgresql.dialect())).upper()

    assert "COUNT(" in sql
    assert "MIN(" in sql
    assert "MAX(" in sql

    assert "LEFT OUTER JOIN" in sql
    assert "GROUP BY" in sql
    assert "ORDER BY" in sql


def test_no_assets(session):
    session.execute.return_value.mappings.return_value.all.return_value = []

    assert list_assets() == []


def test_asset_without_observations(session, row):
    row["observation_count"] = 0
    row["first_date"] = None
    row["last_date"] = None

    assets = list_assets()

    assert assets[0].observation_count == 0
    assert assets[0].first_date is None
    assert assets[0].last_date is None


def test_database_failure_propagates(session):
    session.execute.side_effect = SQLAlchemyError("Database unavailable")

    with pytest.raises(SQLAlchemyError):
        list_assets()
