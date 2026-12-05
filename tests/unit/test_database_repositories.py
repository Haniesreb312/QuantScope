"""Unit tests for financial database repositories."""

from datetime import date
from unittest.mock import MagicMock

import pytest
from sqlalchemy.dialects import postgresql

from quantscope.database.repositories import (
    get_asset_count,
    get_daily_price_count,
    upsert_assets,
    upsert_daily_prices,
)
from quantscope.ingestion.universe import ASSETS


@pytest.fixture
def sample_records():
    """Create synthetic records for repository tests."""

    return [
        {
            "asset_id": 1,
            "trading_date": date(2024, 1, day),
            "open": 100.0,
            "high": 105.0,
            "low": 98.0,
            "close": 103.0,
            "adjusted_close": 102.5,
            "volume": 1000000,
            "dividends": 0.0,
            "stock_splits": 0.0,
            "source": "yfinance",
        }
        for day in (2, 3, 4)
    ]


def compile_sql(statement):
    """Compile a statement using the PostgreSQL dialect."""

    return str(statement.compile(dialect=postgresql.dialect()))


def test_upsert_assets_returns_symbol_mapping():
    session = MagicMock()

    expected = {asset.symbol: index for index, asset in enumerate(ASSETS, start=1)}

    session.execute.return_value.all.return_value = list(expected.items())

    result = upsert_assets(session)

    assert result == expected
    assert session.execute.call_count == 2


def test_asset_upsert_uses_conflict_handling():
    session = MagicMock()

    session.execute.return_value.all.return_value = []

    upsert_assets(session)

    statement = session.execute.call_args_list[0].args[0]

    sql = compile_sql(statement)

    assert "INSERT INTO market.assets" in sql
    assert "ON CONFLICT (symbol)" in sql
    assert "DO UPDATE" in sql
    assert "IS DISTINCT FROM" in sql
    assert "updated_at" in sql


def test_asset_upsert_selects_supported_assets():
    session = MagicMock()

    session.execute.return_value.all.return_value = []

    upsert_assets(session)

    statement = session.execute.call_args_list[1].args[0]

    sql = compile_sql(statement)

    assert "SELECT" in sql
    assert "market.assets" in sql
    assert "symbol IN" in sql


def test_upsert_empty_price_records():
    session = MagicMock()

    result = upsert_daily_prices(session, [])

    assert result == 0
    session.execute.assert_not_called()


@pytest.mark.parametrize("batch_size", [0, -1])
def test_upsert_rejects_invalid_batch_size(
    sample_records,
    batch_size,
):
    session = MagicMock()

    with pytest.raises(ValueError, match="Batch size"):
        upsert_daily_prices(
            session,
            sample_records,
            batch_size=batch_size,
        )

    session.execute.assert_not_called()


def test_upsert_prices_single_batch(sample_records):
    session = MagicMock()

    session.execute.return_value.all.return_value = [
        (1,),
        (1,),
        (1,),
    ]

    affected = upsert_daily_prices(
        session,
        sample_records,
        batch_size=1000,
    )

    assert affected == 3
    session.execute.assert_called_once()


def test_upsert_prices_multiple_batches(sample_records):
    session = MagicMock()

    first_result = MagicMock()
    first_result.all.return_value = [(1,), (1,)]

    second_result = MagicMock()
    second_result.all.return_value = [(1,)]

    session.execute.side_effect = [
        first_result,
        second_result,
    ]

    affected = upsert_daily_prices(
        session,
        sample_records,
        batch_size=2,
    )

    assert affected == 3
    assert session.execute.call_count == 2


def test_upsert_unchanged_prices(sample_records):
    session = MagicMock()

    session.execute.return_value.all.return_value = []

    affected = upsert_daily_prices(
        session,
        sample_records,
    )

    assert affected == 0


def test_upsert_partially_changed_prices(sample_records):
    session = MagicMock()

    session.execute.return_value.all.return_value = [(1,)]

    affected = upsert_daily_prices(
        session,
        sample_records,
    )

    assert affected == 1


def test_daily_price_upsert_sql(sample_records):
    session = MagicMock()

    session.execute.return_value.all.return_value = []

    upsert_daily_prices(
        session,
        sample_records,
    )

    statement = session.execute.call_args.args[0]

    sql = compile_sql(statement)

    assert "INSERT INTO market.daily_prices" in sql

    assert "ON CONFLICT (asset_id, trading_date)" in sql

    assert "DO UPDATE" in sql
    assert "IS DISTINCT FROM" in sql
    assert "RETURNING" in sql
    assert "ingested_at" in sql


def test_repository_does_not_commit(sample_records):
    session = MagicMock()

    session.execute.return_value.all.return_value = []

    upsert_assets(session)
    upsert_daily_prices(session, sample_records)

    session.commit.assert_not_called()
    session.rollback.assert_not_called()


def test_upsert_propagates_execution_failure(sample_records):
    session = MagicMock()

    session.execute.side_effect = RuntimeError("Synthetic query failure")

    with pytest.raises(
        RuntimeError,
        match="Synthetic query failure",
    ):
        upsert_daily_prices(
            session,
            sample_records,
        )


def test_get_asset_count():
    session = MagicMock()

    session.execute.return_value.scalar_one.return_value = 15

    assert get_asset_count(session) == 15

    statement = session.execute.call_args.args[0]

    assert "market.assets" in compile_sql(statement)


def test_get_daily_price_count():
    session = MagicMock()

    session.execute.return_value.scalar_one.return_value = 18870

    assert get_daily_price_count(session) == 18870

    statement = session.execute.call_args.args[0]

    assert "market.daily_prices" in compile_sql(statement)


def test_empty_database_counts():
    session = MagicMock()

    session.execute.return_value.scalar_one.return_value = 0

    assert get_asset_count(session) == 0
    assert get_daily_price_count(session) == 0
