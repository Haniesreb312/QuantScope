"""End-to-end integration tests for historical database loading."""

from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest
from sqlalchemy import select

from quantscope.database import loader
from quantscope.database.exceptions import DatabaseError
from quantscope.database.models import DailyPrice
from quantscope.database.repositories import (
    get_asset_count,
    get_daily_price_count,
)
from quantscope.database.session import session_scope

START = date(2024, 1, 1)
END = date(2025, 1, 1)
FILENAME = "2024-01-01_2025-01-01.parquet"


@pytest.fixture
def synthetic_datasets(
    database_engine,
    tmp_path,
    monkeypatch,
):
    """Create valid temporary market datasets."""

    processed = tmp_path / "processed"
    root = processed / "market" / "daily"

    paths = {}

    for symbol in ("AAPL", "MSFT"):
        directory = root / symbol
        directory.mkdir(parents=True)

        data = pd.DataFrame(
            {
                "symbol": [symbol, symbol],
                "date": pd.to_datetime(["2024-01-02", "2024-01-03"]).astype("datetime64[ms]"),
                "open": [100.0, 102.0],
                "high": [105.0, 107.0],
                "low": [98.0, 101.0],
                "close": [103.0, 106.0],
                "adjusted_close": [102.5, 105.5],
                "volume": [1000000, 1200000],
                "dividends": [0.0, 0.25],
                "stock_splits": [0.0, 0.0],
                "currency": ["USD", "USD"],
                "source": ["synthetic", "synthetic"],
            }
        )

        path = directory / FILENAME
        data.to_parquet(path, index=False)

        paths[symbol] = path

    monkeypatch.setattr(
        loader,
        "get_settings",
        lambda: SimpleNamespace(processed_data_dir=processed),
    )

    return paths


def test_full_loader_inserts_records(synthetic_datasets):
    result = loader.load_historical_market_data(
        START,
        END,
        symbols=["AAPL", "MSFT"],
        batch_size=1,
    )

    assert result.processed_assets == 2
    assert result.source_records == 4
    assert result.affected_records == 4
    assert result.unchanged_records == 0
    assert result.database_assets == 15
    assert result.database_records == 4

    with session_scope() as session:
        assert get_daily_price_count(session) == 4


def test_full_loader_is_idempotent(synthetic_datasets):
    first = loader.load_historical_market_data(
        START,
        END,
        symbols=["AAPL", "MSFT"],
    )

    second = loader.load_historical_market_data(
        START,
        END,
        symbols=["AAPL", "MSFT"],
    )

    assert first.affected_records == 4
    assert second.affected_records == 0
    assert second.unchanged_records == 4
    assert second.database_records == 4


def test_loader_updates_revised_parquet(synthetic_datasets):
    loader.load_historical_market_data(
        START,
        END,
        symbols=["AAPL"],
    )

    path = synthetic_datasets["AAPL"]

    data = pd.read_parquet(path)
    data.loc[0, "close"] = 104.0

    data.to_parquet(path, index=False)

    result = loader.load_historical_market_data(
        START,
        END,
        symbols=["AAPL"],
    )

    assert result.affected_records == 1
    assert result.unchanged_records == 1
    assert result.database_records == 2

    with session_scope() as session:
        close = session.execute(
            select(DailyPrice.close).where(DailyPrice.trading_date == date(2024, 1, 2))
        ).scalar_one()

        assert close == 104.0


def test_loader_rolls_back_entire_operation(
    synthetic_datasets,
):
    path = synthetic_datasets["MSFT"]

    data = pd.read_parquet(path)
    data["currency"] = "EUR"

    data.to_parquet(path, index=False)

    with pytest.raises(
        DatabaseError,
        match="Currency mismatch",
    ):
        loader.load_historical_market_data(
            START,
            END,
            symbols=["AAPL", "MSFT"],
        )

    with session_scope() as session:
        assert get_asset_count(session) == 0
        assert get_daily_price_count(session) == 0
