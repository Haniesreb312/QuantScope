"""Shared test fixtures for QuantScope."""

import pandas as pd
import pytest


@pytest.fixture
def valid_market_data() -> pd.DataFrame:
    """Return a valid synthetic financial dataset."""

    return pd.DataFrame(
        {
            "symbol": ["AAPL", "AAPL", "AAPL"],
            "date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]).astype(
                "datetime64[ms]"
            ),
            "open": [100.0, 102.0, 103.0],
            "high": [105.0, 106.0, 108.0],
            "low": [98.0, 100.0, 101.0],
            "close": [102.0, 104.0, 107.0],
            "adjusted_close": [101.0, 103.0, 106.0],
            "volume": [1000000, 1200000, 1100000],
            "dividends": [0.0, 0.0, 0.0],
            "stock_splits": [0.0, 0.0, 0.0],
            "currency": ["USD", "USD", "USD"],
            "source": ["yfinance", "yfinance", "yfinance"],
        }
    )


@pytest.fixture
def raw_provider_data(
    valid_market_data: pd.DataFrame,
) -> pd.DataFrame:
    """Return synthetic data in the Yahoo Finance format."""

    raw = valid_market_data.copy()

    raw.index = pd.DatetimeIndex(
        raw.pop("date"),
        name="Date",
    ).tz_localize("America/New_York")

    raw = raw.drop(columns=["symbol", "currency", "source"])

    return raw.rename(
        columns={
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "adjusted_close": "Adj Close",
            "volume": "Volume",
            "dividends": "Dividends",
            "stock_splits": "Stock Splits",
        }
    )
