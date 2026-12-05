"""Tests for the Yahoo Finance provider."""

from datetime import date
from unittest.mock import patch

import pandas as pd
import pytest

from quantscope.ingestion.exceptions import (
    DataValidationError,
    EmptyDataError,
    ProviderError,
)
from quantscope.ingestion.yahoo import (
    MARKET_DATA_COLUMNS,
    YahooFinanceProvider,
)
from quantscope.validation.market_data import validate_market_data

START = date(2024, 1, 1)
END = date(2025, 1, 1)


def test_provider_name():
    provider = YahooFinanceProvider()

    assert provider.name == "yfinance"


def test_invalid_date_range():
    provider = YahooFinanceProvider()

    with pytest.raises(
        ValueError,
        match="Start date must be before end date",
    ):
        provider.fetch_history("AAPL", END, START)


def test_unsupported_symbol():
    provider = YahooFinanceProvider()

    with pytest.raises(
        ValueError,
        match="Unsupported asset",
    ):
        provider.fetch_history("UNKNOWN", START, END)


def test_provider_normalization(raw_provider_data):
    provider = YahooFinanceProvider()

    with patch.object(
        provider,
        "_download",
        return_value=raw_provider_data,
    ):
        result = provider.fetch_history(
            "AAPL",
            START,
            END,
        )

    assert len(result) == 3
    assert result.columns.tolist() == MARKET_DATA_COLUMNS
    assert result["symbol"].eq("AAPL").all()
    assert result["currency"].eq("USD").all()
    assert result["source"].eq("yfinance").all()

    validate_market_data(result)


def test_datetime_precision(raw_provider_data):
    provider = YahooFinanceProvider()

    with patch.object(
        provider,
        "_download",
        return_value=raw_provider_data,
    ):
        result = provider.fetch_history(
            "AAPL",
            START,
            END,
        )

    assert str(result["date"].dtype) == "datetime64[ms]"
    assert result["date"].dt.tz is None

    assert result["date"].iloc[0] == pd.Timestamp("2024-01-02")


def test_missing_provider_column(raw_provider_data):
    provider = YahooFinanceProvider()

    raw = raw_provider_data.drop(columns=["Adj Close"])

    with (
        patch.object(
            provider,
            "_download",
            return_value=raw,
        ),
        pytest.raises(
            DataValidationError,
            match="Missing provider columns",
        ),
    ):
        provider.fetch_history("AAPL", START, END)


def test_invalid_provider_index(raw_provider_data):
    provider = YahooFinanceProvider()

    raw = raw_provider_data.reset_index(drop=True)

    with (
        patch.object(
            provider,
            "_download",
            return_value=raw,
        ),
        pytest.raises(
            DataValidationError,
            match="DatetimeIndex",
        ),
    ):
        provider.fetch_history("AAPL", START, END)


def test_empty_provider_response():
    provider = YahooFinanceProvider()

    with patch("quantscope.ingestion.yahoo.yf.Ticker") as mock_ticker:
        mock_ticker.return_value.history.return_value = pd.DataFrame()

        with pytest.raises(EmptyDataError):
            provider._download("AAPL", START, END)


def test_provider_network_error():
    provider = YahooFinanceProvider()

    with patch("quantscope.ingestion.yahoo.yf.Ticker") as mock_ticker:
        mock_ticker.return_value.history.side_effect = ConnectionError("Simulated network failure")

        with pytest.raises(
            ProviderError,
            match="Download failed",
        ):
            provider._download("AAPL", START, END)


def test_provider_preserves_price_values(raw_provider_data):
    provider = YahooFinanceProvider()

    with patch.object(
        provider,
        "_download",
        return_value=raw_provider_data,
    ):
        result = provider.fetch_history(
            "AAPL",
            START,
            END,
        )

    assert result["close"].tolist() == (raw_provider_data["Close"].tolist())

    assert result["adjusted_close"].tolist() == (raw_provider_data["Adj Close"].tolist())


def test_timezone_naive_provider_data(raw_provider_data):
    provider = YahooFinanceProvider()

    raw = raw_provider_data.copy()
    raw.index = raw.index.tz_localize(None)

    with patch.object(
        provider,
        "_download",
        return_value=raw,
    ):
        result = provider.fetch_history(
            "AAPL",
            START,
            END,
        )

    assert result["date"].dt.tz is None
    assert str(result["date"].dtype) == "datetime64[ms]"

    validate_market_data(result)


def test_provider_retries_after_failure(raw_provider_data):
    provider = YahooFinanceProvider()

    with (
        patch("quantscope.ingestion.yahoo.get_settings") as mock_settings,
        patch("time.sleep"),
        patch.object(
            provider,
            "_download",
            side_effect=[
                ProviderError("Temporary failure"),
                raw_provider_data,
            ],
        ) as mock_download,
    ):
        mock_settings.return_value.max_retries = 1

        result = provider.fetch_history(
            "AAPL",
            START,
            END,
        )

    assert mock_download.call_count == 2
    assert len(result) == 3

    validate_market_data(result)
