"""Yahoo Finance historical market data provider."""

from datetime import date

import pandas as pd
import yfinance as yf
from tenacity import (
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from quantscope.core.config import get_settings
from quantscope.core.logging import get_logger
from quantscope.ingestion.base import MarketDataProvider
from quantscope.ingestion.exceptions import (
    DataValidationError,
    EmptyDataError,
    ProviderError,
)
from quantscope.ingestion.universe import get_asset

logger = get_logger(__name__)

COLUMN_MAPPING = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adjusted_close",
    "Volume": "volume",
    "Dividends": "dividends",
    "Stock Splits": "stock_splits",
}

MARKET_DATA_COLUMNS = [
    "symbol",
    "date",
    "open",
    "high",
    "low",
    "close",
    "adjusted_close",
    "volume",
    "dividends",
    "stock_splits",
    "currency",
    "source",
]


class YahooFinanceProvider(MarketDataProvider):
    """Retrieve daily historical prices from Yahoo Finance."""

    @property
    def name(self) -> str:
        """Return the provider name."""

        return "yfinance"

    def _download(
        self,
        symbol: str,
        start: date,
        end: date,
    ) -> pd.DataFrame:
        """Download historical market data."""

        settings = get_settings()

        try:
            ticker = yf.Ticker(symbol)

            data = ticker.history(
                start=start.isoformat(),
                end=end.isoformat(),
                interval="1d",
                auto_adjust=False,
                actions=True,
                timeout=settings.request_timeout,
                raise_errors=True,
            )

        except Exception as exc:
            raise ProviderError(f"Download failed for {symbol}: {exc}") from exc

        if data.empty:
            raise EmptyDataError(f"No historical records returned for {symbol}")

        return data

    def fetch_history(
        self,
        symbol: str,
        start: date,
        end: date,
    ) -> pd.DataFrame:
        """Download and normalize historical market data."""

        asset = get_asset(symbol)
        settings = get_settings()

        if start >= end:
            raise ValueError("Start date must be before end date")

        logger.info(
            "Downloading %s from %s to %s",
            asset.symbol,
            start,
            end,
        )

        retrying = Retrying(
            stop=stop_after_attempt(settings.max_retries + 1),
            wait=wait_exponential(
                multiplier=1,
                min=2,
                max=30,
            ),
            retry=retry_if_exception_type(ProviderError),
            reraise=True,
        )

        raw = retrying(
            self._download,
            asset.symbol,
            start,
            end,
        )

        missing_columns = set(COLUMN_MAPPING) - set(raw.columns)

        if missing_columns:
            raise DataValidationError(f"Missing provider columns: {sorted(missing_columns)}")

        if not isinstance(raw.index, pd.DatetimeIndex):
            raise DataValidationError("Expected a DatetimeIndex from the provider")

        data = raw.rename(columns=COLUMN_MAPPING).copy()

        # Preserve the exchange-local trading date.
        trading_dates = raw.index

        if trading_dates.tz is not None:
            trading_dates = trading_dates.tz_localize(None)

        data["date"] = trading_dates.normalize().astype("datetime64[ms]")

        data = data.reset_index(drop=True)

        data["symbol"] = asset.symbol
        data["currency"] = asset.currency
        data["source"] = self.name

        data = data[MARKET_DATA_COLUMNS]

        data = data.sort_values(["symbol", "date"]).reset_index(drop=True)

        logger.info(
            "Retrieved %s records for %s",
            len(data),
            asset.symbol,
        )

        return data
