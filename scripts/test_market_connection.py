"""Verify connectivity to the initial market data provider."""

import yfinance as yf

from quantscope.core.logging import configure_logging, get_logger

logger = get_logger(__name__)


def main() -> None:
    """Retrieve and inspect historical market data."""

    configure_logging()

    symbol = "AAPL"

    logger.info("Testing market data connection for %s", symbol)

    ticker = yf.Ticker(symbol)

    data = ticker.history(
        start="2024-01-01",
        end="2025-01-01",
        interval="1d",
        auto_adjust=False,
        actions=True,
        timeout=30,
    )

    if data.empty:
        raise RuntimeError(f"No historical data returned for {symbol}")

    print("\n" + "=" * 65)
    print("QUANTSCOPE - MARKET DATA CONNECTION TEST")
    print("=" * 65)

    print(f"\nSymbol:            {symbol}")
    print(f"Number of records: {len(data):,}")
    print(f"First date:        {data.index.min()}")
    print(f"Last date:         {data.index.max()}")

    print("\nAvailable columns:")
    print(data.columns.tolist())

    print("\nData types:")
    print(data.dtypes)

    print("\nFirst five records:")
    print(data.head().to_string())

    print("\nLast five records:")
    print(data.tail().to_string())

    print("\nMissing values:")
    print(data.isna().sum())

    print("\nDuplicate timestamps:")
    print(data.index.duplicated().sum())

    print("\nIndex information:")
    print(f"Type:     {type(data.index).__name__}")
    print(f"Timezone: {data.index.tz}")

    print("\n" + "=" * 65)

    logger.info("Market data connection test completed")


if __name__ == "__main__":
    main()
