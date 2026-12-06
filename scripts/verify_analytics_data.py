"""Verify historical market data retrieval for quantitative analytics."""

from datetime import date
from time import perf_counter

from quantscope.analytics.market_data import (
    build_price_matrix,
    get_historical_data,
)
from quantscope.analytics.validation import validate_prices
from quantscope.database.connection import dispose_engine
from quantscope.ingestion.universe import get_symbols


def main() -> int:
    """Verify the analytics data retrieval pipeline."""
    started = perf_counter()

    start = date(2020, 1, 1)
    end = date(2025, 1, 1)
    symbols = get_symbols()

    print("=" * 72)
    print("QUANTSCOPE - ANALYTICS DATA VERIFICATION")
    print("=" * 72)

    try:
        data = get_historical_data(
            symbols=symbols,
            start=start,
            end=end,
        )

        prices = build_price_matrix(
            data=data,
            symbols=symbols,
            price_field="adjusted_close",
        )

        validate_prices(prices)

        print("\nHistorical data:")
        print("-" * 72)
        print(f"Requested assets:     {len(symbols):,}")
        print(f"Retrieved assets:     {data['symbol'].nunique():,}")
        print(f"Historical records:  {len(data):,}")
        print(f"First trading date:   {data['date'].min().date()}")
        print(f"Last trading date:    {data['date'].max().date()}")

        print("\nObservations per asset:")
        print("-" * 72)
        print(data.groupby("symbol").size().to_string())

        print("\nAdjusted closing price matrix:")
        print("-" * 72)
        print(f"Matrix shape:        {prices.shape}")
        print(f"Missing values:      {prices.isna().sum().sum():,}")
        print(f"Duplicate dates:     {prices.index.duplicated().sum():,}")
        print(f"Chronological:       {prices.index.is_monotonic_increasing}")
        print(f"Data type:           {prices.dtypes.unique()}")

        print("\nFirst five observations:")
        print(prices.head().round(4).to_string())

        print("\nLast five observations:")
        print(prices.tail().round(4).to_string())

        print("\nSelected asset price statistics:")
        print("-" * 72)
        print(prices[["AAPL", "MSFT", "SPY"]].describe().round(4).to_string())

        elapsed = perf_counter() - started

        print("\n" + "-" * 72)
        print("[OK] Historical database retrieval")
        print("[OK] Financial asset alignment")
        print("[OK] Adjusted closing price matrix")
        print("[OK] Financial price validation")
        print(f"Execution time: {elapsed:.4f} seconds")
        print("-" * 72)

        return 0

    except Exception as exc:
        print(f"\nVerification failed: {type(exc).__name__}")
        return 1

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
