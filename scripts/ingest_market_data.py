"""Execute the QuantScope historical market data pipeline."""

import argparse
import sys
from datetime import date
from time import perf_counter

from quantscope.core.logging import configure_logging, get_logger
from quantscope.ingestion.storage import (
    load_market_data,
    save_market_data,
)
from quantscope.ingestion.universe import get_symbols
from quantscope.ingestion.yahoo import YahooFinanceProvider
from quantscope.validation.market_data import validate_market_data

logger = get_logger(__name__)


def main() -> int:
    """Execute ingestion for the selected financial assets."""

    configure_logging()

    parser = argparse.ArgumentParser(description="QuantScope historical market data ingestion")

    parser.add_argument(
        "--symbols",
        nargs="+",
        default=get_symbols(),
    )

    parser.add_argument(
        "--start",
        type=date.fromisoformat,
        default=date(2020, 1, 1),
    )

    parser.add_argument(
        "--end",
        type=date.fromisoformat,
        default=date(2025, 1, 1),
    )

    args = parser.parse_args()

    if args.start >= args.end:
        parser.error("--start must be earlier than --end")

    symbols = list(dict.fromkeys(symbol.strip().upper() for symbol in args.symbols))

    provider = YahooFinanceProvider()

    successful = []
    failed = []
    total_records = 0
    total_bytes = 0

    started_at = perf_counter()

    print("\n" + "=" * 70)
    print("QUANTSCOPE - MARKET DATA INGESTION")
    print("=" * 70)

    print(f"\nProvider: {provider.name}")
    print(f"Assets:   {len(symbols)}")
    print(f"Start:    {args.start}")
    print(f"End:      {args.end} (exclusive)\n")

    for index, symbol in enumerate(symbols, start=1):
        logger.info(
            "Processing asset %s/%s: %s",
            index,
            len(symbols),
            symbol,
        )

        try:
            data = provider.fetch_history(
                symbol,
                args.start,
                args.end,
            )

            validate_market_data(data)

            path = save_market_data(
                data,
                symbol,
                args.start,
                args.end,
            )

            stored_data = load_market_data(path)

            if not data.equals(stored_data):
                raise RuntimeError("Parquet round-trip verification failed")

            file_size = path.stat().st_size

            successful.append(symbol)
            total_records += len(data)
            total_bytes += file_size

            print(f"[OK] {symbol:<8} {len(data):>6,} records | {file_size / 1024:>8.2f} KiB")

        except Exception as exc:
            failed.append(symbol)
            logger.error("Ingestion failed for %s: %s", symbol, exc)

    elapsed = perf_counter() - started_at

    print("\n" + "=" * 70)
    print("INGESTION SUMMARY")
    print("=" * 70)

    print(f"Requested assets:   {len(symbols)}")
    print(f"Successful assets:  {len(successful)}")
    print(f"Failed assets:      {len(failed)}")
    print(f"Total records:      {total_records:,}")
    print(f"Storage size:       {total_bytes / 1024**2:.4f} MiB")
    print(f"Execution time:     {elapsed:.2f} seconds")

    if failed:
        print(f"Failed symbols:     {', '.join(failed)}")

    print("=" * 70)

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
