"""Load historical financial market data into PostgreSQL."""

import argparse
import sys
from datetime import date

from quantscope.core.logging import configure_logging, get_logger
from quantscope.database.connection import (
    check_database_connection,
    dispose_engine,
)
from quantscope.database.loader import (
    load_historical_market_data,
)

logger = get_logger(__name__)


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=("Load historical financial datasets into the QuantScope PostgreSQL database.")
    )

    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Financial asset symbols. Defaults to all assets.",
    )

    parser.add_argument(
        "--start",
        type=date.fromisoformat,
        default=date(2020, 1, 1),
        help="Inclusive start date (YYYY-MM-DD).",
    )

    parser.add_argument(
        "--end",
        type=date.fromisoformat,
        default=date(2025, 1, 1),
        help="Exclusive end date (YYYY-MM-DD).",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1000,
        help="Number of observations per database batch.",
    )

    return parser.parse_args()


def main() -> int:
    """Execute the historical database loading pipeline."""

    configure_logging()

    args = parse_arguments()

    print("\n" + "=" * 70)
    print("QUANTSCOPE - HISTORICAL DATABASE LOADING")
    print("=" * 70)

    print(f"\nStart date: {args.start}")
    print(f"End date:   {args.end} (exclusive)")
    print(f"Batch size: {args.batch_size:,}")

    if args.symbols is None:
        print("Assets:     All supported assets")
    else:
        print(f"Assets:     {', '.join(args.symbols)}")

    print()

    try:
        check_database_connection()

        result = load_historical_market_data(
            start=args.start,
            end=args.end,
            symbols=args.symbols,
            batch_size=args.batch_size,
        )

        print("\n" + "=" * 70)
        print("DATABASE LOADING SUMMARY")
        print("=" * 70)

        print(f"Requested assets:     {result.requested_assets:,}")
        print(f"Processed assets:     {result.processed_assets:,}")
        print(f"Source records:       {result.source_records:,}")
        print(f"Inserted/updated:     {result.affected_records:,}")
        print(f"Unchanged records:    {result.unchanged_records:,}")
        print(f"Database assets:      {result.database_assets:,}")
        print(f"Database records:     {result.database_records:,}")
        print(f"Execution time:       {result.elapsed_seconds:.2f} seconds")

        print("\n[OK] Database transaction committed")
        print("=" * 70)

        return 0

    except Exception as exc:
        logger.error(
            "Database loading failed: %s",
            type(exc).__name__,
        )

        print("\n[FAILED] Historical database loading")
        print("No successful load transaction was committed.")

        if isinstance(exc, (ValueError, FileNotFoundError)):
            print(str(exc))

        return 1

    finally:
        dispose_engine()


if __name__ == "__main__":
    sys.exit(main())
