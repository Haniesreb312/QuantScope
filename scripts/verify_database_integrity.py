"""Independently verify PostgreSQL data against source Parquet datasets."""

import argparse
import sys
from datetime import date
from time import perf_counter

import pandas as pd
from sqlalchemy import text

from quantscope.core.config import get_settings
from quantscope.core.logging import configure_logging, get_logger
from quantscope.database.connection import dispose_engine
from quantscope.database.session import session_scope
from quantscope.ingestion.universe import get_asset, get_symbols

logger = get_logger(__name__)

COMPARISON_COLUMNS = [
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

NUMERIC_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "adjusted_close",
    "volume",
    "dividends",
    "stock_splits",
]

DATABASE_QUERY = text(
    """
    SELECT
        a.symbol,
        p.trading_date AS date,
        p.open,
        p.high,
        p.low,
        p.close,
        p.adjusted_close,
        p.volume,
        p.dividends,
        p.stock_splits,
        a.currency,
        p.source
    FROM market.daily_prices AS p
    JOIN market.assets AS a
        ON p.asset_id = a.asset_id
    WHERE a.symbol = :symbol
      AND p.trading_date >= :start
      AND p.trading_date < :end
    ORDER BY p.trading_date
    """
)


def normalize_dataframe(data: pd.DataFrame) -> pd.DataFrame:
    """Normalize representation without changing financial values."""

    normalized = data.loc[:, COMPARISON_COLUMNS].copy()

    normalized["date"] = pd.to_datetime(normalized["date"]).astype("datetime64[ms]")

    return normalized.sort_values(["symbol", "date"]).reset_index(drop=True)


def parse_arguments() -> argparse.Namespace:
    """Parse the historical verification period."""

    parser = argparse.ArgumentParser(description="Verify database records against Parquet files.")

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

    return parser.parse_args()


def main() -> int:
    """Compare every stored observation with its source record."""

    configure_logging()

    args = parse_arguments()
    started = perf_counter()

    if args.start >= args.end:
        print("[FAILED] Start date must be before end date.")
        return 1

    settings = get_settings()
    symbols = get_symbols()

    filename = f"{args.start.isoformat()}_{args.end.isoformat()}.parquet"

    root = settings.processed_data_dir / "market" / "daily"

    verified_assets = 0
    failed_assets = 0
    verified_records = 0

    max_numeric_differences = {column: 0.0 for column in NUMERIC_COLUMNS}

    print("\n" + "=" * 70)
    print("QUANTSCOPE - DATABASE INTEGRITY VERIFICATION")
    print("=" * 70)

    try:
        with session_scope() as session:
            session.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY"))

            for symbol in symbols:
                path = root / symbol / filename

                source = pd.read_parquet(path)
                source = normalize_dataframe(source)

                result = session.execute(
                    DATABASE_QUERY,
                    {
                        "symbol": symbol,
                        "start": args.start,
                        "end": args.end,
                    },
                )

                database = pd.DataFrame(
                    result.fetchall(),
                    columns=COMPARISON_COLUMNS,
                )

                database = normalize_dataframe(database)

                try:
                    if source.empty:
                        raise AssertionError("Source dataset is empty")

                    if source.duplicated(["symbol", "date"]).any():
                        raise AssertionError("Duplicate keys in source dataset")

                    if database.duplicated(["symbol", "date"]).any():
                        raise AssertionError("Duplicate keys in database dataset")

                    if not source["symbol"].eq(symbol).all():
                        raise AssertionError("Unexpected source symbol")

                    if source["date"].lt(pd.Timestamp(args.start)).any():
                        raise AssertionError("Source date precedes requested period")

                    if source["date"].ge(pd.Timestamp(args.end)).any():
                        raise AssertionError("Source date exceeds requested period")

                    pd.testing.assert_frame_equal(
                        source,
                        database,
                        check_dtype=False,
                        check_exact=True,
                    )

                    asset = get_asset(symbol)

                    metadata = session.execute(
                        text(
                            """
                            SELECT
                                name,
                                asset_type,
                                sector,
                                currency
                            FROM market.assets
                            WHERE symbol = :symbol
                            """
                        ),
                        {"symbol": symbol},
                    ).one()

                    expected_metadata = (
                        asset.name,
                        asset.asset_type,
                        asset.sector,
                        asset.currency,
                    )

                    if tuple(metadata) != expected_metadata:
                        raise AssertionError("Asset metadata does not match registry")

                    for column in NUMERIC_COLUMNS:
                        difference = float((source[column] - database[column]).abs().max())

                        max_numeric_differences[column] = max(
                            max_numeric_differences[column],
                            difference,
                        )

                    verified_assets += 1
                    verified_records += len(source)

                    print(f"[OK] {symbol:<6} {len(source):>5,} records | Exact match")

                except AssertionError as exc:
                    failed_assets += 1

                    print(f"[FAILED] {symbol}")
                    print(f"  {exc}")

        elapsed = perf_counter() - started

        print("\n" + "=" * 70)
        print("INTEGRITY VERIFICATION SUMMARY")
        print("=" * 70)

        print(f"Requested assets:    {len(symbols)}")
        print(f"Verified assets:     {verified_assets}")
        print(f"Failed assets:       {failed_assets}")
        print(f"Verified records:    {verified_records:,}")
        print(f"Execution time:      {elapsed:.2f} seconds")

        if verified_assets:
            print("\nMaximum absolute numerical differences")
            print("(Successfully verified assets only):")

            for column, difference in max_numeric_differences.items():
                print(f"  {column:<20} {difference:.16g}")

        if failed_assets:
            print("\n[FAILED] Data discrepancies detected.")
            return 1

        print("\n[OK] All financial observations match exactly.")
        print("[OK] Asset metadata matches the supported universe.")
        print("[OK] Read-only verification completed.")
        print("=" * 70)

        return 0

    except Exception as exc:
        logger.error(
            "Integrity verification failed: %s",
            type(exc).__name__,
        )

        return 1

    finally:
        dispose_engine()


if __name__ == "__main__":
    sys.exit(main())
