"""Diagnose Parquet serialization and round-trip differences."""

from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from pandas.testing import assert_frame_equal

from quantscope.core.logging import configure_logging
from quantscope.ingestion.yahoo import YahooFinanceProvider
from quantscope.validation.market_data import validate_market_data


def main() -> None:
    """Compare original and serialized market data."""

    configure_logging()

    provider = YahooFinanceProvider()

    original = provider.fetch_history(
        symbol="AAPL",
        start=date(2024, 1, 1),
        end=date(2025, 1, 1),
    )

    validate_market_data(original)

    with TemporaryDirectory() as directory:
        path = Path(directory) / "diagnostic.parquet"

        original.to_parquet(
            path,
            engine="pyarrow",
            compression="snappy",
            index=False,
        )

        restored = pd.read_parquet(
            path,
            engine="pyarrow",
        )

    print("\n" + "=" * 70)
    print("QUANTSCOPE - PARQUET ROUND-TRIP DIAGNOSTICS")
    print("=" * 70)

    print(f"\nOriginal shape: {original.shape}")
    print(f"Restored shape: {restored.shape}")

    print("\nDATA TYPE COMPARISON")
    print("-" * 70)

    comparison = pd.DataFrame(
        {
            "original": original.dtypes.astype(str),
            "restored": restored.dtypes.astype(str),
        }
    )

    comparison["match"] = comparison["original"] == comparison["restored"]

    print(comparison.to_string())

    print("\nINDEX COMPARISON")
    print("-" * 70)
    print(f"Original index: {original.index}")
    print(f"Restored index: {restored.index}")

    print("\nSTRICT EQUALITY")
    print("-" * 70)

    print(f"DataFrame.equals(): {original.equals(restored)}")

    try:
        assert_frame_equal(
            original,
            restored,
            check_dtype=True,
            check_exact=True,
        )
        print("Strict comparison: PASSED")

    except AssertionError as exc:
        print("Strict comparison: FAILED")
        print(exc)

    print("\nVALUE COMPARISON WITHOUT DTYPE RESTRICTION")
    print("-" * 70)

    try:
        assert_frame_equal(
            original,
            restored,
            check_dtype=False,
            check_exact=True,
        )
        print("Value comparison: PASSED")

    except AssertionError as exc:
        print("Value comparison: FAILED")
        print(exc)

    print("\nCOLUMN-LEVEL COMPARISON")
    print("-" * 70)

    for column in original.columns:
        try:
            pd.testing.assert_series_equal(
                original[column],
                restored[column],
                check_dtype=False,
                check_exact=True,
            )

            print(f"[OK] {column}")

        except AssertionError as exc:
            print(f"[FAILED] {column}")
            print(exc)

    print("\nNUMERICAL DIFFERENCES")
    print("-" * 70)

    numeric_columns = original.select_dtypes(include="number").columns

    for column in numeric_columns:
        difference = (original[column] - restored[column]).abs().max()

        print(f"{column:<20} {difference}")

    print("\n" + "=" * 70)
    print("DIAGNOSTICS COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
