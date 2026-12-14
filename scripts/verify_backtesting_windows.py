"""Verify chronological training windows using stored market data."""

from dataclasses import replace
from datetime import date
from time import perf_counter

import numpy as np
import pandas as pd

from quantscope.analytics.market_data import get_price_matrix
from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.validation import (
    calculate_backtest_returns,
    validate_backtest_prices,
)
from quantscope.backtesting.windows import (
    build_estimation_window,
    extract_training_prices,
    extract_training_returns,
    first_execution_position,
    first_signal_position,
)
from quantscope.database.connection import dispose_engine

SYMBOLS = [
    "AAPL",
    "MSFT",
    "NVDA",
    "GOOGL",
    "AMZN",
    "META",
    "JPM",
    "GS",
    "JNJ",
    "XOM",
    "SPY",
    "QQQ",
    "GLD",
    "TLT",
    "IWM",
]

START = date(2020, 1, 1)
END = date(2025, 1, 1)


def print_header(title: str) -> None:
    print()
    print("=" * 76)
    print(title)
    print("=" * 76)


def main() -> int:
    started = perf_counter()

    try:
        print_header("QUANTSCOPE - BACKTESTING WINDOW VERIFICATION")

        config = BacktestConfig()

        database_started = perf_counter()

        retrieved = get_price_matrix(
            SYMBOLS,
            START,
            END,
            price_field=config.price_field,
        )

        database_elapsed = perf_counter() - database_started

        prices = validate_backtest_prices(
            retrieved,
            config,
        )

        returns = calculate_backtest_returns(
            prices,
            config,
        )

        print(f"Assets:                  {prices.shape[1]}")
        print(f"Historical prices:       {len(prices):,}")
        print(f"Historical returns:      {len(returns):,}")
        print(f"Historical start:        {prices.index[0].date()}")
        print(f"Historical end:          {prices.index[-1].date()}")
        print(f"First signal position:   {first_signal_position(config)}")
        print(f"First execution position:{first_execution_position(config):>5}")
        print(f"Rolling lookback:        {config.lookback}")
        print(f"Execution delay:         {config.execution_delay}")

        checks = {
            "Historical price count": len(prices) == 1258,
            "Historical return count": len(returns) == 1257,
            "Asset ordering": prices.columns.tolist() == SYMBOLS,
            "Finite historical returns": np.isfinite(returns.to_numpy()).all(),
            "Positive historical prices": (prices.to_numpy() > 0.0).all(),
            "Return date alignment": returns.index.equals(prices.index[1:]),
        }

        signal_positions = [
            60,
            126,
            252,
            504,
            756,
            1008,
            len(prices) - config.execution_delay - 2,
        ]

        print_header("ROLLING AND EXPANDING WINDOWS")

        for window_type in ("rolling", "expanding"):
            current = replace(
                config,
                window_type=window_type,
            )

            print()
            print(f"Window type: {window_type}")
            print("-" * 76)

            for signal in signal_positions:
                window = build_estimation_window(
                    prices.index,
                    signal,
                    current,
                )

                training_prices = extract_training_prices(
                    prices,
                    window,
                )

                training_returns = extract_training_returns(
                    returns,
                    window,
                )

                expected_count = (
                    min(signal, current.lookback) if window_type == "rolling" else signal
                )

                expected_returns = training_prices.pct_change().iloc[1:]

                valid_count = (
                    len(training_returns) == expected_count
                    and len(training_prices) == expected_count + 1
                )

                valid_chronology = (
                    training_returns.index[-1] == window.signal_date
                    and window.signal_date < window.execution_date
                    and (training_returns.index < window.execution_date).all()
                )

                valid_returns = np.allclose(
                    training_returns.to_numpy(),
                    expected_returns.to_numpy(),
                    rtol=1e-12,
                    atol=1e-14,
                )

                label = f"{window_type} signal {signal}"

                checks[f"{label}: count"] = valid_count

                checks[f"{label}: chronology"] = valid_chronology

                checks[f"{label}: returns"] = valid_returns

                print(
                    f"Signal {window.signal_date.date()} | "
                    f"Execute {window.execution_date.date()} | "
                    f"Training returns {len(training_returns):>4}"
                )

        print_header("LOOK-AHEAD BIAS PREVENTION")

        signal = 504

        for window_type in ("rolling", "expanding"):
            current = replace(
                config,
                window_type=window_type,
            )

            window = build_estimation_window(
                prices.index,
                signal,
                current,
            )

            original_prices = extract_training_prices(
                prices,
                window,
            )

            original_returns = extract_training_returns(
                returns,
                window,
            )

            modified = prices.copy(deep=True)

            modified.iloc[signal + 1 :, :] *= 2.0

            modified_returns = calculate_backtest_returns(
                modified,
                current,
            )

            changed_prices = extract_training_prices(
                modified,
                window,
            )

            changed_returns = extract_training_returns(
                modified_returns,
                window,
            )

            checks[f"{window_type}: future price isolation"] = original_prices.equals(
                changed_prices
            )

            checks[f"{window_type}: future return isolation"] = original_returns.equals(
                changed_returns
            )

            pd.testing.assert_frame_equal(
                original_prices,
                changed_prices,
            )

            pd.testing.assert_frame_equal(
                original_returns,
                changed_returns,
            )

            print(
                f"[OK] {window_type}: doubling all prices after "
                f"{window.signal_date.date()} did not change "
                "the training data."
            )

        print_header("VERIFICATION SUMMARY")

        for name, passed in checks.items():
            status = "OK" if passed else "FAIL"
            print(f"[{status}] {name}")

        successful = sum(bool(value) for value in checks.values())

        print()
        print(f"Verification checks: {successful}/{len(checks)}")
        print(f"Database retrieval:  {database_elapsed:.4f} s")
        print(f"Total execution:     {perf_counter() - started:.4f} s")

        if successful != len(checks):
            print("[FAIL] Historical window verification failed.")
            return 1

        print("[OK] Historical window verification completed.")
        return 0

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
