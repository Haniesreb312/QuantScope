"""Verify financial return calculations using historical market data."""

from datetime import date
from time import perf_counter

import numpy as np
import pandas as pd

from quantscope.analytics.market_data import get_price_matrix
from quantscope.analytics.returns import (
    calculate_cumulative_returns,
    calculate_log_returns,
    calculate_simple_returns,
    calculate_total_return,
    calculate_wealth_index,
)
from quantscope.database.connection import dispose_engine
from quantscope.ingestion.universe import get_symbols


def main() -> int:
    """Execute historical financial return calculations."""
    started = perf_counter()

    symbols = get_symbols()

    print("=" * 76)
    print("QUANTSCOPE - FINANCIAL RETURNS VERIFICATION")
    print("=" * 76)

    try:
        prices = get_price_matrix(
            symbols=symbols,
            start=date(2020, 1, 1),
            end=date(2025, 1, 1),
        )

        retrieved_at = perf_counter()

        simple_returns = calculate_simple_returns(prices)
        log_returns = calculate_log_returns(prices)

        cumulative_returns = calculate_cumulative_returns(simple_returns)

        total_returns = calculate_total_return(prices)

        wealth_index = calculate_wealth_index(
            prices,
            initial_value=10000.0,
        )

        calculated_at = perf_counter()

        print("\nInput and output dimensions:")
        print("-" * 76)
        print(f"Price matrix:             {prices.shape}")
        print(f"Simple returns:           {simple_returns.shape}")
        print(f"Logarithmic returns:      {log_returns.shape}")
        print(f"Cumulative returns:       {cumulative_returns.shape}")
        print(f"Wealth index:             {wealth_index.shape}")
        print(f"Daily returns calculated: {simple_returns.size:,}")
        print(f"First return date:        {simple_returns.index[0].date()}")
        print(f"Last return date:         {simple_returns.index[-1].date()}")

        print("\nDaily simple returns (%):")
        print("-" * 76)
        print((simple_returns[["AAPL", "MSFT", "SPY"]].head() * 100).round(4).to_string())

        print("\nDaily logarithmic returns (%):")
        print("-" * 76)
        print((log_returns[["AAPL", "MSFT", "SPY"]].head() * 100).round(4).to_string())

        summary = pd.DataFrame(
            {
                "First Price": prices.iloc[0],
                "Last Price": prices.iloc[-1],
                "Total Return (%)": total_returns * 100,
                "Mean Daily (%)": simple_returns.mean() * 100,
                "Best Day (%)": simple_returns.max() * 100,
                "Worst Day (%)": simple_returns.min() * 100,
                "Final Wealth ($)": wealth_index.iloc[-1],
            }
        )

        summary = summary.sort_values(
            "Total Return (%)",
            ascending=False,
        )

        print("\nHistorical asset performance:")
        print("-" * 76)
        print(summary.round(4).to_string())

        print("\nHypothetical investment growth:")
        print("-" * 76)
        print("Initial investment: $10,000 per asset")
        print("Transaction costs and taxes: excluded")

        print(wealth_index[["AAPL", "MSFT", "SPY", "NVDA", "TLT"]].tail().round(2).to_string())

        np.testing.assert_allclose(
            log_returns.to_numpy(),
            np.log1p(simple_returns.to_numpy()),
            rtol=1e-10,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            cumulative_returns.iloc[-1].to_numpy(),
            total_returns.to_numpy(),
            rtol=1e-10,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            np.expm1(log_returns.sum()).to_numpy(),
            total_returns.to_numpy(),
            rtol=1e-10,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            wealth_index.iloc[-1].to_numpy(),
            10000.0 * (1.0 + total_returns.to_numpy()),
            rtol=1e-10,
            atol=1e-8,
        )

        assert len(simple_returns) == len(prices) - 1
        assert len(log_returns) == len(prices) - 1
        assert len(wealth_index) == len(prices)

        print("\nMathematical consistency checks:")
        print("-" * 76)
        print("[OK] Simple and logarithmic return relationship")
        print("[OK] Compounded and total return consistency")
        print("[OK] Logarithmic return additivity")
        print("[OK] Wealth index consistency")
        print("[OK] Return observation counts")

        print("\nPerformance benchmark:")
        print("-" * 76)
        print(f"Database retrieval: {retrieved_at - started:.4f} seconds")
        print(f"Financial calculations: {calculated_at - retrieved_at:.4f} seconds")
        print(f"Total verification: {perf_counter() - started:.4f} seconds")

        print("\nFinancial returns verification completed successfully.")

        return 0

    except Exception as exc:
        print(f"\nVerification failed: {type(exc).__name__}")
        return 1

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
