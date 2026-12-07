"""Compare historical portfolio performance and risk."""

from datetime import date
from time import perf_counter

import numpy as np
import pandas as pd

from quantscope.analytics.market_data import get_price_matrix
from quantscope.database.connection import dispose_engine
from quantscope.ingestion.universe import get_symbols
from quantscope.portfolio.allocation import (
    create_equal_weight_portfolio,
)
from quantscope.portfolio.performance import (
    PortfolioPerformanceResult,
    analyze_portfolio_performance,
)

INITIAL_CAPITAL = 100000.0


def summarize(
    result: PortfolioPerformanceResult,
) -> dict:
    """Prepare portfolio metrics for CLI presentation."""
    return {
        "Initial capital $": result.initial_capital,
        "Final wealth $": result.final_wealth,
        "Total return %": result.total_return * 100,
        "Annualized return %": (result.annualized_return * 100),
        "Arithmetic return %": (result.annualized_arithmetic_return * 100),
        "Annualized volatility %": (result.annualized_volatility * 100),
        "Annualized downside %": (result.annualized_downside_deviation * 100),
        "Sharpe ratio": result.sharpe_ratio,
        "Sortino ratio": result.sortino_ratio,
        "Maximum drawdown %": result.max_drawdown * 100,
        "Current drawdown %": (result.current_drawdown * 100),
        "Maximum DD duration": (result.max_drawdown_duration),
        "Historical VaR %": result.historical_var * 100,
        "Historical ES %": (result.historical_expected_shortfall * 100),
        "Parametric VaR %": result.parametric_var * 100,
        "Parametric ES %": (result.parametric_expected_shortfall * 100),
    }


def main() -> int:
    """Run historical portfolio strategy comparison."""
    started = perf_counter()

    print("=" * 90)
    print("QUANTSCOPE - PORTFOLIO PERFORMANCE COMPARISON")
    print("=" * 90)

    try:
        symbols = get_symbols()

        prices = get_price_matrix(
            symbols=symbols,
            start=date(2020, 1, 1),
            end=date(2025, 1, 1),
        )

        retrieved_at = perf_counter()

        weights = create_equal_weight_portfolio(symbols)

        constant_weight = analyze_portfolio_performance(
            prices,
            weights,
            strategy="constant_weight",
            initial_capital=INITIAL_CAPITAL,
        )

        buy_and_hold = analyze_portfolio_performance(
            prices,
            weights,
            strategy="buy_and_hold",
            initial_capital=INITIAL_CAPITAL,
        )

        calculated_at = perf_counter()

        comparison = pd.DataFrame(
            {
                "Constant Weight": summarize(constant_weight),
                "Buy and Hold": summarize(buy_and_hold),
            }
        )

        print("\nPortfolio configuration:")
        print("-" * 90)
        print(f"Assets:              {len(symbols)}")
        print(f"Initial capital:     ${INITIAL_CAPITAL:,.2f}")
        print(f"Return observations: {len(prices) - 1:,}")
        print(f"Annual risk-free:    {0.0:.2%}")
        print(f"Confidence level:    {0.95:.2%}")
        print(f"First date:          {prices.index[0].date()}")
        print(f"Last date:           {prices.index[-1].date()}")

        print("\nPortfolio performance comparison:")
        print("-" * 90)
        print(comparison.round(4).to_string())

        buy_and_hold_asset_values = prices.iloc[-1] / prices.iloc[0] * weights * INITIAL_CAPITAL

        final_hold_weights = buy_and_hold_asset_values / buy_and_hold_asset_values.sum()

        allocation_comparison = pd.DataFrame(
            {
                "Initial Weight %": weights * 100,
                "Constant Weight %": weights * 100,
                "Final Buy and Hold %": (final_hold_weights * 100),
            }
        )

        print("\nPortfolio allocation drift:")
        print("-" * 90)
        print(allocation_comparison.round(4).to_string())

        print("\nConcentration measurements:")
        print("-" * 90)

        print(f"Largest initial allocation: {weights.max():.4%}")

        print(f"Largest final buy-and-hold allocation: {final_hold_weights.max():.4%}")

        print(f"Largest buy-and-hold position: {final_hold_weights.idxmax()}")

        checks = {}

        for result in (constant_weight, buy_and_hold):
            prefix = result.strategy

            checks[f"{prefix}: initial capital"] = np.isclose(
                result.wealth.iloc[0],
                INITIAL_CAPITAL,
            )

            checks[f"{prefix}: observation alignment"] = result.wealth.index.equals(
                prices.index
            ) and result.returns.index.equals(prices.index[1:])

            checks[f"{prefix}: cumulative return"] = np.isclose(
                result.total_return,
                result.cumulative_returns.iloc[-1],
            )

            checks[f"{prefix}: drawdown consistency"] = np.isclose(
                result.max_drawdown,
                result.drawdowns.min(),
            )

            checks[f"{prefix}: volatility consistency"] = np.isclose(
                result.annualized_volatility,
                result.returns.std(ddof=1) * np.sqrt(252),
            )

            checks[f"{prefix}: wealth reconstruction"] = np.allclose(
                result.wealth.to_numpy()[1:],
                INITIAL_CAPITAL * np.cumprod(1.0 + result.returns.to_numpy()),
                rtol=1e-10,
                atol=1e-8,
            )

        checks["Buy-and-hold final allocation"] = np.isclose(
            final_hold_weights.sum(),
            1.0,
        )

        checks["Buy-and-hold final wealth"] = np.isclose(
            buy_and_hold_asset_values.sum(),
            buy_and_hold.final_wealth,
        )

        print("\nMathematical verification:")
        print("-" * 90)

        for name, passed in checks.items():
            status = "OK" if passed else "FAIL"
            print(f"[{status}] {name}")

        print("\nPerformance benchmark:")
        print("-" * 90)

        print(f"Database retrieval: {retrieved_at - started:.4f} seconds")

        print(f"Portfolio analysis: {calculated_at - retrieved_at:.4f} seconds")

        print(f"Complete execution: {perf_counter() - started:.4f} seconds")

        if not all(checks.values()):
            print("\nPortfolio comparison failed.")
            return 1

        print("\nAll portfolio performance checks passed.")
        print("Historical analysis only; not a forecast.")
        print("Transaction costs and taxes are excluded.")

        return 0

    except Exception as exc:
        print(f"\nVerification failed: {type(exc).__name__}")
        return 1

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
