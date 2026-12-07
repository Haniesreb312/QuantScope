"""Verify portfolio returns using historical market observations."""

from datetime import date
from time import perf_counter

import numpy as np
import pandas as pd

from quantscope.analytics.dependence import (
    calculate_annualized_covariance_matrix,
    calculate_portfolio_volatility,
)
from quantscope.analytics.market_data import get_price_matrix
from quantscope.analytics.performance import (
    calculate_annualized_return,
)
from quantscope.analytics.returns import calculate_simple_returns
from quantscope.analytics.risk import calculate_annualized_volatility
from quantscope.database.connection import dispose_engine
from quantscope.ingestion.universe import get_symbols
from quantscope.portfolio.allocation import (
    calculate_capital_allocation,
    create_equal_weight_portfolio,
)
from quantscope.portfolio.expected_returns import (
    calculate_expected_portfolio_return,
    estimate_expected_returns,
)
from quantscope.portfolio.returns import (
    calculate_buy_and_hold_wealth,
    calculate_portfolio_returns,
    calculate_portfolio_wealth,
)

INITIAL_CAPITAL = 100000.0
PERIODS_PER_YEAR = 252


def main() -> int:
    """Verify portfolio construction and historical calculations."""
    started = perf_counter()

    print("=" * 90)
    print("QUANTSCOPE - PORTFOLIO RETURN VERIFICATION")
    print("=" * 90)

    try:
        symbols = get_symbols()

        prices = get_price_matrix(
            symbols=symbols,
            start=date(2020, 1, 1),
            end=date(2025, 1, 1),
        )

        retrieved_at = perf_counter()

        returns = calculate_simple_returns(prices)

        weights = create_equal_weight_portfolio(symbols)

        allocations = calculate_capital_allocation(
            weights,
            INITIAL_CAPITAL,
        )

        historical_estimates = estimate_expected_returns(
            returns,
            periods_per_year=PERIODS_PER_YEAR,
        )

        exponential_estimates = estimate_expected_returns(
            returns,
            periods_per_year=PERIODS_PER_YEAR,
            method="exponential",
            span=60,
        )

        expected_return = calculate_expected_portfolio_return(
            weights,
            historical_estimates,
        )

        exponential_return = calculate_expected_portfolio_return(
            weights,
            exponential_estimates,
        )

        portfolio_returns = calculate_portfolio_returns(
            returns,
            weights,
        )

        rebalanced_wealth = calculate_portfolio_wealth(
            portfolio_returns,
            initial_capital=INITIAL_CAPITAL,
        )

        buy_and_hold_wealth = calculate_buy_and_hold_wealth(
            prices,
            weights,
            initial_capital=INITIAL_CAPITAL,
        )

        covariance = calculate_annualized_covariance_matrix(
            returns,
            periods_per_year=PERIODS_PER_YEAR,
        )

        portfolio_volatility = calculate_portfolio_volatility(
            weights,
            covariance,
        )

        direct_volatility = calculate_annualized_volatility(
            portfolio_returns,
            periods_per_year=PERIODS_PER_YEAR,
        )

        geometric_return = calculate_annualized_return(
            portfolio_returns,
            periods_per_year=PERIODS_PER_YEAR,
        )

        calculated_at = perf_counter()

        print("\nPortfolio configuration:")
        print("-" * 90)
        print(f"Assets:               {len(symbols)}")
        print(f"Initial capital:      ${INITIAL_CAPITAL:,.2f}")
        print(f"Total allocation:     {weights.sum():.6%}")
        print(f"Observations:         {len(returns):,}")
        print(f"First price date:     {prices.index[0].date()}")
        print(f"Final price date:     {prices.index[-1].date()}")

        summary = pd.DataFrame(
            {
                "Weight %": weights * 100,
                "Capital $": allocations,
                "Historical Mean %": historical_estimates * 100,
                "Exponential Mean %": exponential_estimates * 100,
            }
        )

        print("\nAsset allocations and expected returns:")
        print("-" * 90)
        print(summary.round(4).to_string())

        print("\nPortfolio return and risk estimates:")
        print("-" * 90)
        print(f"Historical expected return: {expected_return:.4%}")
        print(f"Exponential expected return:{exponential_return:.4%}")
        print(f"Historical geometric return:{geometric_return:.4%}")
        print(f"Annualized volatility:      {portfolio_volatility:.4%}")
        print(f"Independent volatility:     {direct_volatility:.4%}")

        rebalanced_final = float(rebalanced_wealth.iloc[-1])
        buy_and_hold_final = float(buy_and_hold_wealth.iloc[-1])

        rebalanced_total = rebalanced_final / INITIAL_CAPITAL - 1.0

        buy_and_hold_total = buy_and_hold_final / INITIAL_CAPITAL - 1.0

        print("\nHistorical portfolio wealth:")
        print("-" * 90)

        print(f"Constant-weight final wealth: ${rebalanced_final:,.2f}")

        print(f"Constant-weight total return: {rebalanced_total:.4%}")

        print(f"Buy-and-hold final wealth:    ${buy_and_hold_final:,.2f}")

        print(f"Buy-and-hold total return:    {buy_and_hold_total:.4%}")

        print(f"Final wealth difference:      ${rebalanced_final - buy_and_hold_final:,.2f}")

        independent_returns = returns.mul(
            weights,
            axis="columns",
        ).sum(axis=1)

        independent_wealth = INITIAL_CAPITAL * np.prod(1.0 + independent_returns.to_numpy())

        independent_buy_and_hold = float((prices.iloc[-1] / prices.iloc[0] * allocations).sum())

        checks = {
            "Portfolio weights sum to one": np.isclose(weights.sum(), 1.0),
            "Capital allocation preserved": np.isclose(allocations.sum(), INITIAL_CAPITAL),
            "Independent portfolio return calculation": (
                np.allclose(
                    portfolio_returns,
                    independent_returns,
                )
            ),
            "Expected return consistency": np.isclose(
                expected_return,
                portfolio_returns.mean() * PERIODS_PER_YEAR,
            ),
            "Portfolio covariance consistency": np.isclose(
                portfolio_volatility,
                direct_volatility,
            ),
            "Constant-weight wealth consistency": np.isclose(
                rebalanced_final,
                independent_wealth,
            ),
            "Buy-and-hold wealth consistency": np.isclose(
                buy_and_hold_final,
                independent_buy_and_hold,
            ),
            "Finite portfolio return observations": (
                np.isfinite(portfolio_returns.to_numpy()).all()
            ),
            "Positive portfolio wealth": (
                (rebalanced_wealth > 0.0).all() and (buy_and_hold_wealth > 0.0).all()
            ),
        }

        print("\nMathematical verification:")
        print("-" * 90)

        for name, passed in checks.items():
            status = "OK" if passed else "FAIL"
            print(f"[{status}] {name}")

        print("\nPerformance benchmark:")
        print("-" * 90)

        print(f"Database retrieval: {retrieved_at - started:.4f} seconds")

        print(f"Portfolio calculations: {calculated_at - retrieved_at:.4f} seconds")

        print(f"Complete execution: {perf_counter() - started:.4f} seconds")

        if not all(checks.values()):
            print("\nPortfolio verification failed.")
            return 1

        print("\nAll portfolio verification checks passed.")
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
