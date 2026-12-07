"""Verify numerical optimization using historical market data."""

from datetime import date
from time import perf_counter

import numpy as np
import pandas as pd

from quantscope.analytics.dependence import (
    calculate_annualized_covariance_matrix,
    calculate_portfolio_volatility,
)
from quantscope.analytics.market_data import get_price_matrix
from quantscope.analytics.returns import calculate_simple_returns
from quantscope.database.connection import dispose_engine
from quantscope.ingestion.universe import get_symbols
from quantscope.portfolio.allocation import (
    create_equal_weight_portfolio,
)
from quantscope.portfolio.constraints import PortfolioConstraints
from quantscope.portfolio.expected_returns import (
    calculate_expected_portfolio_return,
    estimate_expected_returns,
)
from quantscope.portfolio.optimization import (
    calculate_feasible_return_range,
    optimize_maximum_sharpe,
    optimize_minimum_variance,
    optimize_target_return,
)

RISK_FREE_RATE = 0.0
MAX_WEIGHT = 0.25
PERIODS_PER_YEAR = 252


def main() -> int:
    """Verify constrained portfolio optimization."""
    started = perf_counter()

    print("=" * 90)
    print("QUANTSCOPE - PORTFOLIO OPTIMIZATION VERIFICATION")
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

        estimates = estimate_expected_returns(
            returns,
            periods_per_year=PERIODS_PER_YEAR,
        )

        covariance = calculate_annualized_covariance_matrix(
            returns,
            periods_per_year=PERIODS_PER_YEAR,
        )

        constraints = PortfolioConstraints(
            min_weight=0.0,
            max_weight=MAX_WEIGHT,
        )

        equal_weights = create_equal_weight_portfolio(
            symbols,
            constraints,
        )

        equal_return = calculate_expected_portfolio_return(
            equal_weights,
            estimates,
        )

        equal_volatility = calculate_portfolio_volatility(
            equal_weights,
            covariance,
        )

        equal_sharpe = (equal_return - RISK_FREE_RATE) / equal_volatility

        optimization_started = perf_counter()

        minimum = optimize_minimum_variance(
            estimates,
            covariance,
            constraints,
            RISK_FREE_RATE,
        )

        maximum_sharpe = optimize_maximum_sharpe(
            estimates,
            covariance,
            constraints,
            RISK_FREE_RATE,
        )

        minimum_feasible, maximum_feasible = calculate_feasible_return_range(
            estimates,
            constraints,
        )

        # Choose a feasible target on the upper efficient branch.
        target = (minimum.expected_return + maximum_feasible) / 2.0

        target_portfolio = optimize_target_return(
            estimates,
            covariance,
            target_return=target,
            constraints=constraints,
            annual_risk_free_rate=RISK_FREE_RATE,
        )

        optimization_finished = perf_counter()

        print("\nOptimization configuration:")
        print("-" * 90)
        print(f"Assets:                   {len(symbols)}")
        print(f"Return observations:      {len(returns):,}")
        print(f"Minimum asset weight:      {0.0:.2%}")
        print(f"Maximum asset weight:      {MAX_WEIGHT:.2%}")
        print(f"Annual risk-free rate:     {RISK_FREE_RATE:.2%}")
        print(f"Minimum feasible return:   {minimum_feasible:.4%}")
        print(f"Maximum feasible return:   {maximum_feasible:.4%}")
        print(f"Selected target return:    {target:.4%}")

        summary = pd.DataFrame(
            {
                "Equal Weight": {
                    "Expected Return %": equal_return * 100,
                    "Volatility %": equal_volatility * 100,
                    "Sharpe Ratio": equal_sharpe,
                    "Variance": equal_volatility**2,
                },
                "Minimum Variance": {
                    "Expected Return %": minimum.expected_return * 100,
                    "Volatility %": minimum.volatility * 100,
                    "Sharpe Ratio": minimum.sharpe_ratio,
                    "Variance": minimum.variance,
                },
                "Maximum Sharpe": {
                    "Expected Return %": maximum_sharpe.expected_return * 100,
                    "Volatility %": maximum_sharpe.volatility * 100,
                    "Sharpe Ratio": maximum_sharpe.sharpe_ratio,
                    "Variance": maximum_sharpe.variance,
                },
                "Target Return": {
                    "Expected Return %": target_portfolio.expected_return * 100,
                    "Volatility %": target_portfolio.volatility * 100,
                    "Sharpe Ratio": target_portfolio.sharpe_ratio,
                    "Variance": target_portfolio.variance,
                },
            }
        )

        print("\nPortfolio optimization results:")
        print("-" * 90)
        print(summary.round(6).to_string())

        allocations = pd.DataFrame(
            {
                "Equal Weight %": equal_weights * 100,
                "Minimum Variance %": minimum.weights * 100,
                "Maximum Sharpe %": maximum_sharpe.weights * 100,
                "Target Return %": target_portfolio.weights * 100,
            }
        )

        print("\nPortfolio allocations:")
        print("-" * 90)
        print(allocations.round(4).to_string())

        print("\nSolver iterations:")
        print("-" * 90)
        print(f"Minimum variance: {minimum.iterations}")
        print(f"Maximum Sharpe:   {maximum_sharpe.iterations}")
        print(f"Target return:    {target_portfolio.iterations}")

        checks = {}

        for result in (
            minimum,
            maximum_sharpe,
            target_portfolio,
        ):
            prefix = result.method

            checks[f"{prefix}: fully invested"] = np.isclose(
                result.weights.sum(),
                1.0,
                atol=1e-10,
                rtol=0.0,
            )

            checks[f"{prefix}: long-only"] = (result.weights >= 0.0).all()

            checks[f"{prefix}: maximum allocation"] = (result.weights <= MAX_WEIGHT + 1e-10).all()

            independent_return = calculate_expected_portfolio_return(
                result.weights,
                estimates,
            )

            independent_volatility = calculate_portfolio_volatility(
                result.weights,
                covariance,
            )

            checks[f"{prefix}: expected return consistency"] = np.isclose(
                result.expected_return,
                independent_return,
            )

            checks[f"{prefix}: volatility consistency"] = np.isclose(
                result.volatility,
                independent_volatility,
            )

            checks[f"{prefix}: finite financial metrics"] = np.isfinite(
                [
                    result.expected_return,
                    result.volatility,
                    result.variance,
                    result.sharpe_ratio,
                ]
            ).all()

        checks["Minimum variance improves equal-weight risk"] = (
            minimum.volatility <= equal_volatility + 1e-8
        )

        checks["Maximum Sharpe improves equal-weight ratio"] = (
            maximum_sharpe.sharpe_ratio >= equal_sharpe - 1e-8
        )

        checks["Maximum Sharpe improves minimum-variance ratio"] = (
            maximum_sharpe.sharpe_ratio >= minimum.sharpe_ratio - 1e-8
        )

        checks["Target return achieved"] = np.isclose(
            target_portfolio.expected_return,
            target,
            atol=1e-8,
            rtol=0.0,
        )

        checks["Target portfolio risk above global minimum"] = (
            target_portfolio.volatility >= minimum.volatility - 1e-8
        )

        # Compare against a reproducible sample of feasible portfolios.
        rng = np.random.default_rng(42)

        random_weights = rng.dirichlet(
            np.ones(len(symbols)),
            size=20000,
        )

        feasible_weights = random_weights[(random_weights <= MAX_WEIGHT).all(axis=1)]

        if len(feasible_weights) == 0:
            print("No feasible random reference portfolios generated.")
            return 1

        random_returns = feasible_weights @ estimates.to_numpy()

        random_variances = np.einsum(
            "ij,jk,ik->i",
            feasible_weights,
            covariance.to_numpy(),
            feasible_weights,
        )

        random_volatilities = np.sqrt(random_variances)

        random_sharpes = (random_returns - RISK_FREE_RATE) / random_volatilities

        checks["Minimum variance beats random reference portfolios"] = (
            minimum.variance <= random_variances.min() + 1e-8
        )

        checks["Maximum Sharpe beats random reference portfolios"] = (
            maximum_sharpe.sharpe_ratio >= random_sharpes.max() - 1e-8
        )

        print("\nRandom portfolio reference experiment:")
        print("-" * 90)
        print(f"Generated portfolios:       {len(random_weights):,}")
        print(f"Feasible portfolios:        {len(feasible_weights):,}")
        print(f"Lowest random volatility:   {random_volatilities.min():.4%}")
        print(f"Highest random Sharpe:      {random_sharpes.max():.6f}")

        print("\nMathematical verification:")
        print("-" * 90)

        for name, passed in checks.items():
            status = "OK" if passed else "FAIL"
            print(f"[{status}] {name}")

        print("\nPerformance benchmark:")
        print("-" * 90)
        print(f"Database retrieval: {retrieved_at - started:.4f} seconds")
        print(f"Optimization:       {optimization_finished - optimization_started:.4f} seconds")
        print(f"Complete execution: {perf_counter() - started:.4f} seconds")

        passed_count = sum(bool(value) for value in checks.values())

        print(f"\nVerification checks: {passed_count}/{len(checks)}")

        if not all(checks.values()):
            print("Portfolio optimization verification failed.")
            return 1

        print("All portfolio optimization checks passed.")
        print("Historical estimates only; not investment recommendations.")

        return 0

    except Exception as exc:
        print(f"\nVerification failed: {type(exc).__name__}")
        return 1

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
