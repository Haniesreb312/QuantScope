"""Verify efficient frontier generation and portfolio risk decomposition."""

from datetime import date
from time import perf_counter

import numpy as np
import pandas as pd

from quantscope.analytics.dependence import (
    calculate_annualized_covariance_matrix,
)
from quantscope.analytics.market_data import get_price_matrix
from quantscope.analytics.returns import calculate_simple_returns
from quantscope.database.connection import dispose_engine
from quantscope.ingestion.universe import get_symbols
from quantscope.portfolio.allocation import (
    create_equal_weight_portfolio,
)
from quantscope.portfolio.constraints import PortfolioConstraints
from quantscope.portfolio.expected_returns import estimate_expected_returns
from quantscope.portfolio.frontier import generate_efficient_frontier
from quantscope.portfolio.optimization import optimize_maximum_sharpe
from quantscope.portfolio.risk_contribution import (
    analyze_risk_contributions,
)

FRONTIER_POINTS = 50
MAX_WEIGHT = 0.25
RISK_FREE_RATE = 0.0


def main() -> int:
    """Generate and verify historical portfolio frontier results."""
    started = perf_counter()

    print("=" * 90)
    print("QUANTSCOPE - EFFICIENT FRONTIER AND RISK CONTRIBUTIONS")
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
            periods_per_year=252,
        )

        covariance = calculate_annualized_covariance_matrix(
            returns,
            periods_per_year=252,
        )

        constraints = PortfolioConstraints(
            max_weight=MAX_WEIGHT,
        )

        frontier_started = perf_counter()

        frontier = generate_efficient_frontier(
            estimates,
            covariance,
            constraints=constraints,
            annual_risk_free_rate=RISK_FREE_RATE,
            num_points=FRONTIER_POINTS,
        )

        frontier_finished = perf_counter()

        maximum_sharpe = optimize_maximum_sharpe(
            estimates,
            covariance,
            constraints,
            RISK_FREE_RATE,
        )

        equal_weights = create_equal_weight_portfolio(
            symbols,
            constraints,
        )

        equal_risk = analyze_risk_contributions(
            equal_weights,
            covariance,
        )

        minimum_risk = analyze_risk_contributions(
            frontier.minimum_variance.weights,
            covariance,
        )

        maximum_sharpe_risk = analyze_risk_contributions(
            maximum_sharpe.weights,
            covariance,
        )

        print("\nFrontier configuration:")
        print("-" * 90)
        print(f"Assets:                   {frontier.asset_count}")
        print(f"Requested points:         {FRONTIER_POINTS}")
        print(f"Generated points:         {frontier.point_count}")
        print(f"Maximum individual weight:{MAX_WEIGHT: .2%}")
        print(f"Minimum feasible return:  {frontier.minimum_feasible_return:.4%}")
        print(f"Maximum feasible return:  {frontier.maximum_feasible_return:.4%}")

        print("\nEfficient frontier:")
        print("-" * 90)

        display = frontier.points.copy()

        display["target_return"] *= 100
        display["expected_return"] *= 100
        display["volatility"] *= 100

        display = display.rename(
            columns={
                "target_return": "Target Return %",
                "expected_return": "Expected Return %",
                "volatility": "Volatility %",
                "sharpe_ratio": "Sharpe",
                "variance": "Variance",
                "iterations": "Iterations",
            }
        )

        print(display.round(6).to_string())

        best_point = frontier.points.loc[frontier.points["sharpe_ratio"].idxmax()]

        print("\nMaximum Sharpe comparison:")
        print("-" * 90)

        print(f"Best sampled frontier Sharpe: {best_point['sharpe_ratio']:.6f}")

        print(f"Direct optimized Sharpe:      {maximum_sharpe.sharpe_ratio:.6f}")

        print(f"Best sampled expected return: {best_point['expected_return']:.4%}")

        print(f"Direct optimized return:      {maximum_sharpe.expected_return:.4%}")

        comparison = pd.DataFrame(
            {
                "Equal Weight": {
                    "Volatility %": equal_risk.portfolio_volatility * 100,
                    "Diversification Ratio": equal_risk.diversification_ratio,
                    "Concentration Index": equal_risk.concentration_index,
                    "Effective Asset Count": equal_risk.effective_asset_count,
                    "Largest Weight %": equal_risk.largest_weight * 100,
                },
                "Minimum Variance": {
                    "Volatility %": minimum_risk.portfolio_volatility * 100,
                    "Diversification Ratio": minimum_risk.diversification_ratio,
                    "Concentration Index": minimum_risk.concentration_index,
                    "Effective Asset Count": minimum_risk.effective_asset_count,
                    "Largest Weight %": minimum_risk.largest_weight * 100,
                },
                "Maximum Sharpe": {
                    "Volatility %": (maximum_sharpe_risk.portfolio_volatility * 100),
                    "Diversification Ratio": (maximum_sharpe_risk.diversification_ratio),
                    "Concentration Index": (maximum_sharpe_risk.concentration_index),
                    "Effective Asset Count": (maximum_sharpe_risk.effective_asset_count),
                    "Largest Weight %": (maximum_sharpe_risk.largest_weight * 100),
                },
            }
        )

        print("\nPortfolio diversification and concentration:")
        print("-" * 90)
        print(comparison.round(6).to_string())

        contribution_comparison = pd.DataFrame(
            {
                "Equal Weight %": (equal_risk.contributions["weight"] * 100),
                "Equal Risk %": (equal_risk.contributions["percentage_risk_contribution"] * 100),
                "Min Variance Weight %": (minimum_risk.contributions["weight"] * 100),
                "Min Variance Risk %": (
                    minimum_risk.contributions["percentage_risk_contribution"] * 100
                ),
                "Max Sharpe Weight %": (maximum_sharpe_risk.contributions["weight"] * 100),
                "Max Sharpe Risk %": (
                    maximum_sharpe_risk.contributions["percentage_risk_contribution"] * 100
                ),
            }
        )

        print("\nAsset allocations versus risk contributions:")
        print("-" * 90)
        print(contribution_comparison.round(4).to_string())

        frontier_weights = frontier.weights.to_numpy()

        independent_returns = frontier_weights @ estimates.to_numpy()

        independent_variances = np.einsum(
            "ij,jk,ik->i",
            frontier_weights,
            covariance.to_numpy(),
            frontier_weights,
        )

        checks = {
            "Requested frontier points generated": (frontier.point_count == FRONTIER_POINTS),
            "Frontier allocation totals": np.allclose(
                frontier.weights.sum(axis=1),
                1.0,
                atol=1e-10,
                rtol=0.0,
            ),
            "Frontier long-only constraints": (frontier.weights >= 0.0).all().all(),
            "Frontier maximum allocation constraints": (frontier.weights <= MAX_WEIGHT + 1e-10)
            .all()
            .all(),
            "Frontier return targets achieved": np.allclose(
                frontier.points["target_return"],
                frontier.points["expected_return"],
                atol=1e-8,
                rtol=0.0,
            ),
            "Independent expected return calculation": np.allclose(
                independent_returns,
                frontier.points["expected_return"],
            ),
            "Independent variance calculation": np.allclose(
                independent_variances,
                frontier.points["variance"],
            ),
            "Frontier volatility consistency": np.allclose(
                np.sqrt(frontier.points["variance"]),
                frontier.points["volatility"],
            ),
            "Monotonic frontier variance": (np.diff(frontier.points["variance"]) >= -1e-8).all(),
            "Global minimum-variance starting point": np.isclose(
                frontier.points.iloc[0]["variance"],
                frontier.minimum_variance.variance,
            ),
            "Maximum feasible return endpoint": np.isclose(
                frontier.points.iloc[-1]["expected_return"],
                frontier.maximum_feasible_return,
            ),
            "Direct maximum Sharpe dominates sampled frontier": (
                maximum_sharpe.sharpe_ratio >= frontier.points["sharpe_ratio"].max() - 1e-6
            ),
            "Equal-weight effective asset count": np.isclose(
                equal_risk.effective_asset_count,
                len(symbols),
            ),
        }

        for name, result in (
            ("Equal weight", equal_risk),
            ("Minimum variance", minimum_risk),
            ("Maximum Sharpe", maximum_sharpe_risk),
        ):
            checks[f"{name}: component risk reconciliation"] = np.isclose(
                result.contributions["component_risk_contribution"].sum(),
                result.portfolio_volatility,
            )

            checks[f"{name}: percentage risk reconciliation"] = np.isclose(
                result.contributions["percentage_risk_contribution"].sum(),
                1.0,
            )

            checks[f"{name}: variance reconciliation"] = np.isclose(
                result.contributions["variance_contribution"].sum(),
                result.portfolio_variance,
            )

            checks[f"{name}: diversification ratio"] = result.diversification_ratio >= 1.0 - 1e-10

        print("\nMathematical verification:")
        print("-" * 90)

        for name, passed in checks.items():
            status = "OK" if passed else "FAIL"
            print(f"[{status}] {name}")

        print("\nPerformance benchmark:")
        print("-" * 90)

        print(f"Database retrieval: {retrieved_at - started:.4f} seconds")

        print(f"Frontier generation: {frontier_finished - frontier_started:.4f} seconds")

        print(f"Complete execution: {perf_counter() - started:.4f} seconds")

        passed_count = sum(bool(value) for value in checks.values())

        print(f"\nVerification checks: {passed_count}/{len(checks)}")

        if not all(checks.values()):
            print("Frontier verification failed.")
            return 1

        print("All efficient frontier and risk contribution checks passed.")
        print("Historical estimates only; not a forecast.")

        return 0

    except Exception as exc:
        print(f"\nVerification failed: {type(exc).__name__}")
        return 1

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
