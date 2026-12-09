"""Verify the complete QuantScope Monte Carlo simulation service."""

from dataclasses import replace
from datetime import date
from time import perf_counter

import numpy as np
import pandas as pd

from quantscope.analytics.market_data import get_price_matrix
from quantscope.database.connection import dispose_engine
from quantscope.portfolio.constraints import PortfolioConstraints
from quantscope.portfolio.service import PortfolioConfig
from quantscope.simulation.config import SimulationConfig
from quantscope.simulation.scenarios import get_predefined_scenario
from quantscope.simulation.service import (
    simulate_market_portfolio,
    simulate_portfolio,
)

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


def print_result(label, result):
    """Print the primary simulation service outputs."""
    statistics = result.statistics
    risk = result.risk

    print("\n" + "=" * 85)
    print(label)
    print("=" * 85)

    print(f"Method:                  {result.config.method}")
    print(f"Strategy:                {result.config.strategy}")
    print(f"Scenario:                {result.scenario.name}")
    print(f"Assets:                  {result.asset_count}")
    print(f"Historical observations: {result.historical_price_observations}")
    print(f"Simulations:             {result.simulation_count:,}")
    print(f"Horizon:                 {result.horizon}")
    print(f"Effective seed:          {result.effective_seed}")
    print(f"Completed batches:       {result.batch_count}")
    print(f"Wealth dimensions:       {result.wealth_paths.shape}")

    print(f"Initial capital:         ${result.config.initial_capital:,.2f}")

    print(f"Mean terminal wealth:    ${statistics.mean_terminal_wealth:,.2f}")

    print(f"Median terminal wealth:  ${statistics.median_terminal_wealth:,.2f}")

    print(f"Mean terminal return:    {statistics.mean_return:.4%}")

    print(f"Probability of loss:     {statistics.probability_of_loss:.4%}")

    print(f"Probability of target:   {statistics.probability_of_target:.4%}")

    print(f"Value at Risk:           {risk.value_at_risk:.4%}")

    print(f"Expected Shortfall:      {risk.expected_shortfall:.4%}")

    print(f"Mean maximum drawdown:   {risk.mean_maximum_drawdown:.4%}")

    print(f"Worst maximum drawdown:  {risk.worst_maximum_drawdown:.4%}")

    print(f"Retained wealth memory:  {result.wealth_memory_bytes / 1048576:.4f} MiB")

    allocations = pd.DataFrame(
        {
            "Weight": result.weights,
            "Capital": result.capital_allocations,
        }
    )

    print("\nPortfolio allocations:")

    print(allocations.to_string(float_format=lambda x: f"{x:,.6f}"))


def validate_result(result):
    """Check core simulation result invariants."""
    wealth = result.wealth_paths
    statistics = result.statistics
    risk = result.risk
    config = result.config

    return bool(
        wealth.shape == config.wealth_shape
        and np.isfinite(wealth).all()
        and (wealth > 0.0).all()
        and (wealth[:, 0] == config.initial_capital).all()
        and np.isclose(result.weights.sum(), 1.0)
        and np.isclose(
            result.capital_allocations.sum(),
            config.initial_capital,
        )
        and np.array_equal(
            statistics.terminal_wealth,
            wealth[:, -1],
        )
        and risk.expected_shortfall >= risk.value_at_risk - 1e-12
        and np.isclose(
            statistics.probability_of_loss
            + statistics.probability_of_profit
            + statistics.probability_of_break_even,
            1.0,
        )
        and not wealth.flags.writeable
    )


def main() -> int:
    """Run integrated Monte Carlo verification experiments."""
    started = perf_counter()

    config = SimulationConfig(
        target_return=0.10,
        seed=42,
    )

    print("=" * 85)
    print("QUANTSCOPE - UNIFIED SIMULATION SERVICE VERIFICATION")
    print("=" * 85)

    try:
        retrieval_start = perf_counter()

        prices = get_price_matrix(
            SYMBOLS,
            START,
            END,
            price_field=config.price_field,
        )

        retrieval_time = perf_counter() - retrieval_start

        baseline = simulate_portfolio(
            prices,
            config,
        )

        print_result(
            "EXPERIMENT 1 - GBM EQUAL-WEIGHT BASELINE",
            baseline,
        )

        market_baseline = simulate_market_portfolio(
            SYMBOLS,
            START,
            END,
            config,
        )

        market_equivalence = np.allclose(
            baseline.wealth_paths,
            market_baseline.wealth_paths,
            rtol=1e-12,
            atol=1e-8,
        )

        market_valid = validate_result(market_baseline)

        del market_baseline

        bootstrap = simulate_portfolio(
            prices,
            replace(
                config,
                method="historical_bootstrap",
                strategy="buy_and_hold",
            ),
        )

        print_result(
            "EXPERIMENT 2 - BOOTSTRAP BUY AND HOLD",
            bootstrap,
        )

        bootstrap_valid = validate_result(bootstrap)

        del bootstrap

        optimization_config = PortfolioConfig(
            method="maximum_sharpe",
            constraints=PortfolioConstraints(
                max_weight=0.25,
            ),
            include_frontier=False,
        )

        optimized = simulate_portfolio(
            prices,
            config,
            portfolio_config=optimization_config,
        )

        print_result(
            "EXPERIMENT 3 - GBM MAXIMUM-SHARPE PORTFOLIO",
            optimized,
        )

        optimized_valid = validate_result(optimized)

        optimization_alignment = optimized.portfolio_analysis is not None and np.allclose(
            optimized.weights,
            optimized.portfolio_analysis.weights,
            atol=1e-10,
        )

        optimized_cap = optimized.weights.max() <= 0.25 + 1e-10

        del optimized

        stress = simulate_portfolio(
            prices,
            replace(
                config,
                method="historical_bootstrap",
            ),
            scenario=get_predefined_scenario("severe_stress"),
        )

        print_result(
            "EXPERIMENT 4 - SEVERE STRESS BOOTSTRAP",
            stress,
        )

        stress_valid = validate_result(stress)

        stress_scenario_preserved = stress.scenario.name == "severe_stress"

        del stress

        custom_weights = pd.Series(
            [0.25, 0.25, 0.20, 0.20, 0.10],
            index=[
                "AAPL",
                "MSFT",
                "SPY",
                "GLD",
                "TLT",
            ],
        )

        custom = simulate_portfolio(
            prices[custom_weights.index.tolist()],
            replace(
                config,
                num_simulations=2000,
                horizon=126,
                initial_capital=25_000,
                method="historical_bootstrap",
            ),
            weights=custom_weights,
        )

        print_result(
            "EXPERIMENT 5 - CUSTOM FIVE-ASSET PORTFOLIO",
            custom,
        )

        custom_valid = validate_result(custom)

        custom_alignment = np.allclose(
            custom.weights,
            custom_weights,
        )

        custom_shape = custom.wealth_paths.shape == (2000, 127)

        del custom

        short_config = replace(
            config,
            num_simulations=200,
            horizon=20,
            seed=None,
        )

        unseeded = simulate_portfolio(
            prices,
            short_config,
        )

        repeated = simulate_portfolio(
            prices,
            replace(
                short_config,
                seed=unseeded.effective_seed,
            ),
        )

        replay_valid = np.array_equal(
            unseeded.wealth_paths,
            repeated.wealth_paths,
        )

        checks = {
            "Baseline result invariants": validate_result(baseline),
            "Market result invariants": market_valid,
            "Market and direct service equivalence": (market_equivalence),
            "Bootstrap result invariants": bootstrap_valid,
            "Optimized result invariants": optimized_valid,
            "Portfolio optimization weight alignment": (optimization_alignment),
            "Maximum allocation constraint": optimized_cap,
            "Stress result invariants": stress_valid,
            "Stress scenario preserved": (stress_scenario_preserved),
            "Custom result invariants": custom_valid,
            "Custom allocation alignment": custom_alignment,
            "Custom horizon and simulation count": custom_shape,
            "Unseeded experiment reproducibility": replay_valid,
            "Complete historical asset universe": (baseline.assets == tuple(SYMBOLS)),
            "Complete historical observations": (baseline.historical_price_observations == 1258),
            "Correct default batch count": (baseline.batch_count == 19),
            "Historical baseline reconciliation": (
                np.isclose(
                    baseline.statistics.mean_terminal_wealth,
                    125422.2151,
                    atol=0.01,
                    rtol=0.0,
                )
            ),
        }

        print("\n" + "=" * 85)
        print("INDEPENDENT SERVICE VERIFICATION")
        print("=" * 85)

        for name, passed in checks.items():
            status = "OK" if passed else "FAIL"
            print(f"[{status}] {name}")

        passed_count = sum(bool(value) for value in checks.values())

        print(f"\nInitial database retrieval: {retrieval_time:.4f} seconds")

        print(f"Complete execution: {perf_counter() - started:.4f} seconds")

        print(f"Verification checks: {passed_count}/{len(checks)}")

        if passed_count != len(checks):
            print("Unified simulation service verification failed.")
            return 1

        print("\nUnified Monte Carlo simulation service verification passed.")

        return 0

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
