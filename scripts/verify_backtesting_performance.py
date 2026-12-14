"""Verify historical portfolio performance using PostgreSQL market data."""

from dataclasses import replace
from datetime import date
from time import perf_counter

import numpy as np
import pandas as pd

from quantscope.analytics.market_data import get_price_matrix
from quantscope.backtesting.allocation import build_allocation_plan
from quantscope.backtesting.benchmark import compare_with_benchmark
from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.execution import execute_historical_portfolio
from quantscope.backtesting.performance import analyze_backtest_performance
from quantscope.database.connection import dispose_engine
from quantscope.portfolio.constraints import PortfolioConstraints

SYMBOLS = ["AAPL", "MSFT", "SPY"]

START = date(2020, 1, 1)
END = date(2025, 1, 1)


def print_header(title: str) -> None:
    print()
    print("=" * 90)
    print(title)
    print("=" * 90)


def optional_number(value: float | None) -> str:
    """Format an optional financial statistic."""
    return "Undefined" if value is None else f"{value:.6f}"


def main() -> int:
    started = perf_counter()

    try:
        print_header("QUANTSCOPE - BACKTESTING PERFORMANCE VERIFICATION")

        base = BacktestConfig(
            constraints=PortfolioConstraints(max_weight=0.60),
            annual_risk_free_rate=0.02,
        )

        database_started = perf_counter()

        prices = get_price_matrix(
            SYMBOLS,
            START,
            END,
            price_field=base.price_field,
        )

        database_elapsed = perf_counter() - database_started

        experiments = [
            (
                "Equal weight - monthly",
                prices,
                base,
                "raise",
            ),
            (
                "Equal weight - buy and hold",
                prices,
                replace(
                    base,
                    rebalance_frequency="never",
                ),
                "raise",
            ),
            (
                "Minimum variance - monthly",
                prices,
                replace(
                    base,
                    method="minimum_variance",
                ),
                "raise",
            ),
            (
                "Maximum Sharpe with fallback",
                prices,
                replace(
                    base,
                    method="maximum_sharpe",
                ),
                "minimum_variance",
            ),
            (
                "SPY - frictionless buy and hold",
                prices[["SPY"]],
                replace(
                    base,
                    rebalance_frequency="never",
                    transaction_cost_bps=0.0,
                    constraints=PortfolioConstraints(),
                ),
                "raise",
            ),
        ]

        checks = {}
        summary = []

        for number, experiment in enumerate(experiments, start=1):
            name, current_prices, config, fallback = experiment

            print_header(f"EXPERIMENT {number}: {name}")

            plan = build_allocation_plan(
                current_prices,
                config,
                fallback_policy=fallback,
            )

            execution = execute_historical_portfolio(
                current_prices,
                plan,
                config,
            )

            performance = analyze_backtest_performance(execution)

            benchmark = compare_with_benchmark(
                execution,
                prices["SPY"],
                "SPY",
            )

            returns = execution.net_returns

            expected_total_return = execution.final_wealth / config.initial_capital - 1.0

            expected_annualized_return = (execution.final_wealth / config.initial_capital) ** (
                config.periods_per_year / len(returns)
            ) - 1.0

            expected_volatility = returns.std(ddof=1) * np.sqrt(config.periods_per_year)

            periodic_risk_free = (1.0 + config.annual_risk_free_rate) ** (
                1.0 / config.periods_per_year
            ) - 1.0

            expected_sharpe = (
                (returns.mean() - periodic_risk_free)
                * config.periods_per_year
                / expected_volatility
            )

            peaks = execution.wealth.cummax().clip(lower=config.initial_capital)

            expected_drawdowns = execution.wealth / peaks - 1.0

            expected_downside = float(
                np.sqrt(
                    np.mean(
                        np.minimum(
                            returns.to_numpy() - periodic_risk_free,
                            0.0,
                        )
                        ** 2
                    )
                    * config.periods_per_year
                )
            )

            expected_sortino = (
                (returns.mean() - periodic_risk_free) * config.periods_per_year / expected_downside
            )

            checks[f"{number}: total return"] = np.isclose(
                performance.total_return,
                expected_total_return,
                atol=1e-12,
            )

            checks[f"{number}: annualized return"] = np.isclose(
                performance.annualized_return,
                expected_annualized_return,
                rtol=1e-10,
            )

            checks[f"{number}: annualized volatility"] = np.isclose(
                performance.annualized_volatility,
                expected_volatility,
                rtol=1e-10,
            )

            checks[f"{number}: Sharpe ratio"] = np.isclose(
                performance.sharpe_ratio,
                expected_sharpe,
                rtol=1e-10,
            )

            checks[f"{number}: downside deviation"] = np.isclose(
                performance.annualized_downside_deviation,
                expected_downside,
                rtol=1e-10,
            )

            checks[f"{number}: Sortino ratio"] = np.isclose(
                performance.sortino_ratio,
                expected_sortino,
                rtol=1e-10,
            )

            checks[f"{number}: drawdown series"] = np.allclose(
                performance.drawdowns,
                expected_drawdowns,
                atol=1e-12,
            )

            checks[f"{number}: maximum drawdown"] = np.isclose(
                performance.maximum_drawdown,
                expected_drawdowns.min(),
                atol=1e-12,
            )

            checks[f"{number}: historical VaR"] = np.isclose(
                performance.historical_value_at_risk,
                np.quantile(
                    -returns.to_numpy(),
                    config.confidence_level,
                    method="inverted_cdf",
                ),
                atol=1e-12,
            )

            checks[f"{number}: Expected Shortfall ordering"] = (
                performance.historical_expected_shortfall
                >= performance.historical_value_at_risk - 1e-12
            )

            checks[f"{number}: return classification"] = (
                performance.profitable_periods
                + performance.losing_periods
                + performance.flat_periods
                == len(returns)
            )

            checks[f"{number}: transaction fee accounting"] = np.isclose(
                performance.total_transaction_cost,
                execution.transaction_costs.sum(),
                atol=1e-8,
            )

            checks[f"{number}: benchmark return agreement"] = np.isclose(
                performance.total_return,
                benchmark.portfolio_total_return,
                atol=1e-12,
            )

            checks[f"{number}: evaluation return count"] = performance.observation_count == 1196

            checks[f"{number}: fallback accounting"] = (
                performance.fallback_count == plan.fallback_count
            )

            print(f"Evaluation start:     {performance.evaluation_start.date()}")
            print(f"Evaluation end:       {performance.evaluation_end.date()}")
            print(f"Return observations:  {performance.observation_count:,}")
            print(f"Final wealth:         {performance.final_wealth:,.2f}")
            print(f"Total return:         {performance.total_return:.4%}")
            print(f"Annualized return:    {performance.annualized_return:.4%}")
            print(f"Annualized volatility: {performance.annualized_volatility:.4%}")
            print(f"Sharpe ratio:         {optional_number(performance.sharpe_ratio)}")
            print(f"Sortino ratio:        {optional_number(performance.sortino_ratio)}")
            print(f"Calmar ratio:         {optional_number(performance.calmar_ratio)}")
            print(f"Maximum drawdown:     {performance.maximum_drawdown:.4%}")
            print(f"Drawdown peak:        {performance.drawdown_peak_date.date()}")
            print(f"Drawdown trough:      {performance.drawdown_trough_date.date()}")
            print(f"Drawdown recovered:   {performance.recovered}")
            print(
                f"Longest underwater:   {performance.longest_underwater_observations} observations"
            )
            print(f"Historical VaR:       {performance.historical_value_at_risk:.4%}")
            print(f"Expected Shortfall:   {performance.historical_expected_shortfall:.4%}")
            print(f"Effective tail count: {performance.effective_tail_observations:.2f}")
            print(f"Win rate:             {performance.win_rate:.4%}")
            print(f"Profit factor:        {optional_number(performance.profit_factor)}")
            print(f"Transaction fees:     {performance.total_transaction_cost:,.2f}")
            print(f"Annualized turnover:  {performance.annualized_rebalance_turnover:.4f}")
            print(f"Fallback allocations: {performance.fallback_count}")
            print(f"Excess benchmark return: {benchmark.excess_total_return:.4%}")

            summary.append(
                {
                    "strategy": name,
                    "final_wealth": performance.final_wealth,
                    "return_pct": performance.total_return * 100.0,
                    "annualized_pct": performance.annualized_return * 100.0,
                    "volatility_pct": (performance.annualized_volatility * 100.0),
                    "sharpe": performance.sharpe_ratio,
                    "sortino": performance.sortino_ratio,
                    "drawdown_pct": (performance.maximum_drawdown * 100.0),
                    "var_pct": (performance.historical_value_at_risk * 100.0),
                    "es_pct": (performance.historical_expected_shortfall * 100.0),
                    "fees": performance.total_transaction_cost,
                }
            )

        print_header("HISTORICAL PERFORMANCE COMPARISON")

        print(
            pd.DataFrame(summary).to_string(
                index=False,
                float_format=lambda value: f"{value:,.4f}",
            )
        )

        print_header("VERIFICATION SUMMARY")

        for label, passed in checks.items():
            status = "OK" if passed else "FAIL"
            print(f"[{status}] {label}")

        successful = sum(bool(value) for value in checks.values())

        print()
        print(f"Verification checks: {successful}/{len(checks)}")
        print(f"Database retrieval:  {database_elapsed:.4f} s")
        print(f"Total execution:     {perf_counter() - started:.4f} s")

        if successful != len(checks):
            print("[FAIL] Historical performance verification failed.")
            return 1

        print("[OK] Historical performance verification completed.")
        return 0

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
