"""Verify historical portfolio benchmark comparisons against market data."""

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
        print_header("QUANTSCOPE - HISTORICAL BENCHMARK VERIFICATION")

        base = BacktestConfig(
            constraints=PortfolioConstraints(max_weight=0.60),
        )

        database_started = perf_counter()

        prices = get_price_matrix(
            SYMBOLS,
            START,
            END,
            price_field=base.price_field,
        )

        database_elapsed = perf_counter() - database_started

        benchmark_prices = prices["SPY"]

        experiments = [
            (
                "Equal weight",
                base,
                "raise",
            ),
            (
                "Minimum variance",
                replace(base, method="minimum_variance"),
                "raise",
            ),
            (
                "Maximum Sharpe with fallback",
                replace(base, method="maximum_sharpe"),
                "minimum_variance",
            ),
        ]

        checks = {}
        results = []
        summary = []

        for number, experiment in enumerate(experiments, start=1):
            name, config, fallback = experiment

            print_header(f"EXPERIMENT {number}: {name}")

            plan = build_allocation_plan(
                prices,
                config,
                fallback_policy=fallback,
            )

            execution = execute_historical_portfolio(
                prices,
                plan,
                config,
            )

            result = compare_with_benchmark(
                execution,
                benchmark_prices,
                "SPY",
            )

            results.append(result)

            aligned = benchmark_prices.loc[execution.wealth.index]

            expected_wealth = config.initial_capital * aligned / aligned.iloc[0]

            expected_returns = aligned.pct_change().iloc[1:]

            expected_active = execution.net_returns - expected_returns

            expected_tracking_error = expected_active.std(ddof=1) * np.sqrt(config.periods_per_year)

            expected_beta = execution.net_returns.cov(expected_returns) / expected_returns.var(
                ddof=1
            )

            expected_correlation = execution.net_returns.corr(expected_returns)

            expected_information_ratio = (
                expected_active.mean() * config.periods_per_year / expected_tracking_error
            )

            checks[f"{number}: benchmark wealth"] = np.allclose(
                result.benchmark_wealth,
                expected_wealth,
                rtol=1e-12,
            )

            checks[f"{number}: benchmark returns"] = np.allclose(
                result.benchmark_returns,
                expected_returns,
                atol=1e-12,
            )

            checks[f"{number}: active returns"] = np.allclose(
                result.active_returns,
                expected_active,
                atol=1e-12,
            )

            checks[f"{number}: tracking error"] = np.isclose(
                result.annualized_tracking_error,
                expected_tracking_error,
                rtol=1e-10,
            )

            checks[f"{number}: information ratio"] = np.isclose(
                result.information_ratio,
                expected_information_ratio,
                rtol=1e-10,
                atol=1e-12,
            )

            checks[f"{number}: beta"] = np.isclose(
                result.beta,
                expected_beta,
                rtol=1e-10,
            )

            checks[f"{number}: correlation"] = np.isclose(
                result.correlation,
                expected_correlation,
                rtol=1e-10,
            )

            checks[f"{number}: matching evaluation dates"] = result.benchmark_wealth.index.equals(
                execution.wealth.index
            )

            checks[f"{number}: evaluation return count"] = result.observation_count == 1196

            checks[f"{number}: excess total return"] = np.isclose(
                result.excess_total_return,
                execution.total_return - result.benchmark_total_return,
                atol=1e-12,
            )

            checks[f"{number}: relative total return"] = np.isclose(
                result.relative_total_return,
                execution.final_wealth / result.benchmark_final_wealth - 1.0,
                atol=1e-12,
            )

            checks[f"{number}: frequency partition"] = np.isclose(
                result.outperformance_frequency
                + result.underperformance_frequency
                + result.equal_performance_frequency,
                1.0,
                atol=1e-12,
            )

            checks[f"{number}: initial benchmark capital"] = (
                result.benchmark_wealth.iloc[0] == config.initial_capital
            )

            print(f"Benchmark:            {result.benchmark_name}")
            print(f"Evaluation start:     {result.evaluation_start.date()}")
            print(f"Evaluation end:       {result.evaluation_end.date()}")
            print(f"Return observations:  {result.observation_count:,}")
            print(f"Portfolio final:      {execution.final_wealth:,.2f}")
            print(f"Benchmark final:      {result.benchmark_final_wealth:,.2f}")
            print(f"Portfolio return:     {result.portfolio_total_return:.4%}")
            print(f"Benchmark return:     {result.benchmark_total_return:.4%}")
            print(f"Excess total return:  {result.excess_total_return:.4%}")
            print(f"Relative return:      {result.relative_total_return:.4%}")
            print(f"Tracking error:       {optional_number(result.annualized_tracking_error)}")
            print(f"Information ratio:    {optional_number(result.information_ratio)}")
            print(f"Beta:                 {optional_number(result.beta)}")
            print(f"Correlation:          {optional_number(result.correlation)}")
            print(f"Outperformance:       {result.outperformance_frequency:.4%}")
            print(f"Underperformance:     {result.underperformance_frequency:.4%}")
            print(f"Equal performance:    {result.equal_performance_frequency:.4%}")
            print(f"Portfolio fees:       {execution.total_transaction_cost:,.2f}")
            print(f"Fallback allocations: {plan.fallback_count}")

            summary.append(
                {
                    "strategy": name,
                    "portfolio_return_pct": result.portfolio_total_return * 100.0,
                    "benchmark_return_pct": result.benchmark_total_return * 100.0,
                    "excess_return_pct": result.excess_total_return * 100.0,
                    "tracking_error_pct": (
                        result.annualized_tracking_error * 100.0
                        if result.annualized_tracking_error is not None
                        else None
                    ),
                    "information_ratio": result.information_ratio,
                    "beta": result.beta,
                }
            )

        checks["Common benchmark across strategies"] = all(
            item.benchmark_wealth.equals(results[0].benchmark_wealth) for item in results
        )

        checks["Common evaluation observation count"] = all(
            item.observation_count == 1196 for item in results
        )

        print_header("SPY SELF-COMPARISON")

        single = replace(
            base,
            rebalance_frequency="never",
            transaction_cost_bps=0.0,
            constraints=PortfolioConstraints(),
        )

        spy_prices = prices[["SPY"]]

        spy_plan = build_allocation_plan(
            spy_prices,
            single,
        )

        spy_execution = execute_historical_portfolio(
            spy_prices,
            spy_plan,
            single,
        )

        self_comparison = compare_with_benchmark(
            spy_execution,
            benchmark_prices,
            "SPY",
        )

        checks["SPY self-comparison terminal wealth"] = np.isclose(
            spy_execution.final_wealth,
            self_comparison.benchmark_final_wealth,
            rtol=1e-10,
        )

        checks["SPY self-comparison active returns"] = np.allclose(
            self_comparison.active_returns,
            0.0,
            atol=1e-12,
        )

        checks["SPY self-comparison beta"] = np.isclose(
            self_comparison.beta,
            1.0,
            atol=1e-10,
        )

        checks["SPY self-comparison correlation"] = np.isclose(
            self_comparison.correlation,
            1.0,
            atol=1e-10,
        )

        checks["SPY self-comparison tracking error"] = (
            self_comparison.annualized_tracking_error is not None
            and self_comparison.annualized_tracking_error < 1e-12
        )

        checks["SPY self-comparison equal performance"] = (
            self_comparison.equal_performance_frequency == 1.0
        )

        print(f"SPY portfolio final:  {spy_execution.final_wealth:,.2f}")
        print(f"SPY benchmark final:  {self_comparison.benchmark_final_wealth:,.2f}")
        print(f"Beta:                 {self_comparison.beta:.8f}")
        print(f"Tracking error:       {self_comparison.annualized_tracking_error:.12f}")

        print_header("BENCHMARK COMPARISON SUMMARY")

        print(
            pd.DataFrame(summary).to_string(
                index=False,
                float_format=lambda value: f"{value:,.6f}",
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
            print("[FAIL] Historical benchmark verification failed.")
            return 1

        print("[OK] Historical benchmark verification completed.")
        return 0

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
