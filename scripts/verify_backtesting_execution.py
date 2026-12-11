"""Verify historical portfolio execution using PostgreSQL market data."""

from dataclasses import replace
from datetime import date
from time import perf_counter

import numpy as np
import pandas as pd

from quantscope.analytics.market_data import get_price_matrix
from quantscope.backtesting.allocation import build_allocation_plan
from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.execution import execute_historical_portfolio
from quantscope.database.connection import dispose_engine
from quantscope.portfolio.constraints import PortfolioConstraints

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
    print("=" * 90)
    print(title)
    print("=" * 90)


def main() -> int:
    started = perf_counter()

    try:
        print_header("QUANTSCOPE - HISTORICAL PORTFOLIO EXECUTION VERIFICATION")

        base = BacktestConfig()

        database_started = perf_counter()

        prices = get_price_matrix(
            SYMBOLS,
            START,
            END,
            price_field=base.price_field,
        )

        database_elapsed = perf_counter() - database_started

        print(f"Assets:              {prices.shape[1]}")
        print(f"Price observations:  {len(prices):,}")
        print(f"Initial capital:     {base.initial_capital:,.2f}")
        print(f"Transaction costs:   {base.transaction_cost_bps} bps")

        optimized_prices = prices[["AAPL", "MSFT", "SPY"]]

        experiments = [
            (
                "Equal weight - monthly - no fees",
                prices,
                replace(
                    base,
                    transaction_cost_bps=0.0,
                ),
                "raise",
            ),
            (
                "Equal weight - monthly - 10 bps",
                prices,
                base,
                "raise",
            ),
            (
                "Equal weight - buy and hold - 10 bps",
                prices,
                replace(
                    base,
                    rebalance_frequency="never",
                ),
                "raise",
            ),
            (
                "Equal weight - daily - 10 bps",
                prices,
                replace(
                    base,
                    rebalance_frequency="daily",
                ),
                "raise",
            ),
            (
                "Minimum variance - monthly - 10 bps",
                optimized_prices,
                replace(
                    base,
                    method="minimum_variance",
                    constraints=PortfolioConstraints(max_weight=0.60),
                ),
                "raise",
            ),
            (
                "Maximum Sharpe with fallback - monthly - 10 bps",
                optimized_prices,
                replace(
                    base,
                    method="maximum_sharpe",
                    constraints=PortfolioConstraints(max_weight=0.60),
                ),
                "minimum_variance",
            ),
        ]

        checks = {}
        results = {}
        summary = []

        for number, experiment in enumerate(experiments, start=1):
            name, current_prices, config, fallback = experiment

            print_header(f"EXPERIMENT {number}: {name}")

            experiment_started = perf_counter()

            plan = build_allocation_plan(
                current_prices,
                config,
                fallback_policy=fallback,
            )

            result = execute_historical_portfolio(
                current_prices,
                plan,
                config,
            )

            elapsed = perf_counter() - experiment_started

            results[number] = result

            checks[f"{number}: complete allocations"] = (
                result.allocation_count == plan.decision_count
            )

            checks[f"{number}: expected evaluation observations"] = (
                result.evaluation_return_count == 1196
            )

            checks[f"{number}: positive wealth"] = (result.wealth > 0.0).all()

            checks[f"{number}: finite wealth"] = np.isfinite(result.wealth.to_numpy()).all()

            checks[f"{number}: holdings accounting"] = np.allclose(
                result.holdings.sum(axis=1),
                result.wealth,
                rtol=1e-12,
                atol=1e-8,
            )

            checks[f"{number}: portfolio weight sums"] = np.allclose(
                result.weights.sum(axis=1),
                1.0,
                rtol=0.0,
                atol=1e-10,
            )

            checks[f"{number}: nonnegative holdings"] = (result.holdings.to_numpy() >= 0.0).all()

            reconstructed_wealth = (
                result.initial_invested_wealth * (1.0 + result.net_returns).prod()
            )

            checks[f"{number}: compounded net returns"] = np.isclose(
                reconstructed_wealth,
                result.final_wealth,
                rtol=1e-10,
                atol=1e-8,
            )

            checks[f"{number}: initial cost accounting"] = np.isclose(
                result.initial_invested_wealth + result.initial_transaction_cost,
                result.initial_capital,
                rtol=1e-10,
            )

            checks[f"{number}: cumulative fee accounting"] = np.isclose(
                result.transaction_costs.sum(),
                result.total_transaction_cost,
                rtol=1e-10,
                atol=1e-8,
            )

            checks[f"{number}: self-financing transactions"] = all(
                np.isclose(
                    item.transaction.wealth_after + item.transaction.transaction_cost,
                    item.transaction.wealth_before,
                    rtol=1e-10,
                    atol=1e-8,
                )
                for item in result.allocations
            )

            checks[f"{number}: causal execution"] = all(
                item.decision.signal_date < item.execution_date for item in result.allocations
            )

            checks[f"{number}: no terminal trade"] = (
                result.allocations[-1].execution_date < result.evaluation_end
            )

            checks[f"{number}: target allocation execution"] = all(
                np.allclose(
                    item.transaction.weights.to_numpy(),
                    item.decision.weights.to_numpy(),
                    atol=1e-10,
                    rtol=0.0,
                )
                for item in result.allocations
            )

            print(f"Evaluation start:    {result.evaluation_start.date()}")
            print(f"Evaluation end:      {result.evaluation_end.date()}")
            print(f"Return observations: {result.evaluation_return_count:,}")
            print(f"Allocation events:   {result.allocation_count:,}")
            print(f"Rebalances:          {result.rebalance_count:,}")
            print(f"Fallback decisions:  {plan.fallback_count}")
            print(f"Initial investment:  {result.initial_invested_wealth:,.2f}")
            print(f"Final wealth:        {result.final_wealth:,.2f}")
            print(f"Total return:        {result.total_return:.4%}")
            print(f"Initial fees:        {result.initial_transaction_cost:,.2f}")
            print(f"Rebalance fees:      {result.rebalance_transaction_cost:,.2f}")
            print(f"Total fees:          {result.total_transaction_cost:,.2f}")
            print(f"Traded notional:     {result.total_traded_notional:,.2f}")
            print(f"Gross turnover sum:  {result.cumulative_gross_turnover:.4f}")
            print(f"Execution time:      {elapsed:.4f} s")

            summary.append(
                {
                    "experiment": number,
                    "final_wealth": result.final_wealth,
                    "total_return_pct": result.total_return * 100.0,
                    "total_fees": result.total_transaction_cost,
                    "allocations": result.allocation_count,
                    "fallbacks": plan.fallback_count,
                }
            )

        print_header("INDEPENDENT FINANCIAL CHECKS")

        free = results[1]
        paid = results[2]
        buy_hold = results[3]
        daily = results[4]

        checks["No-fee experiment has zero transaction costs"] = free.total_transaction_cost == 0.0

        checks["Identical monthly strategy loses wealth to fees"] = (
            paid.final_wealth < free.final_wealth
        )

        checks["Buy and hold has one allocation"] = buy_hold.allocation_count == 1

        checks["Buy and hold has no subsequent transaction fees"] = (
            buy_hold.rebalance_transaction_cost == 0.0
        )

        initial_position = buy_hold.plan.initial_decision.execution_position

        independently_calculated_buy_hold = float(
            (
                buy_hold.holdings.iloc[0].to_numpy()
                * (prices.iloc[-1].to_numpy() / prices.iloc[initial_position].to_numpy())
            ).sum()
        )

        checks["Independent buy-and-hold terminal wealth"] = np.isclose(
            buy_hold.final_wealth,
            independently_calculated_buy_hold,
            rtol=1e-10,
        )

        checks["Daily strategy has 1196 allocations"] = daily.allocation_count == 1196

        checks["Monthly strategy has 58 allocations"] = paid.allocation_count == 58

        checks["Maximum-Sharpe strategy records fallback events"] = (
            results[6].plan.fallback_count > 0
        )

        checks["All strategies share the same evaluation index"] = all(
            result.wealth.index.equals(free.wealth.index) for result in results.values()
        )

        print_header("HISTORICAL STRATEGY COMPARISON")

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
            print("[FAIL] Historical execution verification failed.")
            return 1

        print("[OK] Historical execution verification completed.")
        return 0

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
