"""Verify chronological walk-forward evaluations against market data."""

from dataclasses import replace
from datetime import date
from time import perf_counter

import numpy as np
import pandas as pd
from quantscope.backtesting.walk_forward import analyze_walk_forward

from quantscope.analytics.market_data import get_price_matrix
from quantscope.backtesting.allocation import build_allocation_plan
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


def main() -> int:
    started = perf_counter()

    try:
        print_header("QUANTSCOPE - WALK-FORWARD EVALUATION VERIFICATION")

        base = BacktestConfig(
            constraints=PortfolioConstraints(max_weight=0.60),
            annual_risk_free_rate=0.02,
        )

        prices = get_price_matrix(
            SYMBOLS,
            START,
            END,
            price_field=base.price_field,
        )

        experiments = [
            (
                "Equal weight - monthly",
                base,
                "raise",
            ),
            (
                "Minimum variance - rolling",
                replace(base, method="minimum_variance"),
                "raise",
            ),
            (
                "Minimum variance - expanding",
                replace(
                    base,
                    method="minimum_variance",
                    window_type="expanding",
                ),
                "raise",
            ),
            (
                "Maximum Sharpe - rolling with fallback",
                replace(base, method="maximum_sharpe"),
                "minimum_variance",
            ),
            (
                "Maximum Sharpe - expanding with fallback",
                replace(
                    base,
                    method="maximum_sharpe",
                    window_type="expanding",
                ),
                "minimum_variance",
            ),
            (
                "Equal weight - buy and hold",
                replace(base, rebalance_frequency="never"),
                "raise",
            ),
        ]

        checks = {}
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

            performance = analyze_backtest_performance(execution)
            result = analyze_walk_forward(execution)

            frame = result.to_frame()

            checks[f"{number}: complete allocation count"] = (
                result.fold_count == plan.decision_count
            )

            checks[f"{number}: complete evaluation intervals"] = (
                result.evaluation_return_count == 1196
            )

            checks[f"{number}: training chronology"] = all(
                fold.training_end == fold.signal_date
                and fold.signal_date < fold.execution_date
                and fold.execution_date < fold.evaluation_start
                for fold in result.folds
            )

            dates = []

            for fold in result.folds:
                dates.extend(
                    execution.net_returns.loc[
                        fold.evaluation_start : fold.evaluation_end
                    ].index.tolist()
                )

            checks[f"{number}: no overlapping market intervals"] = (
                dates == execution.net_returns.index.tolist()
            )

            independently_compounded = float((1.0 + frame["net_return"]).prod() - 1.0)

            checks[f"{number}: compounded net performance"] = np.isclose(
                independently_compounded,
                execution.total_return,
                rtol=1e-10,
                atol=1e-10,
            )

            checks[f"{number}: reported return agreement"] = np.isclose(
                result.compounded_net_return,
                performance.total_return,
                rtol=1e-10,
                atol=1e-10,
            )

            checks[f"{number}: transaction fee reconciliation"] = np.isclose(
                frame["transaction_cost"].sum(),
                execution.total_transaction_cost,
                atol=1e-8,
            )

            checks[f"{number}: target weight agreement"] = np.allclose(
                result.target_weights,
                plan.target_weights,
                atol=1e-12,
            )

            checks[f"{number}: fallback accounting"] = (
                result.fallback_fold_count == plan.fallback_count
            )

            checks[f"{number}: terminal wealth"] = np.isclose(
                result.final_wealth,
                execution.final_wealth,
                rtol=1e-12,
            )

            checks[f"{number}: wealth continuity"] = all(
                np.isclose(
                    first.ending_wealth,
                    second.wealth_before_entry,
                    rtol=1e-12,
                )
                for first, second in zip(
                    result.folds[:-1],
                    result.folds[1:],
                    strict=True,
                )
            )

            checks[f"{number}: independent market performance"] = all(
                np.isclose(
                    fold.market_return,
                    (
                        1.0
                        + execution.market_returns.loc[fold.evaluation_start : fold.evaluation_end]
                    ).prod()
                    - 1.0,
                    rtol=1e-10,
                    atol=1e-10,
                )
                for fold in result.folds
            )

            print(f"Folds:                 {result.fold_count:,}")
            print(f"Return observations:   {result.evaluation_return_count:,}")
            print(f"Profitable folds:      {result.profitable_fold_count}")
            print(f"Profitable frequency:  {result.profitable_fold_frequency:.4%}")
            print(f"Fallback folds:        {result.fallback_fold_count}")
            print(f"Final wealth:          {result.final_wealth:,.2f}")
            print(f"Compounded return:     {result.compounded_net_return:.4%}")
            print(f"Annualized return:     {performance.annualized_return:.4%}")
            print(f"Sharpe ratio:          {performance.sharpe_ratio:.6f}")
            print(f"Maximum drawdown:      {performance.maximum_drawdown:.4%}")
            print(f"Total fees:            {result.total_transaction_cost:,.2f}")
            print(f"Best fold:             {result.best_fold.net_return:.4%}")
            print(f"Worst fold:            {result.worst_fold.net_return:.4%}")

            print()
            print("FIRST THREE FOLDS")

            print(
                frame[
                    [
                        "signal_date",
                        "execution_date",
                        "evaluation_end",
                        "return_count",
                        "net_return",
                        "transaction_cost",
                    ]
                ]
                .head(3)
                .to_string()
            )

            summary.append(
                {
                    "strategy": name,
                    "folds": result.fold_count,
                    "fallbacks": result.fallback_fold_count,
                    "final_wealth": result.final_wealth,
                    "annualized_return_pct": (performance.annualized_return * 100.0),
                    "sharpe": performance.sharpe_ratio,
                    "drawdown_pct": (performance.maximum_drawdown * 100.0),
                    "fees": result.total_transaction_cost,
                }
            )

        print_header("WALK-FORWARD STRATEGY COMPARISON")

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
        print(f"Total execution:     {perf_counter() - started:.4f} s")

        if successful != len(checks):
            print("[FAIL] Walk-forward verification failed.")
            return 1

        print("[OK] Walk-forward verification completed.")
        return 0

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
