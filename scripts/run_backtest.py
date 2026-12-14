"""Command-line historical portfolio backtesting application."""

import argparse
import json
import sys
from datetime import date
from time import perf_counter

import pandas as pd

from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.exceptions import BacktestError
from quantscope.backtesting.service import (
    BacktestResult,
    run_market_backtest,
)
from quantscope.database.connection import dispose_engine
from quantscope.portfolio.constraints import PortfolioConstraints
from quantscope.portfolio.exceptions import PortfolioError

DEFAULT_SYMBOLS = [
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


def build_parser() -> argparse.ArgumentParser:
    """Construct the backtesting command-line parser."""
    parser = argparse.ArgumentParser(description="QuantScope historical portfolio backtesting")

    parser.add_argument(
        "--symbols",
        nargs="+",
        default=DEFAULT_SYMBOLS,
    )

    parser.add_argument(
        "--start",
        type=date.fromisoformat,
        default=date(2020, 1, 1),
    )

    parser.add_argument(
        "--end",
        type=date.fromisoformat,
        default=date(2025, 1, 1),
    )

    parser.add_argument(
        "--method",
        choices=[
            "equal_weight",
            "custom_weight",
            "minimum_variance",
            "maximum_sharpe",
            "target_return",
        ],
        default="equal_weight",
    )

    parser.add_argument(
        "--window",
        choices=["rolling", "expanding"],
        default="rolling",
    )

    parser.add_argument(
        "--frequency",
        choices=[
            "daily",
            "weekly",
            "monthly",
            "quarterly",
            "yearly",
            "never",
        ],
        default="monthly",
    )

    parser.add_argument("--lookback", type=int, default=252)
    parser.add_argument("--min-training", type=int, default=60)
    parser.add_argument("--execution-delay", type=int, default=1)
    parser.add_argument("--capital", type=float, default=100_000.0)
    parser.add_argument("--cost-bps", type=float, default=10.0)

    parser.add_argument(
        "--no-initial-fee",
        action="store_true",
    )

    parser.add_argument("--periods-per-year", type=int, default=252)
    parser.add_argument("--risk-free-rate", type=float, default=0.0)
    parser.add_argument("--confidence", type=float, default=0.95)

    parser.add_argument("--min-weight", type=float, default=0.0)
    parser.add_argument("--max-weight", type=float, default=1.0)

    parser.add_argument(
        "--expected-return-method",
        choices=["historical_mean", "exponential"],
        default="historical_mean",
    )

    parser.add_argument("--exponential-span", type=int, default=60)
    parser.add_argument("--target-return", type=float, default=None)

    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help="Custom weights in the same order as --symbols.",
    )

    parser.add_argument(
        "--price-field",
        choices=["adjusted_close", "close"],
        default="adjusted_close",
    )

    parser.add_argument(
        "--fallback",
        choices=["raise", "minimum_variance"],
        default="raise",
    )

    parser.add_argument("--benchmark", default="SPY")
    parser.add_argument("--no-benchmark", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--show-folds", action="store_true")

    return parser


def build_config(args: argparse.Namespace) -> BacktestConfig:
    """Convert command-line arguments into financial configuration."""
    return BacktestConfig(
        method=args.method,
        initial_capital=args.capital,
        window_type=args.window,
        lookback=args.lookback,
        min_training_observations=args.min_training,
        rebalance_frequency=args.frequency,
        transaction_cost_bps=args.cost_bps,
        charge_initial_allocation=not args.no_initial_fee,
        execution_delay=args.execution_delay,
        periods_per_year=args.periods_per_year,
        annual_risk_free_rate=args.risk_free_rate,
        confidence_level=args.confidence,
        constraints=PortfolioConstraints(
            min_weight=args.min_weight,
            max_weight=args.max_weight,
        ),
        expected_return_method=args.expected_return_method,
        exponential_span=args.exponential_span,
        target_return=args.target_return,
        price_field=args.price_field,
    )


def build_custom_weights(
    args: argparse.Namespace,
) -> pd.Series | None:
    """Construct labeled custom portfolio weights."""
    symbols = [symbol.strip().upper() for symbol in args.symbols]

    if any(not symbol for symbol in symbols):
        raise ValueError("Asset symbols cannot be empty.")

    if len(set(symbols)) != len(symbols):
        raise ValueError("Asset symbols must not contain duplicates.")

    if args.weights is None:
        if args.method == "custom_weight":
            raise ValueError("custom_weight requires --weights.")

        return None

    if args.method != "custom_weight":
        raise ValueError("--weights requires --method custom_weight.")

    if len(args.weights) != len(symbols):
        raise ValueError("The number of weights must match the number of assets.")

    return pd.Series(
        args.weights,
        index=symbols,
        dtype="float64",
    )


def optional_number(value: float | None) -> str:
    """Format an optional financial statistic."""
    return "Undefined" if value is None else f"{value:.6f}"


def optional_percentage(value: float | None) -> str:
    """Format an optional financial percentage."""
    return "Undefined" if value is None else f"{value:.4%}"


def print_result(result: BacktestResult) -> None:
    """Print a human-readable historical backtesting report."""
    performance = result.performance

    print()
    print("=" * 80)
    print("QUANTSCOPE - HISTORICAL PORTFOLIO BACKTEST")
    print("=" * 80)

    print(f"Strategy:             {result.config.method}")
    print(f"Assets:               {', '.join(result.assets)}")
    print(f"Window:               {result.config.window_type}")
    print(f"Rebalance frequency:  {result.config.rebalance_frequency}")
    print(f"Historical start:     {result.historical_start.date()}")
    print(f"Historical end:       {result.historical_end.date()}")
    print(f"Evaluation start:     {result.evaluation_start.date()}")
    print(f"Evaluation end:       {result.evaluation_end.date()}")
    print(f"Return observations:  {result.evaluation_return_count:,}")
    print(f"Allocation events:    {result.plan.decision_count:,}")
    print(f"Fallback allocations: {result.fallback_count}")
    print(f"Fallback policy:      {result.plan.fallback_policy}")

    print()
    print("PORTFOLIO PERFORMANCE")
    print("-" * 80)

    print(f"Initial capital:      {performance.initial_capital:,.2f}")
    print(f"Final wealth:         {result.final_wealth:,.2f}")
    print(f"Total return:         {result.total_return:.4%}")
    print(f"Annualized return:    {performance.annualized_return:.4%}")

    print(f"Annualized volatility: {optional_percentage(performance.annualized_volatility)}")

    print(f"Sharpe ratio:         {optional_number(performance.sharpe_ratio)}")
    print(f"Sortino ratio:        {optional_number(performance.sortino_ratio)}")
    print(f"Calmar ratio:         {optional_number(performance.calmar_ratio)}")
    print(f"Maximum drawdown:     {performance.maximum_drawdown:.4%}")
    print(f"Historical VaR:       {performance.historical_value_at_risk:.4%}")
    print(f"Expected Shortfall:   {performance.historical_expected_shortfall:.4%}")
    print(f"Win rate:             {performance.win_rate:.4%}")

    print()
    print("TRANSACTION ACCOUNTING")
    print("-" * 80)

    print(f"Initial fees:         {performance.initial_transaction_cost:,.2f}")
    print(f"Rebalance fees:       {performance.rebalance_transaction_cost:,.2f}")
    print(f"Total fees:           {performance.total_transaction_cost:,.2f}")
    print(f"Traded notional:      {performance.total_traded_notional:,.2f}")
    print(f"Annualized turnover:  {performance.annualized_rebalance_turnover:.4f}")

    if result.benchmark is not None:
        benchmark = result.benchmark

        print()
        print("BENCHMARK COMPARISON")
        print("-" * 80)

        print(f"Benchmark:            {benchmark.benchmark_name}")
        print(f"Benchmark final:      {benchmark.benchmark_final_wealth:,.2f}")
        print(f"Benchmark return:     {benchmark.benchmark_total_return:.4%}")
        print(f"Excess return:        {benchmark.excess_total_return * 100:.4f} percentage points")
        print(f"Relative return:      {benchmark.relative_total_return:.4%}")
        print(f"Tracking error:       {optional_percentage(benchmark.annualized_tracking_error)}")
        print(f"Information ratio:    {optional_number(benchmark.information_ratio)}")
        print(f"Beta:                 {optional_number(benchmark.beta)}")
        print(f"Correlation:          {optional_number(benchmark.correlation)}")

    walk = result.walk_forward

    print()
    print("WALK-FORWARD EVALUATION")
    print("-" * 80)

    print(f"Folds:                {walk.fold_count}")
    print(f"Profitable folds:     {walk.profitable_fold_count}")
    print(f"Profitable frequency: {walk.profitable_fold_frequency:.4%}")
    print(f"Best fold:            {walk.best_fold.net_return:.4%}")
    print(f"Worst fold:           {walk.worst_fold.net_return:.4%}")

    print()
    print("FINAL TARGET ALLOCATION")
    print("-" * 80)

    print(result.plan.final_decision.weights.to_string(float_format=lambda value: f"{value:.4%}"))

    print()
    print("Historical results are not predictions of future performance.")


def main(argv: list[str] | None = None) -> int:
    """Execute the command-line backtesting application."""
    parser = build_parser()
    args = parser.parse_args(argv)

    started = perf_counter()

    try:
        if args.json and args.show_folds:
            raise ValueError("--json and --show-folds cannot be combined.")

        config = build_config(args)
        weights = build_custom_weights(args)

        result = run_market_backtest(
            args.symbols,
            args.start,
            args.end,
            config,
            custom_weights=weights,
            benchmark_symbol=(None if args.no_benchmark else args.benchmark),
            fallback_policy=args.fallback,
        )

        if args.json:
            print(
                json.dumps(
                    result.summary(),
                    indent=2,
                    allow_nan=False,
                )
            )
        else:
            print_result(result)

            if args.show_folds:
                print()
                print("HISTORICAL ALLOCATION FOLDS")

                frame = result.walk_forward.to_frame()

                print(
                    frame[
                        [
                            "signal_date",
                            "execution_date",
                            "return_count",
                            "effective_method",
                            "net_return",
                            "transaction_cost",
                        ]
                    ].to_string()
                )

            print()
            print(f"Execution time: {perf_counter() - started:.4f} s")

        return 0

    except (BacktestError, PortfolioError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
