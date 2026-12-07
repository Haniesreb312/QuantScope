"""Command-line interface for QuantScope portfolio intelligence."""

import argparse
from datetime import date
from time import perf_counter

import numpy as np
import pandas as pd

from quantscope.database.connection import dispose_engine
from quantscope.ingestion.universe import get_symbols
from quantscope.portfolio.constraints import PortfolioConstraints
from quantscope.portfolio.exceptions import PortfolioError
from quantscope.portfolio.service import (
    PortfolioConfig,
    analyze_market_portfolio,
)


def parse_date(value: str) -> date:
    """Parse an ISO calendar date."""
    try:
        return date.fromisoformat(value)

    except ValueError as exc:
        raise argparse.ArgumentTypeError("Dates must use YYYY-MM-DD format.") from exc


def parse_allocations(
    values: list[str] | None,
) -> dict[str, float] | None:
    """Parse custom allocations supplied as SYMBOL=WEIGHT."""
    if values is None:
        return None

    allocations = {}

    for value in values:
        try:
            symbol, weight = value.split("=", 1)
            symbol = symbol.strip().upper()

            if not symbol or symbol in allocations:
                raise ValueError

            allocations[symbol] = float(weight)

        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                "Use unique allocations in SYMBOL=WEIGHT format."
            ) from exc

    return allocations


def format_ratio(value: float | None) -> str:
    """Format a potentially undefined financial ratio."""
    if value is None:
        return "Undefined"

    return f"{value:.6f}"


def build_parser() -> argparse.ArgumentParser:
    """Build the portfolio CLI argument parser."""
    parser = argparse.ArgumentParser(description="QuantScope portfolio intelligence engine.")

    parser.add_argument(
        "--symbols",
        nargs="+",
        default=get_symbols(),
    )

    parser.add_argument(
        "--start",
        type=parse_date,
        default=date(2020, 1, 1),
    )

    parser.add_argument(
        "--end",
        type=parse_date,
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
        "--strategy",
        choices=[
            "constant_weight",
            "buy_and_hold",
        ],
        default="constant_weight",
    )

    parser.add_argument(
        "--weights",
        nargs="+",
        default=None,
        help="Custom allocations such as AAPL=0.5 MSFT=0.5.",
    )

    parser.add_argument(
        "--initial-capital",
        type=float,
        default=10000.0,
    )

    parser.add_argument(
        "--periods-per-year",
        type=int,
        default=252,
    )

    parser.add_argument(
        "--risk-free-rate",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--confidence-level",
        type=float,
        default=0.95,
    )

    parser.add_argument(
        "--min-weight",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--max-weight",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--target-return",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--expected-return-method",
        choices=[
            "historical_mean",
            "exponential",
        ],
        default="historical_mean",
    )

    parser.add_argument(
        "--exponential-span",
        type=int,
        default=60,
    )

    parser.add_argument(
        "--frontier-points",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--no-frontier",
        action="store_true",
    )

    parser.add_argument(
        "--price-field",
        choices=[
            "close",
            "adjusted_close",
        ],
        default="adjusted_close",
    )

    return parser


def main() -> int:
    """Execute complete portfolio analysis."""
    parser = build_parser()
    args = parser.parse_args()

    try:
        custom_weights = parse_allocations(args.weights)

    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))

    started = perf_counter()

    print("=" * 90)
    print("QUANTSCOPE - PORTFOLIO INTELLIGENCE ENGINE")
    print("=" * 90)

    try:
        config = PortfolioConfig(
            method=args.method,
            strategy=args.strategy,
            initial_capital=args.initial_capital,
            periods_per_year=args.periods_per_year,
            annual_risk_free_rate=args.risk_free_rate,
            confidence_level=args.confidence_level,
            expected_return_method=args.expected_return_method,
            exponential_span=args.exponential_span,
            constraints=PortfolioConstraints(
                min_weight=args.min_weight,
                max_weight=args.max_weight,
            ),
            target_return=args.target_return,
            include_frontier=not args.no_frontier,
            frontier_points=args.frontier_points,
            price_field=args.price_field,
        )

        result = analyze_market_portfolio(
            symbols=args.symbols,
            start=args.start,
            end=args.end,
            config=config,
            custom_weights=custom_weights,
        )

        calculated_at = perf_counter()

        print("\nPortfolio configuration:")
        print("-" * 90)
        print(f"Method:               {config.method}")
        print(f"Historical strategy:  {config.strategy}")
        print(f"Assets:               {result.asset_count}")
        print(f"Price observations:   {result.price_observations:,}")
        print(f"Return observations:  {result.return_observations:,}")
        print(f"Initial capital:      ${config.initial_capital:,.2f}")
        print(f"Minimum weight:       {config.constraints.min_weight:.2%}")
        print(f"Maximum weight:       {config.constraints.max_weight:.2%}")
        print(f"Annual risk-free:     {config.annual_risk_free_rate:.2%}")
        print(f"Confidence level:     {config.confidence_level:.2%}")
        print(f"Expected return model:{config.expected_return_method}")
        print(f"Price field:          {config.price_field}")
        print(f"First date:           {result.prices.index[0].date()}")
        print(f"Last date:            {result.prices.index[-1].date()}")

        print("\nEstimated portfolio metrics:")
        print("-" * 90)

        print(f"Expected annual return: {result.expected_portfolio_return:.4%}")

        print(f"Annualized volatility:  {result.expected_portfolio_volatility:.4%}")

        print(f"Expected Sharpe ratio:  {format_ratio(result.expected_sharpe_ratio)}")

        print(f"Minimum feasible return: {result.minimum_feasible_return:.4%}")

        print(f"Maximum feasible return: {result.maximum_feasible_return:.4%}")

        performance = result.performance

        summary = pd.Series(
            {
                "Final wealth $": performance.final_wealth,
                "Total return %": performance.total_return * 100,
                "Annualized return %": performance.annualized_return * 100,
                "Annualized volatility %": (performance.annualized_volatility * 100),
                "Maximum drawdown %": performance.max_drawdown * 100,
                "Current drawdown %": performance.current_drawdown * 100,
                "Maximum drawdown duration": performance.max_drawdown_duration,
                "Historical VaR %": performance.historical_var * 100,
                "Historical ES %": (performance.historical_expected_shortfall * 100),
                "Parametric VaR %": performance.parametric_var * 100,
                "Parametric ES %": (performance.parametric_expected_shortfall * 100),
            }
        )

        print("\nHistorical portfolio performance:")
        print("-" * 90)
        print(summary.round(4).to_string())

        print(f"\nHistorical Sharpe:  {format_ratio(performance.sharpe_ratio)}")

        print(f"Historical Sortino: {format_ratio(performance.sortino_ratio)}")

        allocation_summary = pd.DataFrame(
            {
                "Weight %": result.weights * 100,
                "Capital $": result.capital_allocations,
                "Expected Return %": result.expected_returns * 100,
                "Risk Contribution %": (
                    result.risk_contributions.contributions["percentage_risk_contribution"] * 100
                ),
            }
        )

        print("\nPortfolio composition:")
        print("-" * 90)

        print(
            allocation_summary.sort_values(
                "Weight %",
                ascending=False,
            )
            .round(4)
            .to_string()
        )

        risk = result.risk_contributions

        print("\nInitial allocation diversification:")
        print("-" * 90)

        print(f"Diversification ratio: {format_ratio(risk.diversification_ratio)}")

        print(f"Concentration index:   {risk.concentration_index:.6f}")

        print(f"Effective asset count: {risk.effective_asset_count:.4f}")

        print(f"Largest allocation:    {risk.largest_weight:.4%}")

        if result.optimization is not None:
            print("\nOptimization details:")
            print("-" * 90)
            print(f"Method:     {result.optimization.method}")
            print(f"Iterations: {result.optimization.iterations}")

        if result.frontier is not None:
            frontier = result.frontier

            print("\nEfficient frontier:")
            print("-" * 90)
            print(f"Generated points: {frontier.point_count}")
            print(f"Allocation shape: {frontier.weights.shape}")

            frontier_display = frontier.points[
                [
                    "expected_return",
                    "volatility",
                    "sharpe_ratio",
                ]
            ].copy()

            frontier_display["expected_return"] *= 100
            frontier_display["volatility"] *= 100

            frontier_display.columns = [
                "Expected Return %",
                "Volatility %",
                "Sharpe",
            ]

            indices = np.unique(
                np.linspace(
                    0,
                    frontier.point_count - 1,
                    min(10, frontier.point_count),
                    dtype=int,
                )
            )

            print(frontier_display.iloc[indices].round(6).to_string())

        else:
            print("\nEfficient frontier generation disabled.")

        checks = {
            "Portfolio allocation totals": np.isclose(
                result.weights.sum(),
                1.0,
                atol=1e-10,
                rtol=0.0,
            ),
            "Capital preserved": np.isclose(
                result.capital_allocations.sum(),
                config.initial_capital,
            ),
            "Expected return consistency": np.isclose(
                result.asset_summary["expected_return_contribution"].sum(),
                result.expected_portfolio_return,
            ),
            "Wealth consistency": np.isclose(
                performance.wealth.iloc[-1],
                performance.final_wealth,
            ),
            "Allocation constraints": (
                (result.weights >= config.constraints.min_weight - 1e-10).all()
                and (result.weights <= config.constraints.max_weight + 1e-10).all()
            ),
        }

        if risk.portfolio_volatility > 0.0:
            checks["Risk contribution reconciliation"] = np.isclose(
                risk.contributions["percentage_risk_contribution"].sum(),
                1.0,
            )

        if config.strategy == "constant_weight":
            checks["Portfolio volatility consistency"] = np.isclose(
                performance.annualized_volatility,
                result.expected_portfolio_volatility,
            )

        print("\nVerification checks:")
        print("-" * 90)

        for name, passed in checks.items():
            status = "OK" if passed else "FAIL"
            print(f"[{status}] {name}")

        print("\nPerformance benchmark:")
        print("-" * 90)

        print(f"Data retrieval and analysis: {calculated_at - started:.4f} seconds")

        print(f"Complete execution:          {perf_counter() - started:.4f} seconds")

        if not all(checks.values()):
            print("\nPortfolio verification failed.")
            return 1

        print("\nPortfolio analysis completed successfully.")
        print("Historical estimates only; not a forecast.")
        print("Historical optimized results are in-sample.")
        print("Transaction costs and taxes are excluded.")

        return 0

    except PortfolioError as exc:
        print(f"\nPortfolio analysis failed: {exc}")
        return 1

    except Exception as exc:
        print(f"\nUnexpected failure: {type(exc).__name__}")
        return 1

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
