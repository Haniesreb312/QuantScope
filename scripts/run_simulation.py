"""Command-line interface for QuantScope Monte Carlo simulations."""

import argparse
from datetime import date
from time import perf_counter

import numpy as np
import pandas as pd

from quantscope.database.connection import dispose_engine
from quantscope.portfolio.constraints import PortfolioConstraints
from quantscope.portfolio.exceptions import PortfolioError
from quantscope.portfolio.service import PortfolioConfig
from quantscope.simulation.config import SimulationConfig
from quantscope.simulation.exceptions import SimulationError
from quantscope.simulation.scenarios import (
    PREDEFINED_SCENARIOS,
    SimulationScenario,
    get_predefined_scenario,
)
from quantscope.simulation.service import (
    SimulationResult,
    simulate_market_portfolio,
)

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

ALLOCATION_METHODS = (
    "equal_weight",
    "custom_weight",
    "minimum_variance",
    "maximum_sharpe",
    "target_return",
)


def parse_date(value: str) -> date:
    """Parse a command-line date."""
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Dates must use YYYY-MM-DD format.") from exc


def parse_allocations(values: list[str]) -> pd.Series:
    """Parse custom SYMBOL=WEIGHT arguments."""
    allocations = {}

    for value in values:
        if "=" not in value:
            raise ValueError(f"Invalid allocation {value!r}. Expected SYMBOL=WEIGHT.")

        symbol, raw_weight = value.split("=", 1)

        symbol = symbol.strip().upper()

        if not symbol:
            raise ValueError("Allocation symbols cannot be empty.")

        if symbol in allocations:
            raise ValueError(f"Duplicate allocation for {symbol}.")

        try:
            weight = float(raw_weight)
        except ValueError as exc:
            raise ValueError(f"Invalid allocation weight for {symbol}.") from exc

        if not np.isfinite(weight):
            raise ValueError(f"Allocation weight for {symbol} must be finite.")

        allocations[symbol] = weight

    return pd.Series(
        allocations,
        dtype=np.float64,
        name="weight",
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the simulation command-line parser."""
    parser = argparse.ArgumentParser(
        description=(
            "QuantScope Monte Carlo portfolio simulation and financial scenario analysis."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--symbols",
        nargs="+",
        default=DEFAULT_SYMBOLS,
        help="Financial asset symbols.",
    )

    parser.add_argument(
        "--start",
        type=parse_date,
        default=date(2020, 1, 1),
        help="Inclusive historical start date.",
    )

    parser.add_argument(
        "--end",
        type=parse_date,
        default=date(2025, 1, 1),
        help="Exclusive historical end date.",
    )

    parser.add_argument(
        "--method",
        choices=("gbm", "historical_bootstrap"),
        default="gbm",
        help="Monte Carlo return model.",
    )

    parser.add_argument(
        "--strategy",
        choices=("constant_weight", "buy_and_hold"),
        default="constant_weight",
        help="Portfolio wealth compounding strategy.",
    )

    parser.add_argument(
        "--allocation",
        choices=ALLOCATION_METHODS,
        default="equal_weight",
        help="Portfolio allocation method.",
    )

    parser.add_argument(
        "--weights",
        nargs="+",
        help="Custom allocations using SYMBOL=WEIGHT.",
    )

    parser.add_argument(
        "--simulations",
        type=int,
        default=10_000,
        help="Number of Monte Carlo paths.",
    )

    parser.add_argument(
        "--horizon",
        type=int,
        default=252,
        help="Simulation horizon in return periods.",
    )

    parser.add_argument(
        "--periods-per-year",
        type=int,
        default=252,
        help="Number of return observation periods per year.",
    )

    parser.add_argument(
        "--initial-capital",
        type=float,
        default=100_000.0,
        help="Initial portfolio capital.",
    )

    parser.add_argument(
        "--confidence-level",
        type=float,
        default=0.95,
        help="Risk confidence level as a decimal.",
    )

    parser.add_argument(
        "--target-return",
        type=float,
        default=0.0,
        help="Target total return over the simulation horizon.",
    )

    parser.add_argument(
        "--optimization-target",
        type=float,
        help="Annualized expected return target for optimization.",
    )

    parser.add_argument(
        "--min-weight",
        type=float,
        default=0.0,
        help="Minimum portfolio weight per asset.",
    )

    parser.add_argument(
        "--max-weight",
        type=float,
        default=1.0,
        help="Maximum portfolio weight per asset.",
    )

    parser.add_argument(
        "--risk-free-rate",
        type=float,
        default=0.0,
        help="Annual risk-free rate for portfolio analysis.",
    )

    parser.add_argument(
        "--expected-return-method",
        choices=("historical_mean", "exponential"),
        default="historical_mean",
        help="Portfolio expected return estimation method.",
    )

    parser.add_argument(
        "--exponential-span",
        type=int,
        default=60,
        help="Exponential return estimation span.",
    )

    parser.add_argument(
        "--scenario",
        choices=tuple(PREDEFINED_SCENARIOS),
        default=None,
        help="Predefined hypothetical market scenario.",
    )

    parser.add_argument(
        "--drift-adjustment",
        type=float,
        default=None,
        help="Custom annual log-return drift adjustment.",
    )

    parser.add_argument(
        "--volatility-multiplier",
        type=float,
        default=None,
        help="Custom volatility scaling multiplier.",
    )

    seed_group = parser.add_mutually_exclusive_group()

    seed_group.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Reproducible random seed.",
    )

    seed_group.add_argument(
        "--random-seed",
        action="store_true",
        help="Generate and report a new random seed.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1_000,
        help="Requested maximum simulation batch size.",
    )

    parser.add_argument(
        "--price-field",
        choices=("close", "adjusted_close"),
        default="adjusted_close",
        help="Historical market price field.",
    )

    return parser


def resolve_scenario(
    args: argparse.Namespace,
) -> SimulationScenario:
    """Resolve predefined or custom scenario parameters."""
    custom_requested = args.drift_adjustment is not None or args.volatility_multiplier is not None

    if args.scenario is not None and custom_requested:
        raise ValueError("Choose a predefined scenario or custom scenario parameters, not both.")

    if custom_requested:
        return SimulationScenario(
            name="custom",
            annual_log_drift_adjustment=(
                0.0 if args.drift_adjustment is None else args.drift_adjustment
            ),
            volatility_multiplier=(
                1.0 if args.volatility_multiplier is None else args.volatility_multiplier
            ),
            description="User-defined hypothetical scenario.",
        )

    return get_predefined_scenario(args.scenario or "baseline")


def resolve_allocation(
    args: argparse.Namespace,
    config: SimulationConfig,
) -> tuple[pd.Series | None, PortfolioConfig | None]:
    """Resolve explicit weights or a portfolio allocation configuration."""
    if args.allocation != "target_return" and args.optimization_target is not None:
        raise ValueError("--optimization-target requires --allocation target_return.")

    if args.allocation == "target_return" and args.optimization_target is None:
        raise ValueError("Target return optimization requires --optimization-target.")

    constraints = PortfolioConstraints(
        min_weight=args.min_weight,
        max_weight=args.max_weight,
    )

    if args.allocation == "custom_weight":
        if not args.weights:
            raise ValueError("Custom allocation requires --weights.")

        weights = parse_allocations(args.weights)

        weights = constraints.validate(weights)

        return weights, None

    if args.weights is not None:
        raise ValueError("--weights requires --allocation custom_weight.")

    if args.allocation == "equal_weight" and args.min_weight == 0.0 and args.max_weight == 1.0:
        return None, None

    portfolio_config = PortfolioConfig(
        method=args.allocation,
        strategy=config.strategy,
        initial_capital=config.initial_capital,
        periods_per_year=config.periods_per_year,
        annual_risk_free_rate=args.risk_free_rate,
        confidence_level=config.confidence_level,
        expected_return_method=args.expected_return_method,
        exponential_span=args.exponential_span,
        constraints=constraints,
        target_return=args.optimization_target,
        include_frontier=False,
        price_field=config.price_field,
    )

    return None, portfolio_config


def format_money(value: float) -> str:
    """Format a monetary value in unspecified capital units."""
    return f"{value:,.2f}"


def format_optional(value: float | None) -> str:
    """Format an optional monetary statistic."""
    if value is None:
        return "Undefined"

    return format_money(value)


def print_configuration(
    result: SimulationResult,
    allocation: str,
) -> None:
    """Print the completed simulation configuration."""
    config = result.config
    scenario = result.scenario

    print("\nSIMULATION CONFIGURATION")
    print("-" * 85)

    print(f"Model:                    {config.method}")
    print(f"Portfolio strategy:       {config.strategy}")
    print(f"Allocation method:        {allocation}")
    print(f"Scenario:                 {scenario.name}")

    print(f"Annual log-drift shift:   {scenario.annual_log_drift_adjustment:+.2%}")

    print(f"Volatility multiplier:    {scenario.volatility_multiplier:.2f}x")

    print(f"Assets:                   {result.asset_count}")
    print(f"Historical start:         {result.historical_start}")
    print(f"Historical end:           {result.historical_end}")

    print(f"Historical price rows:    {result.historical_price_observations:,}")

    print(f"Historical return rows:   {result.historical_return_observations:,}")

    print(f"Price field:              {config.price_field}")

    print(f"Initial capital:          {format_money(config.initial_capital)}")

    print(f"Simulation paths:         {result.simulation_count:,}")

    print(f"Horizon:                  {result.horizon}")
    print(f"Horizon years:            {config.horizon_years:.4f}")
    print(f"Periods per year:         {config.periods_per_year}")
    print(f"Risk confidence:          {config.confidence_level:.2%}")
    print(f"Target total return:      {config.target_return:.2%}")
    print(f"Effective random seed:    {result.effective_seed}")


def print_statistics(result: SimulationResult) -> None:
    """Print terminal wealth and probability statistics."""
    stats = result.statistics

    print("\nTERMINAL WEALTH DISTRIBUTION")
    print("-" * 85)

    print(f"Mean terminal wealth:     {format_money(stats.mean_terminal_wealth)}")

    print(f"Median terminal wealth:   {format_money(stats.median_terminal_wealth)}")

    print(f"Minimum terminal wealth:  {format_money(stats.minimum_terminal_wealth)}")

    print(f"Maximum terminal wealth:  {format_money(stats.maximum_terminal_wealth)}")

    print(f"Mean total return:        {stats.mean_return:.4%}")
    print(f"Median total return:      {stats.median_return:.4%}")

    print(f"Terminal wealth std:      {format_optional(stats.terminal_wealth_std)}")

    print(f"Mean wealth MC error:     {format_optional(stats.wealth_standard_error)}")

    print("\nPROBABILISTIC ANALYTICS")
    print("-" * 85)

    print(f"Probability of loss:      {stats.probability_of_loss:.4%}")

    print(f"Probability of profit:    {stats.probability_of_profit:.4%}")

    print(f"Probability of break even: {stats.probability_of_break_even:.4%}")

    print(f"Probability of target:    {stats.probability_of_target:.4%}")

    print(f"Loss probability MC error: {stats.loss_probability_standard_error:.4%}")

    print(f"Target probability error: {stats.target_probability_standard_error:.4%}")


def print_risk(result: SimulationResult) -> None:
    """Print simulated terminal risk and drawdown analytics."""
    risk = result.risk

    print("\nSIMULATED FINANCIAL RISK")
    print("-" * 85)

    print(f"Confidence level:         {risk.confidence_level:.2%}")

    print(f"Effective tail observations: {risk.effective_tail_observations:.2f}")

    print(f"Value at Risk:            {risk.value_at_risk:.4%}")

    print(f"Expected Shortfall:       {risk.expected_shortfall:.4%}")

    print(f"Monetary VaR:             {format_money(risk.monetary_value_at_risk)}")

    print(f"Monetary Expected Shortfall: {format_money(risk.monetary_expected_shortfall)}")

    print(f"Mean maximum drawdown:    {risk.mean_maximum_drawdown:.4%}")

    print(f"Median maximum drawdown:  {risk.median_maximum_drawdown:.4%}")

    print(f"Worst maximum drawdown:   {risk.worst_maximum_drawdown:.4%}")

    print(f"Drawdown at confidence:   {risk.drawdown_at_confidence:.4%}")

    if risk.effective_tail_observations < 100:
        print(
            "\nCAUTION: Relatively few effective tail observations. Tail estimates may be unstable."
        )


def print_allocations(result: SimulationResult) -> None:
    """Print portfolio weights and initial capital allocations."""
    print("\nPORTFOLIO ALLOCATIONS")
    print("-" * 85)

    print(f"{'Asset':<12}{'Weight':>16}{'Capital allocation':>24}")

    for symbol in result.assets:
        print(
            f"{symbol:<12}"
            f"{result.weights.loc[symbol]:>16.6%}"
            f"{result.capital_allocations.loc[symbol]:>24,.2f}"
        )

    print("-" * 52)

    print(f"{'Total':<12}{result.weights.sum():>16.6%}{result.capital_allocations.sum():>24,.2f}")


def print_percentile_bands(
    result: SimulationResult,
) -> None:
    """Print selected points from the wealth percentile bands."""
    periods = np.unique(
        np.linspace(
            0,
            result.horizon,
            min(11, result.horizon + 1),
            dtype=int,
        )
    )

    selected = result.statistics.wealth_percentiles.loc[
        periods,
        [5.0, 25.0, 50.0, 75.0, 95.0],
    ]

    print("\nWEALTH PERCENTILE BANDS")
    print("-" * 85)

    print(selected.to_string(float_format=lambda x: f"{x:,.2f}"))

    print("\nPercentile bands describe pointwise simulated wealth distributions.")


def verify_result(
    result: SimulationResult,
) -> dict[str, bool]:
    """Verify basic invariants of a completed simulation."""
    config = result.config
    stats = result.statistics
    risk = result.risk
    wealth = result.wealth_paths

    return {
        "Correct wealth dimensions": (wealth.shape == config.wealth_shape),
        "Finite positive wealth": bool(np.isfinite(wealth).all() and (wealth > 0.0).all()),
        "Initial capital reconciliation": bool((wealth[:, 0] == config.initial_capital).all()),
        "Portfolio weights sum to one": bool(
            np.isclose(
                result.weights.sum(),
                1.0,
                atol=1e-10,
                rtol=0.0,
            )
        ),
        "Capital allocation reconciliation": bool(
            np.isclose(
                result.capital_allocations.sum(),
                config.initial_capital,
            )
        ),
        "Terminal wealth reconciliation": bool(
            np.array_equal(
                stats.terminal_wealth,
                wealth[:, -1],
            )
        ),
        "Probability reconciliation": bool(
            np.isclose(
                stats.probability_of_loss
                + stats.probability_of_profit
                + stats.probability_of_break_even,
                1.0,
            )
        ),
        "Expected Shortfall not below VaR": (risk.expected_shortfall >= risk.value_at_risk - 1e-12),
        "Valid maximum drawdowns": bool(
            ((risk.maximum_drawdowns >= -1.0) & (risk.maximum_drawdowns <= 0.0)).all()
        ),
        "Ordered wealth percentiles": bool(
            (
                np.diff(
                    stats.wealth_percentiles.to_numpy(),
                    axis=1,
                )
                >= 0.0
            ).all()
        ),
    }


def main(argv: list[str] | None = None) -> int:
    """Execute the command-line simulation workflow."""
    started = perf_counter()

    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        symbols = [symbol.strip().upper() for symbol in args.symbols]

        if any(not symbol for symbol in symbols):
            raise ValueError("Asset symbols cannot be empty.")

        if len(set(symbols)) != len(symbols):
            raise ValueError("Duplicate asset symbols are not allowed.")

        if args.start >= args.end:
            raise ValueError("Historical start must precede historical end.")

        config = SimulationConfig(
            method=args.method,
            strategy=args.strategy,
            num_simulations=args.simulations,
            horizon=args.horizon,
            periods_per_year=args.periods_per_year,
            initial_capital=args.initial_capital,
            confidence_level=args.confidence_level,
            target_return=args.target_return,
            seed=None if args.random_seed else args.seed,
            batch_size=args.batch_size,
            price_field=args.price_field,
        )

        config.validate_asset_count(len(symbols))

        scenario = resolve_scenario(args)

        weights, portfolio_config = resolve_allocation(
            args,
            config,
        )

        if weights is not None and set(weights.index) != set(symbols):
            raise ValueError("Custom allocation symbols must match --symbols.")

        print("=" * 85)
        print("QUANTSCOPE - MONTE CARLO PORTFOLIO SIMULATION")
        print("=" * 85)

        simulation_start = perf_counter()

        result = simulate_market_portfolio(
            symbols=symbols,
            start=args.start,
            end=args.end,
            config=config,
            weights=weights,
            scenario=scenario,
            portfolio_config=portfolio_config,
        )

        simulation_time = perf_counter() - simulation_start

        print_configuration(
            result,
            args.allocation,
        )

        print_statistics(result)
        print_risk(result)
        print_allocations(result)
        print_percentile_bands(result)

        print("\nCOMPUTATIONAL DIAGNOSTICS")
        print("-" * 85)

        print(f"Effective batch size:     {result.effective_batch_size:,}")

        print(f"Completed batches:        {result.batch_count:,}")

        print(f"Asset observations:       {result.generated_asset_observations:,}")

        print(f"Wealth matrix dimensions: {result.wealth_paths.shape}")

        print(f"Retained wealth memory:   {result.wealth_memory_bytes / 1048576:.4f} MiB")

        print(f"Service execution:        {simulation_time:.4f} seconds")

        checks = verify_result(result)

        print("\nRESULT VERIFICATION")
        print("-" * 85)

        for name, passed in checks.items():
            status = "OK" if passed else "FAIL"
            print(f"[{status}] {name}")

        passed_count = sum(bool(value) for value in checks.values())

        print(f"\nVerification checks:      {passed_count}/{len(checks)}")

        print(f"Complete execution:       {perf_counter() - started:.4f} seconds")

        if passed_count != len(checks):
            print("\nSimulation verification failed.")
            return 1

        print("\nSimulation completed successfully.")

        print(
            "\nAll monetary amounts use the supplied capital unit. "
            "No currency conversion is performed."
        )

        print(
            "Results depend on historical model assumptions. "
            "They are not guaranteed future investment outcomes."
        )

        return 0

    except (SimulationError, PortfolioError, ValueError) as exc:
        print(f"\nSimulation error: {exc}")
        return 1

    except Exception as exc:
        print(f"\nUnexpected simulation failure: {type(exc).__name__}.")

        return 1

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
