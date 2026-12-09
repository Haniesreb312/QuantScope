"""Verify portfolio wealth simulation using historical market data."""

from dataclasses import replace
from datetime import date
from time import perf_counter

import numpy as np

from quantscope.analytics.market_data import get_price_matrix
from quantscope.database.connection import dispose_engine
from quantscope.portfolio.allocation import (
    create_equal_weight_portfolio,
)
from quantscope.simulation.bootstrap import (
    calibrate_historical_bootstrap,
    generate_bootstrap_return_batch,
)
from quantscope.simulation.config import SimulationConfig
from quantscope.simulation.gbm import calibrate_gbm
from quantscope.simulation.multivariate import (
    generate_gbm_return_batch,
    prepare_gbm_model,
)
from quantscope.simulation.portfolio import (
    calculate_portfolio_wealth_batch,
)
from quantscope.simulation.random import create_random_generator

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


def print_distribution(
    label: str,
    wealth: np.ndarray,
    initial_capital: float,
) -> None:
    """Print preliminary terminal wealth diagnostics."""
    terminal = wealth[:, -1]

    returns = terminal / initial_capital - 1.0

    percentiles = np.percentile(
        terminal,
        [5, 25, 50, 75, 95],
    )

    print(f"\n{label}")
    print("-" * 75)

    print(f"Mean terminal wealth:   ${terminal.mean():,.2f}")
    print(f"Median terminal wealth: ${np.median(terminal):,.2f}")
    print(f"Minimum terminal wealth: ${terminal.min():,.2f}")
    print(f"Maximum terminal wealth: ${terminal.max():,.2f}")
    print(f"Mean total return:      {returns.mean():.4%}")
    print(f"Probability of loss:    {np.mean(returns < 0.0):.4%}")

    for percentile, value in zip(
        [5, 25, 50, 75, 95],
        percentiles,
        strict=True,
    ):
        print(f"{percentile:>2}th percentile wealth:   ${value:,.2f}")


def reference_paths(
    gross: np.ndarray,
    weights: np.ndarray,
    initial_capital: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Independently compound paths using explicit loops."""
    num_paths, horizon, _ = gross.shape

    constant = np.empty((num_paths, horizon + 1))

    buy_hold = np.empty_like(constant)

    constant[:, 0] = initial_capital
    buy_hold[:, 0] = initial_capital

    for path in range(num_paths):
        holdings = initial_capital * weights

        for period in range(horizon):
            growth = sum(
                float(asset_growth) * float(weight)
                for asset_growth, weight in zip(
                    gross[path, period],
                    weights,
                    strict=True,
                )
            )

            constant[path, period + 1] = constant[path, period] * growth

            holdings = holdings * gross[path, period]

            buy_hold[path, period + 1] = holdings.sum()

    return constant, buy_hold


def verify_model(
    model,
    batch_generator,
    config: SimulationConfig,
    weights,
) -> bool:
    """Run and independently verify both holding strategies."""
    asset_count = len(SYMBOLS)

    batch_size = config.effective_batch_size(asset_count)

    constant_config = replace(
        config,
        strategy="constant_weight",
    )

    buy_hold_config = replace(
        config,
        strategy="buy_and_hold",
    )

    generator = create_random_generator(config.seed)

    constant_wealth = np.empty(
        config.wealth_shape,
        dtype=np.float64,
    )

    buy_hold_wealth = np.empty_like(constant_wealth)

    weight_values = weights.to_numpy(
        dtype=np.float64,
        copy=True,
    )

    weight_values /= weight_values.sum()

    completed = 0
    batches = 0

    constant_reference_passed = True
    buy_hold_reference_passed = True
    terminal_reference_passed = True

    started = perf_counter()

    while completed < config.num_simulations:
        current_batch = min(
            batch_size,
            config.num_simulations - completed,
        )

        gross = batch_generator(
            model,
            config,
            generator,
            current_batch,
        )

        constant = calculate_portfolio_wealth_batch(
            gross,
            weights,
            SYMBOLS,
            constant_config,
        )

        buy_hold = calculate_portfolio_wealth_batch(
            gross,
            weights,
            SYMBOLS,
            buy_hold_config,
        )

        reference_constant_terminal = config.initial_capital * np.prod(
            gross @ weight_values,
            axis=1,
        )

        reference_buy_hold_terminal = config.initial_capital * (
            np.prod(gross, axis=1) @ weight_values
        )

        terminal_reference_passed = (
            terminal_reference_passed
            and np.allclose(
                constant[:, -1],
                reference_constant_terminal,
                rtol=1e-10,
                atol=1e-8,
            )
            and np.allclose(
                buy_hold[:, -1],
                reference_buy_hold_terminal,
                rtol=1e-10,
                atol=1e-8,
            )
        )

        # Verify complete paths for a small sample
        # from every batch using explicit reference loops.
        reference_constant, reference_buy_hold = reference_paths(
            gross[:3],
            weight_values,
            config.initial_capital,
        )

        constant_reference_passed = constant_reference_passed and np.allclose(
            constant[:3],
            reference_constant,
            rtol=1e-10,
            atol=1e-8,
        )

        buy_hold_reference_passed = buy_hold_reference_passed and np.allclose(
            buy_hold[:3],
            reference_buy_hold,
            rtol=1e-10,
            atol=1e-8,
        )

        stop = completed + current_batch

        constant_wealth[completed:stop] = constant
        buy_hold_wealth[completed:stop] = buy_hold

        completed = stop
        batches += 1

    elapsed = perf_counter() - started

    first_period_equal = np.allclose(
        constant_wealth[:, 1],
        buy_hold_wealth[:, 1],
        rtol=1e-12,
        atol=1e-8,
    )

    first_gross = batch_generator(
        model,
        config,
        create_random_generator(config.seed),
        10,
    )

    repeated = calculate_portfolio_wealth_batch(
        first_gross,
        weights,
        SYMBOLS,
        constant_config,
    )

    checks = {
        "Complete simulation count": (completed == config.num_simulations),
        "Constant-weight dimensions": (constant_wealth.shape == config.wealth_shape),
        "Buy-and-hold dimensions": (buy_hold_wealth.shape == config.wealth_shape),
        "Constant-weight initial capital": (constant_wealth[:, 0] == config.initial_capital).all(),
        "Buy-and-hold initial capital": (buy_hold_wealth[:, 0] == config.initial_capital).all(),
        "Finite constant-weight wealth": (np.isfinite(constant_wealth).all()),
        "Finite buy-and-hold wealth": (np.isfinite(buy_hold_wealth).all()),
        "Positive constant-weight wealth": ((constant_wealth > 0.0).all()),
        "Positive buy-and-hold wealth": ((buy_hold_wealth > 0.0).all()),
        "Independent constant-weight paths": (constant_reference_passed),
        "Independent buy-and-hold paths": (buy_hold_reference_passed),
        "Complete terminal wealth reconciliation": (terminal_reference_passed),
        "First-period strategy equivalence": (first_period_equal),
        "Random seed reproducibility": (
            np.allclose(
                repeated,
                constant_wealth[:10],
                rtol=1e-12,
                atol=1e-8,
            )
        ),
        "Correct batch count": (batches == (config.num_simulations + batch_size - 1) // batch_size),
    }

    print("\n" + "=" * 90)
    print(f"SIMULATION MODEL: {config.method.upper()}")
    print("=" * 90)

    print(f"Completed paths:       {completed:,}")
    print(f"Completed batches:     {batches}")
    print(f"Wealth matrix shape:   {config.wealth_shape}")

    print_distribution(
        "Constant-weight portfolio",
        constant_wealth,
        config.initial_capital,
    )

    print_distribution(
        "Buy-and-hold portfolio",
        buy_hold_wealth,
        config.initial_capital,
    )

    print("\nPaired strategy comparison:")
    print("-" * 75)

    constant_terminal = constant_wealth[:, -1]
    buy_hold_terminal = buy_hold_wealth[:, -1]

    print(f"Constant weight ends higher: {np.mean(constant_terminal > buy_hold_terminal):.4%}")
    print(f"Buy and hold ends higher:    {np.mean(buy_hold_terminal > constant_terminal):.4%}")
    print(f"Equal terminal outcomes:     {np.mean(constant_terminal == buy_hold_terminal):.4%}")

    print("\nIndependent verification:")
    print("-" * 75)

    for name, passed in checks.items():
        status = "OK" if passed else "FAIL"
        print(f"[{status}] {name}")

    passed_count = sum(bool(value) for value in checks.values())

    print("\nPerformance benchmark:")
    print("-" * 75)

    print(f"Simulation and verification: {elapsed:.4f} seconds")

    print(
        f"Stored portfolio wealth:     "
        f"{(constant_wealth.nbytes + buy_hold_wealth.nbytes) / 1048576:.4f}"
        " MiB"
    )

    print(f"Verification checks:          {passed_count}/{len(checks)}")

    return passed_count == len(checks)


def main() -> int:
    """Execute the full portfolio simulation verification."""
    started = perf_counter()

    print("=" * 90)
    print("QUANTSCOPE - PORTFOLIO SIMULATION VERIFICATION")
    print("=" * 90)

    config = SimulationConfig()

    try:
        retrieval_start = perf_counter()

        prices = get_price_matrix(
            SYMBOLS,
            START,
            END,
            price_field=config.price_field,
        )

        retrieval_time = perf_counter() - retrieval_start

        weights = create_equal_weight_portfolio(SYMBOLS)

        calibration = calibrate_gbm(
            prices,
            config,
        )

        gbm_model = prepare_gbm_model(
            calibration,
            config,
        )

        bootstrap_config = replace(
            config,
            method="historical_bootstrap",
        )

        bootstrap_model = calibrate_historical_bootstrap(
            prices,
            bootstrap_config,
        )

        print("\nExperiment configuration:")
        print("-" * 90)

        print(f"Assets:          {len(SYMBOLS)}")
        print(f"Initial capital: ${config.initial_capital:,.2f}")
        print(f"Horizon:         {config.horizon}")
        print(f"Simulations:     {config.num_simulations:,}")
        print(f"Random seed:     {config.seed}")
        print("Allocation:      Equal weight")
        print(f"Weight per asset: {weights.iloc[0]:.6%}")
        print(f"Total weight:    {weights.sum():.10f}")

        gbm_passed = verify_model(
            gbm_model,
            generate_gbm_return_batch,
            config,
            weights,
        )

        bootstrap_passed = verify_model(
            bootstrap_model,
            generate_bootstrap_return_batch,
            bootstrap_config,
            weights,
        )

        print("\n" + "=" * 90)
        print("FINAL VERIFICATION SUMMARY")
        print("=" * 90)

        print(f"GBM portfolio simulation: {'PASSED' if gbm_passed else 'FAILED'}")

        print(f"Bootstrap portfolio simulation: {'PASSED' if bootstrap_passed else 'FAILED'}")

        print(f"Database retrieval: {retrieval_time:.4f} seconds")

        print(f"Complete execution: {perf_counter() - started:.4f} seconds")

        if not (gbm_passed and bootstrap_passed):
            return 1

        print("\nAll portfolio simulation verification checks passed.")

        print("Simulated financial outcomes depend on historical model assumptions.")

        return 0

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
