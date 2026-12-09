"""Verify Monte Carlo distributional statistics and portfolio risk."""

from dataclasses import replace
from datetime import date
from time import perf_counter

import numpy as np
from scipy.integrate import quad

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
from quantscope.simulation.risk import (
    analyze_simulation_risk,
)
from quantscope.simulation.statistics import (
    analyze_simulation_statistics,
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


def reference_expected_shortfall(
    returns: np.ndarray,
    confidence: float,
) -> float:
    """Integrate the empirical loss quantile over its upper tail."""
    losses = np.sort(-returns)
    count = len(losses)

    def quantile(probability):
        index = min(
            max(
                int(np.ceil(probability * count)) - 1,
                0,
            ),
            count - 1,
        )

        return float(losses[index])

    boundaries = np.arange(1, count, dtype=np.float64) / count

    boundaries = boundaries[boundaries > confidence]

    integral, _ = quad(
        quantile,
        confidence,
        1.0,
        points=boundaries,
        limit=len(boundaries) + 10,
        epsabs=1e-12,
        epsrel=1e-10,
    )

    return integral / (1.0 - confidence)


def reference_drawdowns(
    wealth: np.ndarray,
) -> np.ndarray:
    """Independently calculate drawdowns using explicit path loops."""
    results = []

    for path in wealth:
        peak = float(path[0])
        worst = 0.0

        for value in path:
            peak = max(peak, float(value))

            drawdown = float(value) / peak - 1.0

            worst = min(
                worst,
                drawdown,
            )

        results.append(worst)

    return np.asarray(
        results,
        dtype=np.float64,
    )


def simulate_model(
    model,
    batch_generator,
    weights,
    config,
):
    """Generate portfolio wealth paths for both holding strategies."""
    generator = create_random_generator(config.seed)

    batch_size = config.effective_batch_size(len(SYMBOLS))

    matrices = {
        strategy: np.empty(
            config.wealth_shape,
            dtype=np.float64,
        )
        for strategy in (
            "constant_weight",
            "buy_and_hold",
        )
    }

    completed = 0

    while completed < config.num_simulations:
        size = min(
            batch_size,
            config.num_simulations - completed,
        )

        gross = batch_generator(
            model,
            config,
            generator,
            size,
        )

        for strategy, wealth in matrices.items():
            current_config = replace(
                config,
                strategy=strategy,
            )

            wealth[completed : completed + size] = calculate_portfolio_wealth_batch(
                gross,
                weights,
                SYMBOLS,
                current_config,
            )

        completed += size

    return matrices


def verify_statistics(
    wealth,
    config,
) -> bool:
    """Independently verify distribution and risk metrics."""
    started = perf_counter()

    statistics = analyze_simulation_statistics(
        wealth,
        config,
    )

    risk = analyze_simulation_risk(
        wealth,
        config,
    )

    analytics_time = perf_counter() - started

    terminal = wealth[:, -1]

    returns = terminal / config.initial_capital - 1.0

    confidence = config.confidence_level

    reference_var = np.quantile(
        -returns,
        confidence,
        method="inverted_cdf",
    )

    reference_es = reference_expected_shortfall(
        returns,
        confidence,
    )

    # Check every drawdown on a deterministic sample of paths.
    sample_indices = np.linspace(
        0,
        len(wealth) - 1,
        50,
        dtype=int,
    )

    expected_drawdowns = reference_drawdowns(wealth[sample_indices])

    expected_bands = np.percentile(
        wealth,
        statistics.wealth_percentiles.columns.to_numpy(),
        axis=0,
        method="linear",
    ).T

    checks = {
        "Terminal wealth": np.array_equal(
            statistics.terminal_wealth,
            terminal,
        ),
        "Terminal returns": np.allclose(
            statistics.terminal_returns,
            returns,
        ),
        "Mean terminal wealth": np.isclose(
            statistics.mean_terminal_wealth,
            terminal.mean(),
        ),
        "Median terminal wealth": np.isclose(
            statistics.median_terminal_wealth,
            np.median(terminal),
        ),
        "Mean terminal return": np.isclose(
            statistics.mean_return,
            returns.mean(),
        ),
        "Probability of loss": np.isclose(
            statistics.probability_of_loss,
            np.mean(terminal < config.initial_capital),
        ),
        "Probability of target": np.isclose(
            statistics.probability_of_target,
            np.mean(returns >= config.target_return),
        ),
        "Probability partition": np.isclose(
            statistics.probability_of_loss
            + statistics.probability_of_profit
            + statistics.probability_of_break_even,
            1.0,
        ),
        "Terminal wealth standard deviation": np.isclose(
            statistics.terminal_wealth_std,
            terminal.std(ddof=1),
        ),
        "Monte Carlo standard error": np.isclose(
            statistics.wealth_standard_error,
            terminal.std(ddof=1) / np.sqrt(len(terminal)),
        ),
        "Mean wealth path": np.allclose(
            statistics.mean_wealth_path,
            wealth.mean(axis=0),
        ),
        "Wealth percentile bands": np.allclose(
            statistics.wealth_percentiles,
            expected_bands,
        ),
        "Ordered percentile bands": (
            np.diff(
                statistics.wealth_percentiles.to_numpy(),
                axis=1,
            )
            >= 0.0
        ).all(),
        "Initial percentile values": (
            statistics.wealth_percentiles.iloc[0] == config.initial_capital
        ).all(),
        "Value at Risk": np.isclose(
            risk.value_at_risk,
            reference_var,
            rtol=1e-10,
            atol=1e-12,
        ),
        "Expected Shortfall": np.isclose(
            risk.expected_shortfall,
            reference_es,
            rtol=1e-10,
            atol=1e-12,
        ),
        "Expected Shortfall exceeds VaR": (risk.expected_shortfall >= risk.value_at_risk - 1e-12),
        "Monetary VaR": np.isclose(
            risk.monetary_value_at_risk,
            reference_var * config.initial_capital,
        ),
        "Monetary Expected Shortfall": np.isclose(
            risk.monetary_expected_shortfall,
            reference_es * config.initial_capital,
        ),
        "Independent maximum drawdowns": np.allclose(
            risk.maximum_drawdowns[sample_indices],
            expected_drawdowns,
            rtol=1e-12,
            atol=1e-14,
        ),
        "Valid drawdown range": (
            (risk.maximum_drawdowns >= -1.0) & (risk.maximum_drawdowns <= 0.0)
        ).all(),
    }

    print("\n" + "=" * 85)

    print(f"{config.method.upper()} | {config.strategy.upper()}")

    print("=" * 85)

    print(f"Mean terminal wealth:     ${statistics.mean_terminal_wealth:,.2f}")

    print(f"Median terminal wealth:   ${statistics.median_terminal_wealth:,.2f}")

    print(f"Mean terminal return:     {statistics.mean_return:.4%}")

    print(f"Terminal wealth std:      ${statistics.terminal_wealth_std:,.2f}")

    print(f"Mean wealth standard error: ${statistics.wealth_standard_error:,.2f}")

    print(f"Probability of loss:      {statistics.probability_of_loss:.4%}")

    print(f"Probability of profit:    {statistics.probability_of_profit:.4%}")

    print(f"Probability of target:    {statistics.probability_of_target:.4%}")

    print(f"Target return:            {config.target_return:.2%}")

    print(f"Loss probability MC error: {statistics.loss_probability_standard_error:.4%}")

    print(f"Risk confidence level:    {confidence:.2%}")

    print(f"Effective tail observations: {risk.effective_tail_observations:.2f}")

    print(f"Simulated VaR:            {risk.value_at_risk:.4%}")

    print(f"Simulated Expected Shortfall: {risk.expected_shortfall:.4%}")

    print(f"Monetary VaR:             ${risk.monetary_value_at_risk:,.2f}")

    print(f"Monetary Expected Shortfall: ${risk.monetary_expected_shortfall:,.2f}")

    print(f"Mean maximum drawdown:    {risk.mean_maximum_drawdown:.4%}")

    print(f"Median maximum drawdown:  {risk.median_maximum_drawdown:.4%}")

    print(f"Worst maximum drawdown:   {risk.worst_maximum_drawdown:.4%}")

    print(f"Drawdown at confidence:   {risk.drawdown_at_confidence:.4%}")

    print("\nSelected wealth percentile bands:")
    print("-" * 85)

    selected = statistics.wealth_percentiles.loc[
        [0, 63, 126, 189, 252],
        [5.0, 25.0, 50.0, 75.0, 95.0],
    ]

    print(selected.to_string(float_format=lambda x: f"{x:,.2f}"))

    print("\nIndependent verification:")
    print("-" * 85)

    for name, passed in checks.items():
        status = "OK" if passed else "FAIL"
        print(f"[{status}] {name}")

    passed_count = sum(bool(value) for value in checks.values())

    print(f"\nStatistical analytics execution: {analytics_time:.4f} seconds")

    print(f"Verification checks: {passed_count}/{len(checks)}")

    return passed_count == len(checks)


def main() -> int:
    """Execute real-data simulation statistics verification."""
    started = perf_counter()

    config = SimulationConfig(
        confidence_level=0.95,
        target_return=0.10,
    )

    print("=" * 85)
    print("QUANTSCOPE - SIMULATION STATISTICS AND RISK VERIFICATION")
    print("=" * 85)

    try:
        prices = get_price_matrix(
            SYMBOLS,
            START,
            END,
            price_field=config.price_field,
        )

        weights = create_equal_weight_portfolio(SYMBOLS)

        gbm = prepare_gbm_model(
            calibrate_gbm(
                prices,
                config,
            ),
            config,
        )

        bootstrap_config = replace(
            config,
            method="historical_bootstrap",
        )

        bootstrap = calibrate_historical_bootstrap(
            prices,
            bootstrap_config,
        )

        experiments = [
            (
                gbm,
                generate_gbm_return_batch,
                config,
            ),
            (
                bootstrap,
                generate_bootstrap_return_batch,
                bootstrap_config,
            ),
        ]

        results = []

        for model, batch_generator, current in experiments:
            simulation_start = perf_counter()

            matrices = simulate_model(
                model,
                batch_generator,
                weights,
                current,
            )

            print(
                f"\n{current.method} wealth generation: "
                f"{perf_counter() - simulation_start:.4f} seconds"
            )

            for strategy, wealth in matrices.items():
                passed = verify_statistics(
                    wealth,
                    replace(
                        current,
                        strategy=strategy,
                    ),
                )

                results.append(passed)

            del matrices, wealth

        print("\n" + "=" * 85)
        print("FINAL VERIFICATION SUMMARY")
        print("=" * 85)

        print(f"Successful experiment combinations: {sum(results)}/{len(results)}")

        print(f"Complete execution: {perf_counter() - started:.4f} seconds")

        if not all(results):
            print("Simulation risk verification failed.")
            return 1

        print("\nAll simulation statistics and risk verification checks passed.")

        print("Monte Carlo standard errors measure sampling uncertainty, not model uncertainty.")

        return 0

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
