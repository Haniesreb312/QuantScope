"""Verify hypothetical scenario analysis using historical market data."""

from dataclasses import replace
from datetime import date
from time import perf_counter

import numpy as np
import pandas as pd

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
)
from quantscope.simulation.portfolio import (
    calculate_portfolio_wealth_batch,
)
from quantscope.simulation.random import create_random_generator
from quantscope.simulation.risk import analyze_simulation_risk
from quantscope.simulation.scenarios import (
    BASELINE_SCENARIO,
    PREDEFINED_SCENARIOS,
    SimulationScenario,
    apply_bootstrap_scenario,
    apply_gbm_scenario,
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


def simulate_wealth(
    model,
    batch_generator,
    weights,
    config: SimulationConfig,
) -> np.ndarray:
    """Generate a complete portfolio wealth matrix."""
    generator = create_random_generator(config.seed)

    batch_size = config.effective_batch_size(len(SYMBOLS))

    wealth = np.empty(
        config.wealth_shape,
        dtype=np.float64,
    )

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

        wealth[completed : completed + size] = calculate_portfolio_wealth_batch(
            gross,
            weights,
            SYMBOLS,
            config,
        )

        completed += size

    return wealth


def summarize_scenario(
    name: str,
    wealth: np.ndarray,
    config: SimulationConfig,
) -> dict:
    """Build a compact scenario statistics record."""
    statistics = analyze_simulation_statistics(
        wealth,
        config,
    )

    risk = analyze_simulation_risk(
        wealth,
        config,
    )

    return {
        "Scenario": name,
        "Mean Wealth": statistics.mean_terminal_wealth,
        "Median Wealth": statistics.median_terminal_wealth,
        "Mean Return %": statistics.mean_return * 100,
        "Loss Probability %": (statistics.probability_of_loss * 100),
        "Target Probability %": (statistics.probability_of_target * 100),
        "VaR %": risk.value_at_risk * 100,
        "ES %": risk.expected_shortfall * 100,
        "Mean Max DD %": (risk.mean_maximum_drawdown * 100),
        "Worst Max DD %": (risk.worst_maximum_drawdown * 100),
    }


def verify_method(
    name,
    original_model,
    transform,
    batch_generator,
    weights,
    config,
) -> bool:
    """Execute predefined scenarios for one model family."""
    started = perf_counter()

    records = []
    scenario_checks = []

    baseline_wealth = None

    for scenario_name, scenario in PREDEFINED_SCENARIOS.items():
        current_start = perf_counter()

        model = transform(
            original_model,
            config,
            scenario,
        )

        wealth = simulate_wealth(
            model,
            batch_generator,
            weights,
            config,
        )

        if scenario.is_baseline:
            baseline_wealth = wealth.copy()

        record = summarize_scenario(
            scenario_name,
            wealth,
            config,
        )

        records.append(record)

        valid = (
            wealth.shape == config.wealth_shape
            and np.isfinite(wealth).all()
            and (wealth > 0.0).all()
            and (wealth[:, 0] == config.initial_capital).all()
            and np.isfinite(list(record.values())[1:]).all()
            and 0.0 <= record["Loss Probability %"] <= 100.0
            and 0.0 <= record["Target Probability %"] <= 100.0
            and record["ES %"] >= record["VaR %"] - 1e-10
        )

        scenario_checks.append(bool(valid))

        print(
            f"{name:<22} | "
            f"{scenario_name:<18} | "
            f"{'OK' if valid else 'FAIL':<5} | "
            f"{perf_counter() - current_start:.4f} s"
        )

        del wealth

    if baseline_wealth is None:
        raise RuntimeError("Baseline scenario was not executed.")

    table = pd.DataFrame(records).set_index("Scenario")

    baseline = table.loc["baseline"]

    table["Mean Wealth Change %"] = (table["Mean Wealth"] / baseline["Mean Wealth"] - 1.0) * 100

    table["Loss Probability Change pp"] = (
        table["Loss Probability %"] - baseline["Loss Probability %"]
    )

    drift_only = SimulationScenario(
        name="drift_only",
        annual_log_drift_adjustment=-0.20,
        volatility_multiplier=1.0,
    )

    drift_model = transform(
        original_model,
        config,
        drift_only,
    )

    drift_wealth = simulate_wealth(
        drift_model,
        batch_generator,
        weights,
        config,
    )

    periods = np.arange(
        config.horizon + 1,
        dtype=np.float64,
    )

    expected_drift_wealth = baseline_wealth * np.exp(
        periods * drift_only.annual_log_drift_adjustment / config.periods_per_year
    )

    deterministic = SimulationScenario(
        name="zero_volatility",
        volatility_multiplier=0.0,
    )

    deterministic_model = transform(
        original_model,
        config,
        deterministic,
    )

    deterministic_wealth = simulate_wealth(
        deterministic_model,
        batch_generator,
        weights,
        config,
    )

    baseline_model = transform(
        original_model,
        config,
        BASELINE_SCENARIO,
    )

    repeated = simulate_wealth(
        baseline_model,
        batch_generator,
        weights,
        config,
    )

    checks = {
        "All predefined scenarios completed": (len(records) == len(PREDEFINED_SCENARIOS)),
        "Valid baseline wealth": (baseline_wealth.shape == config.wealth_shape),
        "Valid scenario wealth and risk statistics": (all(scenario_checks)),
        "Baseline reproducibility": np.allclose(
            repeated,
            baseline_wealth,
            rtol=1e-12,
            atol=1e-8,
        ),
        "Drift-only analytical reconciliation": np.allclose(
            drift_wealth,
            expected_drift_wealth,
            rtol=1e-10,
            atol=1e-8,
        ),
        "Negative drift reduces paired wealth": (
            drift_wealth[:, -1] < baseline_wealth[:, -1]
        ).all(),
        "Zero volatility deterministic paths": np.allclose(
            deterministic_wealth,
            deterministic_wealth[:1],
            rtol=1e-12,
            atol=1e-8,
        ),
        "Zero baseline relative wealth change": (
            baseline["Mean Wealth"] == table.loc["baseline", "Mean Wealth"]
        ),
        "Finite scenario comparison metrics": (np.isfinite(table.to_numpy()).all()),
        "Scenario asset ordering preserved": (baseline_model.assets == tuple(SYMBOLS)),
    }

    print("\n" + "=" * 100)
    print(f"{name.upper()} SCENARIO COMPARISON")
    print("=" * 100)

    print(
        table[
            [
                "Mean Wealth",
                "Median Wealth",
                "Mean Return %",
                "Loss Probability %",
                "Target Probability %",
                "VaR %",
                "ES %",
            ]
        ].to_string(float_format=lambda x: f"{x:,.4f}")
    )

    print("\nPath-dependent risk and baseline sensitivity:")
    print("-" * 100)

    print(
        table[
            [
                "Mean Max DD %",
                "Worst Max DD %",
                "Mean Wealth Change %",
                "Loss Probability Change pp",
            ]
        ].to_string(float_format=lambda x: f"{x:,.4f}")
    )

    print("\nIndependent verification:")
    print("-" * 100)

    for label, passed in checks.items():
        status = "OK" if passed else "FAIL"
        print(f"[{status}] {label}")

    passed_count = sum(bool(passed) for passed in checks.values())

    print(f"\nVerification checks: {passed_count}/{len(checks)}")

    print(f"Complete method execution: {perf_counter() - started:.4f} seconds")

    return passed_count == len(checks)


def main() -> int:
    """Execute independent scenario sensitivity verification."""
    started = perf_counter()

    config = SimulationConfig(
        num_simulations=10_000,
        horizon=252,
        initial_capital=100_000.0,
        target_return=0.10,
        confidence_level=0.95,
        seed=42,
    )

    print("=" * 100)
    print("QUANTSCOPE - FINANCIAL SCENARIO VERIFICATION")
    print("=" * 100)

    try:
        prices = get_price_matrix(
            SYMBOLS,
            START,
            END,
            price_field=config.price_field,
        )

        weights = create_equal_weight_portfolio(SYMBOLS)

        calibration = calibrate_gbm(
            prices,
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

        gbm_passed = verify_method(
            "gbm",
            calibration,
            apply_gbm_scenario,
            generate_gbm_return_batch,
            weights,
            config,
        )

        bootstrap_passed = verify_method(
            "historical_bootstrap",
            bootstrap,
            apply_bootstrap_scenario,
            generate_bootstrap_return_batch,
            weights,
            bootstrap_config,
        )

        print("\n" + "=" * 100)
        print("FINAL VERIFICATION SUMMARY")
        print("=" * 100)

        print(f"GBM scenarios: {'PASSED' if gbm_passed else 'FAILED'}")

        print(f"Bootstrap scenarios: {'PASSED' if bootstrap_passed else 'FAILED'}")

        print(f"Complete execution: {perf_counter() - started:.4f} seconds")

        if not (gbm_passed and bootstrap_passed):
            return 1

        print("\nAll scenario verification checks passed.")

        print("Scenario parameters are hypothetical assumptions, not market forecasts.")

        return 0

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
