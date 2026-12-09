"""Verify correlated Monte Carlo simulations using real market data."""

from datetime import date
from time import perf_counter

import numpy as np

from quantscope.analytics.market_data import get_price_matrix
from quantscope.database.connection import dispose_engine
from quantscope.simulation.config import SimulationConfig
from quantscope.simulation.gbm import calibrate_gbm
from quantscope.simulation.multivariate import (
    generate_correlated_log_returns,
    log_returns_to_gross_returns,
    prepare_gbm_model,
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


def covariance_to_correlation(
    covariance: np.ndarray,
) -> np.ndarray:
    """Convert a positive-variance covariance matrix to correlation."""
    standard_deviations = np.sqrt(np.diag(covariance))

    return covariance / np.outer(
        standard_deviations,
        standard_deviations,
    )


def main() -> int:
    """Execute independent Monte Carlo simulation verification."""
    started = perf_counter()

    config = SimulationConfig()

    print("=" * 90)
    print("QUANTSCOPE - MULTIVARIATE MONTE CARLO VERIFICATION")
    print("=" * 90)

    try:
        retrieval_start = perf_counter()

        prices = get_price_matrix(
            SYMBOLS,
            START,
            END,
            price_field=config.price_field,
        )

        retrieval_time = perf_counter() - retrieval_start

        preparation_start = perf_counter()

        calibration = calibrate_gbm(
            prices,
            config,
        )

        model = prepare_gbm_model(
            calibration,
            config,
        )

        preparation_time = perf_counter() - preparation_start

        asset_count = model.asset_count

        batch_size = config.effective_batch_size(asset_count)

        expected_mean = calibration.periodic_log_mean.to_numpy()

        expected_covariance = calibration.periodic_log_covariance.to_numpy()

        generator = create_random_generator(config.seed)

        observation_count = 0
        completed_paths = 0
        batch_count = 0

        running_mean = np.zeros(
            asset_count,
            dtype=np.float64,
        )

        running_m2 = np.zeros(
            (asset_count, asset_count),
            dtype=np.float64,
        )

        minimum_gross = float("inf")
        maximum_gross = 0.0

        simulation_start = perf_counter()

        while completed_paths < config.num_simulations:
            current_batch = min(
                batch_size,
                config.num_simulations - completed_paths,
            )

            logs = generate_correlated_log_returns(
                model,
                config,
                generator,
                current_batch,
            )

            gross = log_returns_to_gross_returns(logs)

            minimum_gross = min(
                minimum_gross,
                float(gross.min()),
            )

            maximum_gross = max(
                maximum_gross,
                float(gross.max()),
            )

            del gross

            observations = logs.reshape(
                -1,
                asset_count,
            )

            batch_observations = len(observations)

            batch_mean = observations.mean(axis=0)

            centered = observations - batch_mean

            batch_m2 = centered.T @ centered

            combined_count = observation_count + batch_observations

            delta = batch_mean - running_mean

            running_m2 += (
                batch_m2
                + np.outer(delta, delta) * observation_count * batch_observations / combined_count
            )

            running_mean += delta * batch_observations / combined_count

            observation_count = combined_count

            completed_paths += current_batch
            batch_count += 1

            del centered, observations, logs

        simulation_time = perf_counter() - simulation_start

        empirical_covariance = running_m2 / (observation_count - 1)

        expected_correlation = covariance_to_correlation(expected_covariance)

        empirical_correlation = covariance_to_correlation(empirical_covariance)

        mean_standard_errors = np.sqrt(np.diag(expected_covariance) / observation_count)

        mean_z_scores = np.abs(running_mean - expected_mean) / mean_standard_errors

        covariance_standard_errors = np.sqrt(
            (
                np.outer(
                    np.diag(expected_covariance),
                    np.diag(expected_covariance),
                )
                + expected_covariance**2
            )
            / (observation_count - 1)
        )

        covariance_z_scores = (
            np.abs(empirical_covariance - expected_covariance) / covariance_standard_errors
        )

        maximum_correlation_error = float(
            np.max(np.abs(empirical_correlation - expected_correlation))
        )

        reconstructed_covariance = model.covariance_factor @ model.covariance_factor.T

        first = generate_correlated_log_returns(
            model,
            config,
            create_random_generator(config.seed),
            10,
        )

        second = generate_correlated_log_returns(
            model,
            config,
            create_random_generator(config.seed),
            10,
        )

        different = generate_correlated_log_returns(
            model,
            config,
            create_random_generator(123),
            10,
        )

        print("\nSimulation configuration:")
        print("-" * 90)

        print(f"Assets:                   {asset_count}")
        print(f"Simulation paths:         {completed_paths:,}")
        print(f"Horizon:                  {config.horizon}")

        print(f"Return vectors:           {observation_count:,}")
        print(f"Asset observations:       {observation_count * asset_count:,}")
        print(f"Effective batch size:     {batch_size}")
        print(f"Completed batches:        {batch_count}")
        print(f"Random seed:              {config.seed}")

        print("\nStatistical reconciliation:")
        print("-" * 90)

        print(
            f"{'Asset':<8}"
            f"{'Target mean':>15}"
            f"{'Simulated mean':>18}"
            f"{'Target vol':>15}"
            f"{'Simulated vol':>18}"
        )

        for index, asset in enumerate(model.assets):
            expected_vol = np.sqrt(expected_covariance[index, index])

            empirical_vol = np.sqrt(empirical_covariance[index, index])

            print(
                f"{asset:<8}"
                f"{expected_mean[index]:>15.8f}"
                f"{running_mean[index]:>18.8f}"
                f"{expected_vol:>15.8f}"
                f"{empirical_vol:>18.8f}"
            )

        print("\nNumerical diagnostics:")
        print("-" * 90)

        print(f"Maximum mean z-score:       {mean_z_scores.max():.6f}")
        print(f"Maximum covariance z-score: {covariance_z_scores.max():.6f}")
        print(f"Maximum correlation error:  {maximum_correlation_error:.8f}")
        print(f"Minimum gross return:       {minimum_gross:.8f}")
        print(f"Maximum gross return:       {maximum_gross:.8f}")

        checks = {
            "Complete simulation path count": (completed_paths == config.num_simulations),
            "Complete return vector count": (
                observation_count == config.num_simulations * config.horizon
            ),
            "Asset label alignment": (model.assets == tuple(SYMBOLS)),
            "Correct batch count": (
                batch_count == (config.num_simulations + batch_size - 1) // batch_size
            ),
            "Covariance factor reconstruction": (
                np.allclose(
                    reconstructed_covariance,
                    expected_covariance,
                    atol=1e-12,
                    rtol=1e-10,
                )
            ),
            "Finite simulated means": (np.isfinite(running_mean).all()),
            "Finite simulated covariance": (np.isfinite(empirical_covariance).all()),
            "Mean statistical reconciliation": ((mean_z_scores <= 5.0).all()),
            "Covariance statistical reconciliation": ((covariance_z_scores <= 6.0).all()),
            "Correlation reconciliation": (maximum_correlation_error <= 0.01),
            "Positive gross returns": (minimum_gross > 0.0),
            "Finite gross returns": (np.isfinite(maximum_gross)),
            "Random seed reproducibility": (np.array_equal(first, second)),
            "Different seed independence check": (not np.array_equal(first, different)),
        }

        print("\nIndependent verification:")
        print("-" * 90)

        for name, passed in checks.items():
            status = "OK" if passed else "FAIL"
            print(f"[{status}] {name}")

        passed_count = sum(bool(value) for value in checks.values())

        print("\nPerformance benchmark:")
        print("-" * 90)

        print(f"Database retrieval:   {retrieval_time:.4f} seconds")
        print(f"Model preparation:    {preparation_time:.4f} seconds")
        print(f"Monte Carlo execution: {simulation_time:.4f} seconds")
        print(f"Complete execution:   {perf_counter() - started:.4f} seconds")
        print(
            f"Asset observations per second: "
            f"{observation_count * asset_count / simulation_time:,.0f}"
        )

        print(f"\nVerification checks: {passed_count}/{len(checks)}")

        if passed_count != len(checks):
            print("Monte Carlo verification failed.")
            return 1

        print("\nCorrelated Monte Carlo verification completed successfully.")

        return 0

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
