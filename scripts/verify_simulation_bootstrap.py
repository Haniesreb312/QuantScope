"""Verify empirical bootstrap simulations using PostgreSQL market data."""

from datetime import date
from time import perf_counter

import numpy as np

from quantscope.analytics.market_data import get_price_matrix
from quantscope.database.connection import dispose_engine
from quantscope.simulation.bootstrap import (
    calibrate_historical_bootstrap,
    generate_bootstrap_return_batch,
)
from quantscope.simulation.config import SimulationConfig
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


def main() -> int:
    """Execute independent historical bootstrap verification."""
    started = perf_counter()

    config = SimulationConfig(method="historical_bootstrap")

    print("=" * 90)
    print("QUANTSCOPE - HISTORICAL BOOTSTRAP VERIFICATION")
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

        model = calibrate_historical_bootstrap(
            prices,
            config,
        )

        preparation_time = perf_counter() - preparation_start

        reference_historical = 1.0 + prices.pct_change().iloc[1:].to_numpy(dtype=np.float64)

        historical = model.historical_gross_returns

        historical_count = model.observation_count
        asset_count = model.asset_count

        batch_size = config.effective_batch_size(asset_count)

        generator = create_random_generator(config.seed)

        reference_generator = create_random_generator(config.seed)

        sample_counts = np.zeros(
            historical_count,
            dtype=np.int64,
        )

        running_mean = np.zeros(
            asset_count,
            dtype=np.float64,
        )

        running_m2 = np.zeros(
            (asset_count, asset_count),
            dtype=np.float64,
        )

        completed_paths = 0
        observation_count = 0
        batch_count = 0

        all_rows_match = True

        minimum_gross = float("inf")
        maximum_gross = 0.0

        simulation_start = perf_counter()

        while completed_paths < config.num_simulations:
            current_batch = min(
                batch_size,
                config.num_simulations - completed_paths,
            )

            batch = generate_bootstrap_return_batch(
                model,
                config,
                generator,
                current_batch,
            )

            reference_indices = reference_generator.integers(
                low=0,
                high=historical_count,
                size=(
                    current_batch,
                    config.horizon,
                ),
                dtype=np.int64,
            )

            reference_batch = reference_historical[reference_indices]

            all_rows_match = all_rows_match and np.allclose(
                batch,
                reference_batch,
                atol=1e-14,
                rtol=1e-12,
            )

            del reference_batch

            sample_counts += np.bincount(
                reference_indices.ravel(),
                minlength=historical_count,
            )

            minimum_gross = min(
                minimum_gross,
                float(batch.min()),
            )

            maximum_gross = max(
                maximum_gross,
                float(batch.max()),
            )

            observations = batch.reshape(
                -1,
                asset_count,
            )

            batch_observation_count = len(observations)

            batch_mean = observations.mean(axis=0)

            centered = observations - batch_mean

            batch_m2 = centered.T @ centered

            combined_count = observation_count + batch_observation_count

            delta = batch_mean - running_mean

            running_m2 += (
                batch_m2
                + np.outer(delta, delta)
                * observation_count
                * batch_observation_count
                / combined_count
            )

            running_mean += delta * batch_observation_count / combined_count

            observation_count = combined_count

            completed_paths += current_batch
            batch_count += 1

            del batch, observations, centered

        simulation_time = perf_counter() - simulation_start

        expected_mean = reference_historical.mean(axis=0)

        expected_covariance = np.cov(
            reference_historical,
            rowvar=False,
            ddof=0,
        )

        empirical_covariance = running_m2 / (observation_count - 1)

        mean_standard_errors = np.sqrt(np.diag(expected_covariance) / observation_count)

        mean_z_scores = np.abs(running_mean - expected_mean) / mean_standard_errors

        # Estimate covariance sampling errors directly
        # from the empirical distribution's fourth moments.
        historical_centered = reference_historical - expected_mean

        cross_products = historical_centered[:, :, None] * historical_centered[:, None, :]

        covariance_standard_errors = np.sqrt(
            cross_products.var(
                axis=0,
                ddof=0,
            )
            / observation_count
        )

        covariance_errors = np.abs(empirical_covariance - expected_covariance)

        covariance_passed = (covariance_errors <= 6.0 * covariance_standard_errors + 1e-12).all()

        expected_standard_deviations = np.sqrt(np.diag(expected_covariance))

        empirical_standard_deviations = np.sqrt(np.diag(empirical_covariance))

        expected_correlation = expected_covariance / np.outer(
            expected_standard_deviations,
            expected_standard_deviations,
        )

        empirical_correlation = empirical_covariance / np.outer(
            empirical_standard_deviations,
            empirical_standard_deviations,
        )

        maximum_correlation_error = float(
            np.max(np.abs(empirical_correlation - expected_correlation))
        )

        probability = 1.0 / historical_count

        expected_sample_count = observation_count * probability

        frequency_standard_error = np.sqrt(observation_count * probability * (1.0 - probability))

        frequency_z_scores = (
            np.abs(sample_counts - expected_sample_count) / frequency_standard_error
        )

        first = generate_bootstrap_return_batch(
            model,
            config,
            create_random_generator(config.seed),
            10,
        )

        second = generate_bootstrap_return_batch(
            model,
            config,
            create_random_generator(config.seed),
            10,
        )

        different = generate_bootstrap_return_batch(
            model,
            config,
            create_random_generator(123),
            10,
        )

        print("\nSimulation configuration:")
        print("-" * 90)

        print(f"Assets:                   {asset_count}")
        print(f"Historical return rows:   {historical_count:,}")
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
            print(
                f"{asset:<8}"
                f"{expected_mean[index] - 1.0:>15.8f}"
                f"{running_mean[index] - 1.0:>18.8f}"
                f"{expected_standard_deviations[index]:>15.8f}"
                f"{empirical_standard_deviations[index]:>18.8f}"
            )

        print("\nSampling diagnostics:")
        print("-" * 90)

        print(f"Expected samples per row:   {expected_sample_count:.4f}")
        print(f"Minimum samples per row:    {sample_counts.min():,}")
        print(f"Maximum samples per row:    {sample_counts.max():,}")
        print(f"Maximum frequency z-score:  {frequency_z_scores.max():.6f}")
        print(f"Maximum mean z-score:       {mean_z_scores.max():.6f}")
        print(f"Maximum correlation error:  {maximum_correlation_error:.8f}")
        print(f"Minimum gross return:       {minimum_gross:.8f}")
        print(f"Maximum gross return:       {maximum_gross:.8f}")

        checks = {
            "Complete simulation path count": (completed_paths == config.num_simulations),
            "Complete return vector count": (
                observation_count == config.num_simulations * config.horizon
            ),
            "Historical observation count": (historical_count == len(prices) - 1),
            "Asset label alignment": (model.assets == tuple(SYMBOLS)),
            "Historical return reconciliation": (
                np.allclose(
                    historical,
                    reference_historical,
                    atol=1e-14,
                    rtol=1e-12,
                )
            ),
            "Correct batch count": (
                batch_count == (config.num_simulations + batch_size - 1) // batch_size
            ),
            "Complete historical row sampling": (all_rows_match),
            "Sampling frequency reconciliation": (sample_counts.sum() == observation_count),
            "Uniform sampling frequencies": (frequency_z_scores.max() <= 6.0),
            "Mean statistical reconciliation": ((mean_z_scores <= 5.0).all()),
            "Covariance statistical reconciliation": (covariance_passed),
            "Correlation reconciliation": (maximum_correlation_error <= 0.01),
            "Positive gross returns": (minimum_gross > 0.0),
            "Finite gross returns": (np.isfinite(maximum_gross)),
            "Historical return bounds": (
                np.isclose(
                    minimum_gross,
                    reference_historical.min(),
                    atol=1e-14,
                    rtol=1e-12,
                )
                and np.isclose(
                    maximum_gross,
                    reference_historical.max(),
                    atol=1e-14,
                    rtol=1e-12,
                )
            ),
            "Random seed reproducibility": (np.array_equal(first, second)),
            "Different seed produces different samples": (not np.array_equal(first, different)),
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
        print(f"Bootstrap verification: {simulation_time:.4f} seconds")
        print(f"Complete execution:   {perf_counter() - started:.4f} seconds")
        print(
            f"Asset observations per second: "
            f"{observation_count * asset_count / simulation_time:,.0f}"
        )

        print(f"\nVerification checks: {passed_count}/{len(checks)}")

        if passed_count != len(checks):
            print("Historical bootstrap verification failed.")
            return 1

        print("\nHistorical bootstrap verification completed successfully.")

        return 0

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
