"""Verify GBM calibration using historical PostgreSQL market data."""

from datetime import date
from time import perf_counter

import numpy as np
import pandas as pd

from quantscope.analytics.market_data import (
    get_price_matrix,
)
from quantscope.database.connection import (
    dispose_engine,
)
from quantscope.simulation.config import (
    SimulationConfig,
)
from quantscope.simulation.gbm import (
    calibrate_gbm,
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


def main() -> int:
    """Execute independent simulation calibration checks."""
    start_time = perf_counter()

    print("=" * 90)
    print("QUANTSCOPE - GBM CALIBRATION VERIFICATION")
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

        calibration_start = perf_counter()

        result = calibrate_gbm(
            prices,
            config,
        )

        calibration_time = perf_counter() - calibration_start

        reference_returns = np.log(prices).diff().iloc[1:]

        reference_mean = reference_returns.mean()

        reference_covariance = reference_returns.cov()

        reference_annual_covariance = reference_covariance * config.periods_per_year

        reference_volatility = reference_returns.std(ddof=1) * np.sqrt(config.periods_per_year)

        reference_drift = reference_mean * config.periods_per_year + 0.5 * reference_volatility**2

        eigenvalues = np.linalg.eigvalsh(result.periodic_log_covariance)

        summary = pd.DataFrame(
            {
                "Initial Price": result.initial_prices,
                "Log Mean %": (result.annualized_log_mean * 100),
                "GBM Drift %": (result.annualized_drift * 100),
                "Volatility %": (result.annualized_volatility * 100),
            }
        )

        print("\nCalibration configuration:")
        print("-" * 90)
        print(f"Assets:               {result.asset_count}")
        print(f"Price observations:   {len(prices):,}")
        print(f"Log return observations: {result.observation_count:,}")
        print(f"Historical start:     {prices.index[0]}")
        print(f"Historical end:       {prices.index[-1]}")
        print(f"Periods per year:     {config.periods_per_year}")

        print("\nCalibrated asset parameters:")
        print("-" * 90)
        print(summary.to_string(float_format=lambda x: f"{x:.6f}"))

        print("\nCovariance diagnostics:")
        print("-" * 90)
        print(f"Covariance shape: {result.periodic_log_covariance.shape}")
        print(f"Minimum eigenvalue: {eigenvalues.min():.10e}")
        print(f"Maximum eigenvalue: {eigenvalues.max():.10e}")
        print(f"Matrix rank: {np.linalg.matrix_rank(result.periodic_log_covariance)}")
        print(f"Condition number: {np.linalg.cond(result.periodic_log_covariance):.6f}")

        checks = {
            "Asset count": (result.asset_count == len(SYMBOLS)),
            "Asset labels and order": (result.assets == tuple(SYMBOLS)),
            "Observation count": (result.observation_count == len(prices) - 1),
            "Historical log returns": (
                np.allclose(
                    result.log_returns,
                    reference_returns,
                    atol=1e-12,
                    rtol=1e-10,
                )
            ),
            "Initial price reconciliation": (
                np.array_equal(
                    result.initial_prices,
                    prices.iloc[-1],
                )
            ),
            "Periodic log mean": (
                np.allclose(
                    result.periodic_log_mean,
                    reference_mean,
                    atol=1e-12,
                    rtol=1e-10,
                )
            ),
            "Periodic covariance": (
                np.allclose(
                    result.periodic_log_covariance,
                    reference_covariance,
                    atol=1e-12,
                    rtol=1e-10,
                )
            ),
            "Annualized covariance": (
                np.allclose(
                    result.annualized_covariance,
                    reference_annual_covariance,
                    atol=1e-12,
                    rtol=1e-10,
                )
            ),
            "Annualized volatility": (
                np.allclose(
                    result.annualized_volatility,
                    reference_volatility,
                    atol=1e-12,
                    rtol=1e-10,
                )
            ),
            "Annualized GBM drift": (
                np.allclose(
                    result.annualized_drift,
                    reference_drift,
                    atol=1e-12,
                    rtol=1e-10,
                )
            ),
            "Drift adjustment reconciliation": (
                np.allclose(
                    result.annualized_drift - 0.5 * result.annualized_volatility**2,
                    result.annualized_log_mean,
                    atol=1e-12,
                    rtol=1e-10,
                )
            ),
            "Covariance symmetry": (
                np.allclose(
                    result.periodic_log_covariance,
                    result.periodic_log_covariance.T,
                    atol=1e-12,
                    rtol=0.0,
                )
            ),
            "Positive semidefinite covariance": (
                eigenvalues.min()
                >= -1e-10
                * max(
                    abs(eigenvalues).max(),
                    np.finfo(float).tiny,
                )
            ),
            "Finite model parameters": (np.isfinite(summary.to_numpy()).all()),
            "Nonnegative volatility": (result.annualized_volatility >= 0.0).all(),
        }

        print("\nIndependent verification:")
        print("-" * 90)

        for name, passed in checks.items():
            status = "OK" if passed else "FAIL"
            print(f"[{status}] {name}")

        passed_count = sum(bool(value) for value in checks.values())

        print("\nPerformance benchmark:")
        print("-" * 90)
        print(f"Database retrieval: {retrieval_time:.4f} seconds")
        print(f"GBM calibration:   {calibration_time:.4f} seconds")
        print(f"Complete execution: {perf_counter() - start_time:.4f} seconds")

        print(f"\nVerification checks: {passed_count}/{len(checks)}")

        if passed_count != len(checks):
            print("GBM calibration verification failed.")
            return 1

        print("\nGBM calibration completed successfully.")
        print("Historical model parameters are not guaranteed future returns.")

        return 0

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
