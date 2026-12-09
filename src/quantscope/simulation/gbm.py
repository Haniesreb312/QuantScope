"""Geometric Brownian Motion calibration for financial simulations."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantscope.simulation.config import SimulationConfig
from quantscope.simulation.exceptions import (
    SimulationCalibrationError,
)
from quantscope.simulation.validation import (
    validate_simulation_config,
    validate_simulation_prices,
)


@dataclass(frozen=True, slots=True)
class GBMCalibration:
    """Estimated parameters for correlated Geometric Brownian Motion.

    The periodic log-return mean and covariance are retained
    directly for simulation.

    Annualized drift represents GBM price-process drift, not
    annualized arithmetic historical simple returns.
    """

    log_returns: pd.DataFrame
    initial_prices: pd.Series

    periodic_log_mean: pd.Series
    periodic_log_covariance: pd.DataFrame

    annualized_log_mean: pd.Series
    annualized_covariance: pd.DataFrame
    annualized_drift: pd.Series
    annualized_volatility: pd.Series

    periods_per_year: int

    @property
    def asset_count(self) -> int:
        """Return the number of calibrated assets."""
        return len(self.initial_prices)

    @property
    def observation_count(self) -> int:
        """Return the number of historical log returns."""
        return len(self.log_returns)

    @property
    def assets(self) -> tuple[str, ...]:
        """Return asset labels in calibration order."""
        return tuple(self.initial_prices.index)


def calibrate_gbm(
    prices: pd.DataFrame,
    config: SimulationConfig | None = None,
) -> GBMCalibration:
    """Calibrate a GBM model using historical log returns.

    Sample covariance uses N-1 normalization.

    Constant-price assets and singular sample covariance
    matrices are permitted at the calibration stage.
    """
    if config is None:
        config = SimulationConfig()

    config = validate_simulation_config(config)

    validated_prices = validate_simulation_prices(prices)

    config.validate_asset_count(len(validated_prices.columns))

    assets = validated_prices.columns.copy()

    price_values = validated_prices.to_numpy(dtype=np.float64)

    frequency = config.periods_per_year

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            divide="raise",
        ):
            log_values = np.log(price_values)

            returns = np.diff(
                log_values,
                axis=0,
            )

            periodic_mean = returns.mean(axis=0)

            centered = returns - periodic_mean

            periodic_covariance = (centered.T @ centered) / (len(returns) - 1)

            periodic_variance = np.diag(periodic_covariance)

            annual_log_mean = periodic_mean * frequency

            annual_covariance = periodic_covariance * frequency

            annual_variance = periodic_variance * frequency

            annual_volatility = np.sqrt(annual_variance)

            annual_drift = annual_log_mean + 0.5 * annual_variance

    except FloatingPointError as exc:
        raise SimulationCalibrationError("GBM calibration produced a numerical error.") from exc

    calculated_arrays = (
        returns,
        periodic_mean,
        periodic_covariance,
        annual_log_mean,
        annual_covariance,
        annual_volatility,
        annual_drift,
    )

    if not all(np.isfinite(values).all() for values in calculated_arrays):
        raise SimulationCalibrationError("GBM calibration produced nonfinite parameters.")

    if (periodic_variance < 0.0).any():
        raise SimulationCalibrationError("GBM calibration produced negative variance.")

    log_returns = pd.DataFrame(
        returns,
        index=validated_prices.index[1:],
        columns=assets,
    )

    initial_prices = validated_prices.iloc[-1].copy()
    initial_prices.name = "initial_price"

    return GBMCalibration(
        log_returns=log_returns,
        initial_prices=initial_prices,
        periodic_log_mean=pd.Series(
            periodic_mean,
            index=assets,
            name="periodic_log_mean",
        ),
        periodic_log_covariance=pd.DataFrame(
            periodic_covariance,
            index=assets,
            columns=assets,
        ),
        annualized_log_mean=pd.Series(
            annual_log_mean,
            index=assets,
            name="annualized_log_mean",
        ),
        annualized_covariance=pd.DataFrame(
            annual_covariance,
            index=assets,
            columns=assets,
        ),
        annualized_drift=pd.Series(
            annual_drift,
            index=assets,
            name="annualized_drift",
        ),
        annualized_volatility=pd.Series(
            annual_volatility,
            index=assets,
            name="annualized_volatility",
        ),
        periods_per_year=frequency,
    )
