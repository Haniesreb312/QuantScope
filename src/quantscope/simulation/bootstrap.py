"""Historical return bootstrap models for Monte Carlo simulations."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantscope.analytics.exceptions import AnalyticsError
from quantscope.analytics.returns import calculate_simple_returns
from quantscope.simulation.config import SimulationConfig
from quantscope.simulation.exceptions import (
    SimulationCalculationError,
    SimulationCalibrationError,
    SimulationValidationError,
)
from quantscope.simulation.random import validate_random_generator
from quantscope.simulation.validation import (
    validate_batch_request,
    validate_simulation_assets,
    validate_simulation_config,
    validate_simulation_prices,
    validate_simulation_returns,
)


@dataclass(frozen=True, slots=True)
class HistoricalBootstrapModel:
    """Prepared historical gross returns for empirical resampling.

    Each row represents a complete historical observation
    across all assets.

    Sampling complete rows preserves contemporaneous
    cross-asset dependence.
    """

    assets: tuple[str, ...]
    historical_gross_returns: np.ndarray

    @property
    def asset_count(self) -> int:
        """Return the number of modeled assets."""
        return len(self.assets)

    @property
    def observation_count(self) -> int:
        """Return the number of available historical observations."""
        return self.historical_gross_returns.shape[0]


def prepare_bootstrap_model(
    returns: pd.DataFrame,
    config: SimulationConfig | None = None,
) -> HistoricalBootstrapModel:
    """Prepare a bootstrap model using historical simple returns."""
    if config is None:
        config = SimulationConfig(method="historical_bootstrap")

    config = validate_simulation_config(config)

    validated = validate_simulation_returns(returns)

    assets = validate_simulation_assets(validated.columns.tolist())

    config.validate_asset_count(len(assets))

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
        ):
            gross_returns = 1.0 + validated.to_numpy(
                dtype=np.float64,
                copy=True,
            )

    except FloatingPointError as exc:
        raise SimulationCalibrationError("Historical gross return conversion failed.") from exc

    if not np.isfinite(gross_returns).all() or (gross_returns <= 0.0).any():
        raise SimulationCalibrationError(
            "Historical gross returns must be finite and strictly positive."
        )

    gross_returns.setflags(write=False)

    return HistoricalBootstrapModel(
        assets=tuple(assets),
        historical_gross_returns=gross_returns,
    )


def calibrate_historical_bootstrap(
    prices: pd.DataFrame,
    config: SimulationConfig | None = None,
) -> HistoricalBootstrapModel:
    """Prepare a historical bootstrap model from historical prices."""
    if config is None:
        config = SimulationConfig(method="historical_bootstrap")

    config = validate_simulation_config(config)

    validated = validate_simulation_prices(prices)

    config.validate_asset_count(len(validated.columns))

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            divide="raise",
        ):
            returns = calculate_simple_returns(validated)

    except (AnalyticsError, FloatingPointError) as exc:
        raise SimulationCalibrationError("Historical simple return calculation failed.") from exc

    return prepare_bootstrap_model(
        returns,
        config,
    )


def generate_bootstrap_return_batch(
    model: HistoricalBootstrapModel,
    config: SimulationConfig,
    generator: np.random.Generator,
    num_paths: int,
) -> np.ndarray:
    """Generate an IID historical bootstrap gross-return batch.

    Historical observations are sampled uniformly with replacement.

    Output shape:
        (num_paths, horizon, asset_count)
    """
    if not isinstance(
        model,
        HistoricalBootstrapModel,
    ):
        raise SimulationValidationError("Expected a HistoricalBootstrapModel instance.")

    generator = validate_random_generator(generator)

    assets = validate_simulation_assets(list(model.assets))

    asset_count = len(assets)

    num_paths = validate_batch_request(
        config,
        asset_count,
        num_paths,
    )

    historical = model.historical_gross_returns

    if not isinstance(
        historical,
        np.ndarray,
    ):
        raise SimulationValidationError("Historical gross returns must be a NumPy array.")

    if historical.dtype != np.float64:
        raise SimulationValidationError("Historical gross returns must use float64.")

    if historical.ndim != 2 or historical.shape[0] < 2 or historical.shape[1] != asset_count:
        raise SimulationValidationError("Historical gross return dimensions are invalid.")

    if not np.isfinite(historical).all() or (historical <= 0.0).any():
        raise SimulationValidationError(
            "Historical gross returns must be finite and strictly positive."
        )

    indices = generator.integers(
        low=0,
        high=historical.shape[0],
        size=(num_paths, config.horizon),
        dtype=np.int64,
    )

    batch = historical[indices]

    expected_shape = (
        num_paths,
        config.horizon,
        asset_count,
    )

    if batch.shape != expected_shape:
        raise SimulationCalculationError("Generated bootstrap batch dimensions are invalid.")

    return batch
