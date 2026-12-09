"""Input validation for stochastic financial simulations."""

import numpy as np
import pandas as pd

from quantscope.analytics.exceptions import AnalyticsError
from quantscope.analytics.validation import validate_prices
from quantscope.portfolio.exceptions import PortfolioError
from quantscope.portfolio.validation import (
    validate_assets,
    validate_portfolio_returns,
    validate_weights,
)
from quantscope.simulation.config import (
    MAX_ASSETS,
    SimulationConfig,
)
from quantscope.simulation.exceptions import (
    SimulationResourceError,
    SimulationValidationError,
)

MIN_PRICE_OBSERVATIONS = 3
MIN_RETURN_OBSERVATIONS = 2


def validate_simulation_config(
    config: SimulationConfig,
) -> SimulationConfig:
    """Validate an existing simulation configuration."""
    if not isinstance(config, SimulationConfig):
        raise SimulationValidationError("Expected a SimulationConfig instance.")

    return config


def validate_simulation_assets(
    assets: list[str],
) -> list[str]:
    """Validate simulation asset labels and asset count."""
    try:
        validated = validate_assets(assets)
    except PortfolioError as exc:
        raise SimulationValidationError(str(exc)) from exc

    if len(validated) > MAX_ASSETS:
        raise SimulationResourceError(f"Simulations support at most {MAX_ASSETS} assets.")

    return validated


def validate_simulation_prices(
    prices: pd.DataFrame,
) -> pd.DataFrame:
    """Validate historical prices for simulation calibration."""
    if not isinstance(prices, pd.DataFrame):
        raise SimulationValidationError("Historical prices must be a pandas DataFrame.")

    if isinstance(prices.index, pd.MultiIndex):
        raise SimulationValidationError("Historical prices cannot use a MultiIndex.")

    validate_simulation_assets(prices.columns.tolist())

    try:
        validate_prices(
            prices,
            min_observations=MIN_PRICE_OBSERVATIONS,
        )
    except AnalyticsError as exc:
        raise SimulationValidationError(str(exc)) from exc

    validated = prices.astype(np.float64).copy()

    values = validated.to_numpy()

    if not np.isfinite(values).all():
        raise SimulationValidationError("Historical prices must be finite float64 values.")

    if (values <= 0.0).any():
        raise SimulationValidationError("Historical prices must be strictly positive.")

    return validated


def validate_simulation_returns(
    returns: pd.DataFrame,
) -> pd.DataFrame:
    """Validate historical simple returns for bootstrap simulation."""
    if not isinstance(returns, pd.DataFrame):
        raise SimulationValidationError("Historical returns must be a pandas DataFrame.")

    validate_simulation_assets(returns.columns.tolist())

    try:
        validated = validate_portfolio_returns(
            returns,
            min_observations=MIN_RETURN_OBSERVATIONS,
        )
    except PortfolioError as exc:
        raise SimulationValidationError(str(exc)) from exc

    values = validated.to_numpy()

    if not np.isfinite(values).all():
        raise SimulationValidationError("Historical returns must be finite.")

    if (values <= -1.0).any():
        raise SimulationValidationError("Historical simple returns must exceed -100%.")

    return validated


def validate_simulation_weights(
    weights: pd.Series,
    assets: list[str],
) -> pd.Series:
    """Validate fully invested, long-only portfolio weights."""
    validated_assets = validate_simulation_assets(assets)

    try:
        return validate_weights(
            weights,
            validated_assets,
        )
    except PortfolioError as exc:
        raise SimulationValidationError(str(exc)) from exc


def validate_batch_request(
    config: SimulationConfig,
    asset_count: int,
    num_paths: int,
) -> int:
    """Validate the number of paths generated in one batch."""
    validated_config = validate_simulation_config(config)

    maximum_batch = validated_config.effective_batch_size(asset_count)

    if isinstance(num_paths, (bool, np.bool_)):
        raise SimulationValidationError("Batch path count must be an integer.")

    if not isinstance(
        num_paths,
        (int, np.integer),
    ):
        raise SimulationValidationError("Batch path count must be an integer.")

    validated_paths = int(num_paths)

    if validated_paths < 1:
        raise SimulationValidationError("Batch path count must be positive.")

    if validated_paths > maximum_batch:
        raise SimulationResourceError(
            f"Requested batch exceeds the effective batch size of {maximum_batch:,} paths."
        )

    return validated_paths
