"""Correlated multivariate return generation for Monte Carlo simulations."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantscope.portfolio.exceptions import PortfolioError
from quantscope.portfolio.expected_returns import validate_expected_returns
from quantscope.portfolio.optimization import validate_covariance_matrix
from quantscope.simulation.config import SimulationConfig
from quantscope.simulation.exceptions import (
    SimulationCalculationError,
    SimulationValidationError,
)
from quantscope.simulation.gbm import GBMCalibration
from quantscope.simulation.random import validate_random_generator
from quantscope.simulation.validation import (
    validate_batch_request,
    validate_simulation_assets,
    validate_simulation_config,
)

COVARIANCE_TOLERANCE = 1e-10


@dataclass(frozen=True, slots=True)
class CorrelatedReturnModel:
    """Prepared parameters for correlated periodic log-return generation.

    The covariance factor satisfies approximately:

        factor @ factor.T = covariance

    Parameters retain the original asset ordering.
    """

    assets: tuple[str, ...]
    periodic_log_mean: np.ndarray
    covariance_factor: np.ndarray

    @property
    def asset_count(self) -> int:
        """Return the number of modeled assets."""
        return len(self.assets)


def factorize_covariance(
    covariance: pd.DataFrame,
) -> np.ndarray:
    """Construct a covariance factor supporting singular PSD matrices.

    Tiny negative eigenvalues caused by floating-point rounding
    are clipped to zero. Materially negative eigenvalues are rejected.
    """
    if not isinstance(covariance, pd.DataFrame):
        raise SimulationValidationError("Covariance must be a pandas DataFrame.")

    validate_simulation_assets(covariance.index.tolist())

    try:
        validated = validate_covariance_matrix(covariance)
    except PortfolioError as exc:
        raise SimulationValidationError(str(exc)) from exc

    values = validated.to_numpy(dtype=np.float64)

    scale = float(np.max(np.abs(values)))

    if scale == 0.0:
        return np.zeros_like(values)

    normalized = values / scale

    normalized = 0.5 * normalized + 0.5 * normalized.T

    try:
        eigenvalues, eigenvectors = np.linalg.eigh(normalized)
    except np.linalg.LinAlgError as exc:
        raise SimulationCalculationError("Covariance eigendecomposition failed.") from exc

    if not np.isfinite(eigenvalues).all() or not np.isfinite(eigenvectors).all():
        raise SimulationCalculationError("Covariance eigendecomposition produced nonfinite values.")

    if eigenvalues.min() < -COVARIANCE_TOLERANCE:
        raise SimulationValidationError("Covariance matrix must be positive semidefinite.")

    eigenvalues = np.maximum(eigenvalues, 0.0)

    factor = eigenvectors * np.sqrt(eigenvalues) * np.sqrt(scale)

    if not np.isfinite(factor).all():
        raise SimulationCalculationError("Covariance factor contains nonfinite values.")

    return factor


def prepare_correlated_model(
    periodic_log_mean: pd.Series,
    periodic_log_covariance: pd.DataFrame,
) -> CorrelatedReturnModel:
    """Validate and align parameters for correlated return simulation."""
    try:
        mean = validate_expected_returns(periodic_log_mean)
    except PortfolioError as exc:
        raise SimulationValidationError(str(exc)) from exc

    assets = validate_simulation_assets(mean.index.tolist())

    try:
        covariance = validate_covariance_matrix(
            periodic_log_covariance,
            assets,
        )
    except PortfolioError as exc:
        raise SimulationValidationError(str(exc)) from exc

    factor = factorize_covariance(covariance)

    mean_values = mean.to_numpy(
        dtype=np.float64,
        copy=True,
    )

    mean_values.setflags(write=False)
    factor.setflags(write=False)

    return CorrelatedReturnModel(
        assets=tuple(assets),
        periodic_log_mean=mean_values,
        covariance_factor=factor,
    )


def prepare_gbm_model(
    calibration: GBMCalibration,
    config: SimulationConfig,
) -> CorrelatedReturnModel:
    """Prepare a correlated return model from GBM calibration."""
    config = validate_simulation_config(config)

    if not isinstance(calibration, GBMCalibration):
        raise SimulationValidationError("Expected a GBMCalibration instance.")

    if calibration.periods_per_year != config.periods_per_year:
        raise SimulationValidationError("Calibration and simulation frequencies do not match.")

    config.validate_asset_count(calibration.asset_count)

    model = prepare_correlated_model(
        calibration.periodic_log_mean,
        calibration.periodic_log_covariance,
    )

    if model.assets != calibration.assets:
        raise SimulationValidationError("Calibration asset labels are inconsistent.")

    return model


def generate_correlated_log_returns(
    model: CorrelatedReturnModel,
    config: SimulationConfig,
    generator: np.random.Generator,
    num_paths: int,
) -> np.ndarray:
    """Generate one batch of correlated periodic log returns.

    Output shape:
        (num_paths, horizon, asset_count)

    The random generator is supplied explicitly so its state
    advances consistently across consecutive simulation batches.
    """
    if not isinstance(model, CorrelatedReturnModel):
        raise SimulationValidationError("Expected a CorrelatedReturnModel instance.")

    generator = validate_random_generator(generator)

    assets = validate_simulation_assets(list(model.assets))

    asset_count = len(assets)

    num_paths = validate_batch_request(
        config,
        asset_count,
        num_paths,
    )

    mean = model.periodic_log_mean
    factor = model.covariance_factor

    if (
        not isinstance(mean, np.ndarray)
        or not isinstance(factor, np.ndarray)
        or mean.dtype != np.float64
        or factor.dtype != np.float64
    ):
        raise SimulationValidationError("Model parameters must be float64 NumPy arrays.")

    if mean.shape != (asset_count,):
        raise SimulationValidationError("Model mean dimensions are invalid.")

    if factor.shape != (asset_count, asset_count):
        raise SimulationValidationError("Covariance factor dimensions are invalid.")

    if not np.isfinite(mean).all() or not np.isfinite(factor).all():
        raise SimulationValidationError("Model parameters must be finite.")

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
        ):
            independent = generator.standard_normal(
                (
                    num_paths,
                    config.horizon,
                    asset_count,
                )
            )

            correlated = independent @ factor.T

            correlated += mean

    except FloatingPointError as exc:
        raise SimulationCalculationError("Correlated return generation overflowed.") from exc

    if not np.isfinite(correlated).all():
        raise SimulationCalculationError("Generated log returns contain nonfinite values.")

    return correlated


def log_returns_to_gross_returns(
    log_returns: np.ndarray,
) -> np.ndarray:
    """Convert simulated log returns into positive growth factors.

    Gross return = exp(log return).

    Using gross returns avoids precision loss from subtracting
    one and then adding it back during wealth compounding.
    """
    if not isinstance(log_returns, np.ndarray):
        raise SimulationValidationError("Simulated log returns must be a NumPy array.")

    if log_returns.ndim != 3 or log_returns.size == 0:
        raise SimulationValidationError("Simulated log returns must be a nonempty 3D array.")

    if log_returns.dtype != np.float64:
        raise SimulationValidationError("Simulated log returns must use float64.")

    if not np.isfinite(log_returns).all():
        raise SimulationValidationError("Simulated log returns must be finite.")

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            under="ignore",
        ):
            gross_returns = np.exp(log_returns)
    except FloatingPointError as exc:
        raise SimulationCalculationError("Gross return conversion overflowed.") from exc

    if not np.isfinite(gross_returns).all() or (gross_returns <= 0.0).any():
        raise SimulationCalculationError("Gross returns must be finite and strictly positive.")

    return gross_returns


def generate_gbm_return_batch(
    model: CorrelatedReturnModel,
    config: SimulationConfig,
    generator: np.random.Generator,
    num_paths: int,
) -> np.ndarray:
    """Generate a batch of correlated GBM gross returns."""
    log_returns = generate_correlated_log_returns(
        model,
        config,
        generator,
        num_paths,
    )

    return log_returns_to_gross_returns(log_returns)
