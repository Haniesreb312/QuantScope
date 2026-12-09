"""Portfolio wealth compounding for stochastic financial simulations."""

import numpy as np
import pandas as pd

from quantscope.simulation.config import SimulationConfig
from quantscope.simulation.exceptions import (
    SimulationCalculationError,
    SimulationValidationError,
)
from quantscope.simulation.validation import (
    validate_batch_request,
    validate_simulation_assets,
    validate_simulation_config,
    validate_simulation_weights,
)


def validate_gross_return_batch(
    gross_returns: np.ndarray,
    assets: list[str],
    config: SimulationConfig,
) -> np.ndarray:
    """Validate simulated gross returns and batch dimensions."""
    config = validate_simulation_config(config)

    validated_assets = validate_simulation_assets(assets)

    if not isinstance(gross_returns, np.ndarray):
        raise SimulationValidationError("Simulated gross returns must be a NumPy array.")

    if gross_returns.dtype != np.float64:
        raise SimulationValidationError("Simulated gross returns must use float64.")

    if gross_returns.ndim != 3:
        raise SimulationValidationError("Simulated gross returns must be a 3D array.")

    num_paths, horizon, asset_count = gross_returns.shape

    if horizon != config.horizon:
        raise SimulationValidationError(
            "Return batch horizon does not match the simulation configuration."
        )

    if asset_count != len(validated_assets):
        raise SimulationValidationError("Return batch asset dimensions are invalid.")

    validate_batch_request(
        config,
        asset_count,
        num_paths,
    )

    if not np.isfinite(gross_returns).all():
        raise SimulationValidationError("Simulated gross returns must be finite.")

    if (gross_returns <= 0.0).any():
        raise SimulationValidationError("Simulated gross returns must be strictly positive.")

    return gross_returns


def _compound_constant_weight(
    gross_returns: np.ndarray,
    weights: np.ndarray,
    initial_capital: float,
) -> np.ndarray:
    """Calculate wealth with periodic target-weight rebalancing."""
    portfolio_growth = gross_returns @ weights

    if not np.isfinite(portfolio_growth).all() or (portfolio_growth <= 0.0).any():
        raise SimulationCalculationError("Portfolio growth factors are invalid.")

    portfolio_growth[:, 0] *= initial_capital

    return np.cumprod(
        portfolio_growth,
        axis=1,
    )


def _compound_buy_and_hold(
    gross_returns: np.ndarray,
    weights: np.ndarray,
    initial_capital: float,
) -> np.ndarray:
    """Calculate wealth without rebalancing asset allocations."""
    active = weights > 0.0

    active_weights = weights[active]

    allocations = initial_capital * active_weights

    if (allocations <= 0.0).any():
        raise SimulationCalculationError("Initial asset allocations underflowed.")

    asset_wealth = gross_returns[:, :, active].copy()

    asset_wealth[:, 0, :] *= allocations

    np.cumprod(
        asset_wealth,
        axis=1,
        out=asset_wealth,
    )

    if not np.isfinite(asset_wealth).all() or (asset_wealth <= 0.0).any():
        raise SimulationCalculationError("Simulated asset wealth contains invalid values.")

    return asset_wealth.sum(axis=2)


def calculate_portfolio_wealth_batch(
    gross_returns: np.ndarray,
    weights: pd.Series,
    assets: list[str],
    config: SimulationConfig,
) -> np.ndarray:
    """Compound a batch of simulated asset gross returns.

    Input shape:
        (num_paths, horizon, asset_count)

    Output shape:
        (num_paths, horizon + 1)

    Column zero contains the initial portfolio capital.

    Portfolio weights are aligned to the supplied asset order.
    Transaction costs, taxes, and market impact are excluded.
    """
    config = validate_simulation_config(config)

    validated_assets = validate_simulation_assets(assets)

    validated_returns = validate_gross_return_batch(
        gross_returns,
        validated_assets,
        config,
    )

    validated_weights = validate_simulation_weights(
        weights,
        validated_assets,
    )

    weight_values = validated_weights.to_numpy(
        dtype=np.float64,
        copy=True,
    )

    # Remove negligible floating-point discrepancies after
    # the existing fully invested weight validation succeeds.
    weight_values /= weight_values.sum()

    num_paths = validated_returns.shape[0]

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            divide="raise",
            under="ignore",
        ):
            if config.strategy == "constant_weight":
                compounded = _compound_constant_weight(
                    validated_returns,
                    weight_values,
                    config.initial_capital,
                )
            else:
                compounded = _compound_buy_and_hold(
                    validated_returns,
                    weight_values,
                    config.initial_capital,
                )

    except FloatingPointError as exc:
        raise SimulationCalculationError(
            "Portfolio wealth compounding produced a numerical error."
        ) from exc

    if not np.isfinite(compounded).all() or (compounded <= 0.0).any():
        raise SimulationCalculationError(
            "Simulated portfolio wealth must be finite and strictly positive."
        )

    wealth = np.empty(
        (num_paths, config.horizon + 1),
        dtype=np.float64,
    )

    wealth[:, 0] = config.initial_capital
    wealth[:, 1:] = compounded

    return wealth
