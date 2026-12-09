"""Statistical analysis of simulated portfolio wealth paths."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantscope.simulation.config import SimulationConfig
from quantscope.simulation.exceptions import (
    SimulationCalculationError,
    SimulationValidationError,
)
from quantscope.simulation.validation import (
    validate_simulation_config,
)

DEFAULT_PERCENTILES = (
    1.0,
    5.0,
    10.0,
    25.0,
    50.0,
    75.0,
    90.0,
    95.0,
    99.0,
)


@dataclass(frozen=True, slots=True)
class SimulationStatistics:
    """Distributional statistics for simulated portfolio outcomes."""

    initial_capital: float
    target_return: float

    terminal_wealth: np.ndarray
    terminal_returns: np.ndarray

    mean_terminal_wealth: float
    median_terminal_wealth: float
    minimum_terminal_wealth: float
    maximum_terminal_wealth: float

    mean_return: float
    median_return: float

    terminal_wealth_std: float | None
    terminal_return_std: float | None
    wealth_standard_error: float | None
    return_standard_error: float | None

    probability_of_loss: float
    probability_of_profit: float
    probability_of_break_even: float
    probability_of_target: float

    loss_probability_standard_error: float
    target_probability_standard_error: float

    wealth_percentiles: pd.DataFrame
    mean_wealth_path: pd.Series

    @property
    def simulation_count(self) -> int:
        """Return the number of analyzed simulation paths."""
        return len(self.terminal_wealth)

    @property
    def horizon(self) -> int:
        """Return the number of simulated periods."""
        return len(self.mean_wealth_path) - 1


def validate_wealth_paths(
    wealth: np.ndarray,
    config: SimulationConfig,
) -> np.ndarray:
    """Validate a complete portfolio simulation wealth matrix."""
    config = validate_simulation_config(config)

    if not isinstance(wealth, np.ndarray):
        raise SimulationValidationError("Wealth paths must be a NumPy array.")

    if wealth.dtype != np.float64:
        raise SimulationValidationError("Wealth paths must use float64.")

    if wealth.ndim != 2:
        raise SimulationValidationError("Wealth paths must be a two-dimensional array.")

    if wealth.shape != config.wealth_shape:
        raise SimulationValidationError(
            f"Expected wealth shape {config.wealth_shape}, received {wealth.shape}."
        )

    if not np.isfinite(wealth).all():
        raise SimulationValidationError("Wealth paths must contain finite values.")

    if (wealth <= 0.0).any():
        raise SimulationValidationError("Wealth paths must contain positive values.")

    if not (wealth[:, 0] == config.initial_capital).all():
        raise SimulationValidationError("All paths must begin at the configured initial capital.")

    return wealth


def calculate_terminal_returns(
    wealth: np.ndarray,
    config: SimulationConfig,
) -> np.ndarray:
    """Calculate total simulated returns over the entire horizon."""
    wealth = validate_wealth_paths(
        wealth,
        config,
    )

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            divide="raise",
            under="ignore",
        ):
            returns = wealth[:, -1] / config.initial_capital - 1.0

    except FloatingPointError as exc:
        raise SimulationCalculationError("Terminal return calculation failed.") from exc

    if not np.isfinite(returns).all():
        raise SimulationCalculationError("Terminal returns contain nonfinite values.")

    return returns


def _validate_percentiles(
    percentiles,
) -> tuple[float, ...]:
    """Validate an ordered collection of unique percentile levels."""
    if not isinstance(percentiles, (list, tuple)):
        raise SimulationValidationError("Percentiles must be a list or tuple.")

    if not percentiles:
        raise SimulationValidationError("At least one percentile is required.")

    if len(percentiles) > 101:
        raise SimulationValidationError("At most 101 percentile levels are supported.")

    values = []

    for percentile in percentiles:
        if isinstance(percentile, (bool, np.bool_)):
            raise SimulationValidationError("Percentiles must be real numbers.")

        if not isinstance(
            percentile,
            (int, float, np.integer, np.floating),
        ):
            raise SimulationValidationError("Percentiles must be real numbers.")

        if not 0 <= percentile <= 100:
            raise SimulationValidationError("Percentiles must be between zero and 100.")

        values.append(float(percentile))

    if any(
        current <= previous
        for previous, current in zip(
            values[:-1],
            values[1:],
            strict=True,
        )
    ):
        raise SimulationValidationError("Percentiles must be unique and strictly increasing.")

    return tuple(values)


def calculate_wealth_percentiles(
    wealth: np.ndarray,
    config: SimulationConfig,
    percentiles=DEFAULT_PERCENTILES,
) -> pd.DataFrame:
    """Calculate cross-sectional percentile bands for every period."""
    wealth = validate_wealth_paths(
        wealth,
        config,
    )

    levels = _validate_percentiles(percentiles)

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
        ):
            values = np.percentile(
                wealth,
                levels,
                axis=0,
                method="linear",
            ).T

    except FloatingPointError as exc:
        raise SimulationCalculationError("Wealth percentile calculation failed.") from exc

    if not np.isfinite(values).all():
        raise SimulationCalculationError("Wealth percentiles contain nonfinite values.")

    return pd.DataFrame(
        values,
        index=pd.RangeIndex(
            config.horizon + 1,
            name="period",
        ),
        columns=pd.Index(
            levels,
            name="percentile",
        ),
    )


def _sample_standard_deviation(
    values: np.ndarray,
) -> float | None:
    """Calculate sample dispersion using scaled observations."""
    if len(values) < 2:
        return None

    scale = float(np.max(np.abs(values)))

    if scale == 0.0:
        return 0.0

    return float(
        np.std(
            values / scale,
            ddof=1,
        )
        * scale
    )


def analyze_simulation_statistics(
    wealth: np.ndarray,
    config: SimulationConfig,
    percentiles=DEFAULT_PERCENTILES,
) -> SimulationStatistics:
    """Calculate distributional portfolio simulation statistics."""
    wealth = validate_wealth_paths(
        wealth,
        config,
    )

    terminal = wealth[:, -1].copy()

    returns = calculate_terminal_returns(
        wealth,
        config,
    )

    count = config.num_simulations
    capital = config.initial_capital

    probability_of_loss = float(np.mean(terminal < capital))

    probability_of_profit = float(np.mean(terminal > capital))

    probability_of_break_even = float(np.mean(terminal == capital))

    probability_of_target = float(np.mean(returns >= config.target_return))

    loss_probability_error = float(
        np.sqrt(probability_of_loss * (1.0 - probability_of_loss) / count)
    )

    target_probability_error = float(
        np.sqrt(probability_of_target * (1.0 - probability_of_target) / count)
    )

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            divide="raise",
            under="ignore",
        ):
            wealth_std = _sample_standard_deviation(terminal)

            return_std = _sample_standard_deviation(returns)

            wealth_error = None if wealth_std is None else wealth_std / np.sqrt(count)

            return_error = None if return_std is None else return_std / np.sqrt(count)

            # Divide before summing to reduce overflow risk.
            mean_path = (wealth / count).sum(axis=0)

            mean_wealth = float(mean_path[-1])

            mean_return = float((returns / count).sum())

            median_wealth = float(
                np.percentile(
                    terminal,
                    50.0,
                    method="linear",
                )
            )

            median_return = float(
                np.percentile(
                    returns,
                    50.0,
                    method="linear",
                )
            )

    except FloatingPointError as exc:
        raise SimulationCalculationError("Simulation statistics calculation failed.") from exc

    # Preserve the deterministic inception value exactly.
    mean_path[0] = capital

    scalars = (
        mean_wealth,
        mean_return,
        median_wealth,
        median_return,
        wealth_std,
        return_std,
        wealth_error,
        return_error,
    )

    if any(value is not None and not np.isfinite(value) for value in scalars):
        raise SimulationCalculationError("Simulation statistics contain nonfinite values.")

    if not np.isfinite(mean_path).all():
        raise SimulationCalculationError("Mean wealth path contains nonfinite values.")

    bands = calculate_wealth_percentiles(
        wealth,
        config,
        percentiles,
    )

    terminal.setflags(write=False)
    returns.setflags(write=False)

    return SimulationStatistics(
        initial_capital=capital,
        target_return=config.target_return,
        terminal_wealth=terminal,
        terminal_returns=returns,
        mean_terminal_wealth=mean_wealth,
        median_terminal_wealth=median_wealth,
        minimum_terminal_wealth=float(terminal.min()),
        maximum_terminal_wealth=float(terminal.max()),
        mean_return=mean_return,
        median_return=median_return,
        terminal_wealth_std=wealth_std,
        terminal_return_std=return_std,
        wealth_standard_error=wealth_error,
        return_standard_error=return_error,
        probability_of_loss=probability_of_loss,
        probability_of_profit=probability_of_profit,
        probability_of_break_even=probability_of_break_even,
        probability_of_target=probability_of_target,
        loss_probability_standard_error=loss_probability_error,
        target_probability_standard_error=target_probability_error,
        wealth_percentiles=bands,
        mean_wealth_path=pd.Series(
            mean_path,
            index=pd.RangeIndex(
                config.horizon + 1,
                name="period",
            ),
            name="mean_wealth",
        ),
    )
