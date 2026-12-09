"""Probabilistic financial risk analytics for Monte Carlo simulations."""

from dataclasses import dataclass

import numpy as np

from quantscope.simulation.config import SimulationConfig
from quantscope.simulation.exceptions import (
    SimulationCalculationError,
    SimulationValidationError,
)
from quantscope.simulation.statistics import (
    calculate_terminal_returns,
    validate_wealth_paths,
)


@dataclass(frozen=True, slots=True)
class SimulationRisk:
    """Terminal loss risk and path-dependent drawdown statistics."""

    confidence_level: float
    tail_probability: float
    effective_tail_observations: float

    value_at_risk: float
    expected_shortfall: float

    monetary_value_at_risk: float
    monetary_expected_shortfall: float

    maximum_drawdowns: np.ndarray

    mean_maximum_drawdown: float
    median_maximum_drawdown: float
    worst_maximum_drawdown: float

    drawdown_at_confidence: float

    @property
    def simulation_count(self) -> int:
        """Return the number of analyzed simulation paths."""
        return len(self.maximum_drawdowns)


def _validate_terminal_returns(
    returns: np.ndarray,
) -> np.ndarray:
    """Validate a vector of simulated total returns."""
    if not isinstance(returns, np.ndarray):
        raise SimulationValidationError("Terminal returns must be a NumPy array.")

    if returns.dtype != np.float64:
        raise SimulationValidationError("Terminal returns must use float64.")

    if returns.ndim != 1 or returns.size == 0:
        raise SimulationValidationError("Terminal returns must be a nonempty vector.")

    if not np.isfinite(returns).all():
        raise SimulationValidationError("Terminal returns must be finite.")

    # Positive wealth can round to a return of exactly -1
    # when represented using finite floating-point precision.
    if (returns < -1.0).any():
        raise SimulationValidationError("Terminal returns cannot be below -100%.")

    return returns


def _validate_confidence_level(
    confidence_level: float,
) -> float:
    """Validate a financial risk confidence level."""
    if isinstance(confidence_level, (bool, np.bool_)):
        raise SimulationValidationError("Confidence level must be a real number.")

    if not isinstance(
        confidence_level,
        (int, float, np.integer, np.floating),
    ):
        raise SimulationValidationError("Confidence level must be a real number.")

    if not 0.0 < confidence_level < 1.0:
        raise SimulationValidationError("Confidence level must be strictly between zero and one.")

    return float(confidence_level)


def calculate_simulated_var(
    terminal_returns: np.ndarray,
    confidence_level: float = 0.95,
) -> float:
    """Calculate empirical terminal Value at Risk as a signed loss."""
    returns = _validate_terminal_returns(terminal_returns)

    confidence = _validate_confidence_level(confidence_level)

    losses = -returns

    return float(
        np.quantile(
            losses,
            confidence,
            method="inverted_cdf",
        )
    )


def calculate_simulated_expected_shortfall(
    terminal_returns: np.ndarray,
    confidence_level: float = 0.95,
) -> float:
    """Calculate empirical Expected Shortfall with a fractional tail."""
    returns = _validate_terminal_returns(terminal_returns)

    confidence = _validate_confidence_level(confidence_level)

    losses = np.sort(-returns)[::-1]

    tail_count = len(losses) * (1.0 - confidence)

    complete_count = min(
        int(np.floor(tail_count)),
        len(losses),
    )

    fractional_count = tail_count - complete_count

    if complete_count == 0:
        return float(losses[0])

    # Normalize before adding to avoid overflow in the tail sum.
    with np.errstate(
        over="raise",
        invalid="raise",
        divide="raise",
        under="ignore",
    ):
        try:
            expected_shortfall = float((losses[:complete_count] / tail_count).sum())

            if fractional_count > 0.0 and complete_count < len(losses):
                expected_shortfall += float(losses[complete_count]) * (
                    fractional_count / tail_count
                )

        except FloatingPointError as exc:
            raise SimulationCalculationError("Expected Shortfall calculation failed.") from exc

    if not np.isfinite(expected_shortfall):
        raise SimulationCalculationError("Expected Shortfall is nonfinite.")

    return expected_shortfall


def calculate_simulated_maximum_drawdowns(
    wealth: np.ndarray,
    config: SimulationConfig,
) -> np.ndarray:
    """Calculate the signed maximum drawdown of each wealth path."""
    wealth = validate_wealth_paths(
        wealth,
        config,
    )

    drawdowns = np.maximum.accumulate(
        wealth,
        axis=1,
    )

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            divide="raise",
            under="ignore",
        ):
            np.divide(
                wealth,
                drawdowns,
                out=drawdowns,
            )

            drawdowns -= 1.0

    except FloatingPointError as exc:
        raise SimulationCalculationError("Simulated drawdown calculation failed.") from exc

    maximum_drawdowns = drawdowns.min(axis=1)

    if (
        not np.isfinite(maximum_drawdowns).all()
        or (maximum_drawdowns > 0.0).any()
        or (maximum_drawdowns < -1.0).any()
    ):
        raise SimulationCalculationError("Calculated maximum drawdowns are invalid.")

    return maximum_drawdowns


def analyze_simulation_risk(
    wealth: np.ndarray,
    config: SimulationConfig,
) -> SimulationRisk:
    """Calculate terminal loss risk and maximum drawdown risk."""
    wealth = validate_wealth_paths(
        wealth,
        config,
    )

    returns = calculate_terminal_returns(
        wealth,
        config,
    )

    confidence = config.confidence_level

    value_at_risk = calculate_simulated_var(
        returns,
        confidence,
    )

    expected_shortfall = calculate_simulated_expected_shortfall(
        returns,
        confidence,
    )

    maximum_drawdowns = calculate_simulated_maximum_drawdowns(
        wealth,
        config,
    )

    monetary_var = value_at_risk * config.initial_capital

    monetary_es = expected_shortfall * config.initial_capital

    if not np.isfinite([monetary_var, monetary_es]).all():
        raise SimulationCalculationError("Monetary risk calculation overflowed.")

    drawdown_at_confidence = float(
        np.quantile(
            -maximum_drawdowns,
            confidence,
            method="inverted_cdf",
        )
    )

    maximum_drawdowns.setflags(write=False)

    return SimulationRisk(
        confidence_level=confidence,
        tail_probability=1.0 - confidence,
        effective_tail_observations=(config.num_simulations * (1.0 - confidence)),
        value_at_risk=value_at_risk,
        expected_shortfall=expected_shortfall,
        monetary_value_at_risk=monetary_var,
        monetary_expected_shortfall=monetary_es,
        maximum_drawdowns=maximum_drawdowns,
        mean_maximum_drawdown=float(maximum_drawdowns.mean()),
        median_maximum_drawdown=float(np.median(maximum_drawdowns)),
        worst_maximum_drawdown=float(maximum_drawdowns.min()),
        drawdown_at_confidence=drawdown_at_confidence,
    )
