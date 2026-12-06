"""Efficient frontier generation for constrained portfolios."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantscope.portfolio.constraints import PortfolioConstraints
from quantscope.portfolio.exceptions import (
    PortfolioOptimizationError,
    PortfolioValidationError,
)
from quantscope.portfolio.expected_returns import validate_expected_returns
from quantscope.portfolio.optimization import (
    RETURN_TOLERANCE,
    PortfolioOptimizationResult,
    calculate_feasible_return_range,
    optimize_minimum_variance,
    optimize_target_return,
    validate_covariance_matrix,
)
from quantscope.portfolio.validation import validate_real_number

DEFAULT_FRONTIER_POINTS = 50
MAX_FRONTIER_POINTS = 500


@dataclass(frozen=True, slots=True)
class EfficientFrontierResult:
    """Collection of optimized frontier portfolios."""

    points: pd.DataFrame
    weights: pd.DataFrame
    portfolios: tuple[PortfolioOptimizationResult, ...]

    minimum_variance: PortfolioOptimizationResult

    minimum_feasible_return: float
    maximum_feasible_return: float

    efficient_only: bool
    requested_points: int
    annual_risk_free_rate: float

    @property
    def point_count(self) -> int:
        """Return the number of generated frontier points."""
        return len(self.points)

    @property
    def asset_count(self) -> int:
        """Return the number of portfolio assets."""
        return len(self.weights.columns)


def generate_efficient_frontier(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    constraints: PortfolioConstraints | None = None,
    annual_risk_free_rate: float = 0.0,
    num_points: int = DEFAULT_FRONTIER_POINTS,
    efficient_only: bool = True,
) -> EfficientFrontierResult:
    """Generate minimum-variance portfolios across feasible return targets."""
    if (
        isinstance(num_points, bool)
        or not isinstance(num_points, int)
        or not 2 <= num_points <= MAX_FRONTIER_POINTS
    ):
        raise PortfolioValidationError("Frontier point count must be an integer between 2 and 500.")

    if not isinstance(efficient_only, bool):
        raise PortfolioValidationError("Efficient-only selection must be a boolean.")

    estimates = validate_expected_returns(expected_returns)

    aligned_covariance = validate_covariance_matrix(
        covariance,
        assets=estimates.index.tolist(),
    )

    if constraints is None:
        constraints = PortfolioConstraints()

    if not isinstance(constraints, PortfolioConstraints):
        raise PortfolioValidationError("Invalid portfolio constraints.")

    constraints.validate_feasibility(len(estimates))

    risk_free_rate = validate_real_number(
        annual_risk_free_rate,
        "Annual risk-free rate",
    )

    if risk_free_rate <= -1.0:
        raise PortfolioValidationError("Annual risk-free rate must be greater than negative one.")

    minimum_variance = optimize_minimum_variance(
        estimates,
        aligned_covariance,
        constraints,
        risk_free_rate,
    )

    minimum_feasible, maximum_feasible = calculate_feasible_return_range(
        estimates,
        constraints,
    )

    lower_return = minimum_variance.expected_return if efficient_only else minimum_feasible

    if lower_return > maximum_feasible + RETURN_TOLERANCE:
        raise PortfolioOptimizationError("Frontier return boundaries are inconsistent.")

    lower_return = min(lower_return, maximum_feasible)

    if np.isclose(
        lower_return,
        maximum_feasible,
        atol=RETURN_TOLERANCE,
        rtol=0.0,
    ):
        targets = np.array([lower_return])

    else:
        targets = np.linspace(
            lower_return,
            maximum_feasible,
            num_points,
        )

    portfolios = []

    for target in targets:
        target = float(target)

        if (
            efficient_only
            and not portfolios
            and np.isclose(
                target,
                minimum_variance.expected_return,
                atol=RETURN_TOLERANCE,
                rtol=0.0,
            )
        ):
            result = minimum_variance

        else:
            result = optimize_target_return(
                estimates,
                aligned_covariance,
                target_return=target,
                constraints=constraints,
                annual_risk_free_rate=risk_free_rate,
            )

        portfolios.append(result)

    point_index = pd.RangeIndex(
        len(portfolios),
        name="frontier_point",
    )

    points = pd.DataFrame(
        {
            "target_return": targets,
            "expected_return": [result.expected_return for result in portfolios],
            "variance": [result.variance for result in portfolios],
            "volatility": [result.volatility for result in portfolios],
            "sharpe_ratio": [
                result.sharpe_ratio if result.sharpe_ratio is not None else np.nan
                for result in portfolios
            ],
            "iterations": [result.iterations for result in portfolios],
        },
        index=point_index,
    )

    weights = pd.DataFrame(
        [result.weights.reindex(estimates.index).to_numpy() for result in portfolios],
        index=point_index,
        columns=estimates.index,
        dtype="float64",
    )

    if not np.allclose(
        points["target_return"],
        points["expected_return"],
        atol=RETURN_TOLERANCE,
        rtol=0.0,
    ):
        raise PortfolioOptimizationError("One or more frontier targets were not achieved.")

    if not np.allclose(
        weights.sum(axis=1),
        1.0,
        atol=1e-10,
        rtol=0.0,
    ):
        raise PortfolioOptimizationError("Frontier contains invalid allocation totals.")

    required_metrics = points[
        [
            "target_return",
            "expected_return",
            "variance",
            "volatility",
        ]
    ]

    if not np.isfinite(required_metrics.to_numpy()).all():
        raise PortfolioOptimizationError("Frontier contains non-finite financial metrics.")

    if efficient_only:
        risk_differences = np.diff(points["variance"].to_numpy())

        risk_scale = max(
            float(points["variance"].abs().max()),
            np.finfo(float).tiny,
        )

        if (risk_differences < -1e-7 * risk_scale).any():
            raise PortfolioOptimizationError("Efficient frontier variance is not monotonic.")

    return EfficientFrontierResult(
        points=points,
        weights=weights,
        portfolios=tuple(portfolios),
        minimum_variance=minimum_variance,
        minimum_feasible_return=minimum_feasible,
        maximum_feasible_return=maximum_feasible,
        efficient_only=efficient_only,
        requested_points=num_points,
        annual_risk_free_rate=risk_free_rate,
    )
