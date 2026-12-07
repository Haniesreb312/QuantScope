"""Constrained mean-variance portfolio optimization."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from quantscope.portfolio.constraints import PortfolioConstraints
from quantscope.portfolio.exceptions import (
    PortfolioConstraintError,
    PortfolioOptimizationError,
    PortfolioValidationError,
)
from quantscope.portfolio.expected_returns import validate_expected_returns
from quantscope.portfolio.validation import (
    validate_assets,
    validate_real_number,
)

OptimizationMethod = Literal[
    "minimum_variance",
    "maximum_sharpe",
    "target_return",
]

SOLVER_TOLERANCE = 1e-10
RETURN_TOLERANCE = 1e-8


@dataclass(frozen=True, slots=True)
class PortfolioOptimizationResult:
    """Validated result of portfolio optimization."""

    method: OptimizationMethod
    weights: pd.Series
    expected_return: float
    variance: float
    volatility: float
    sharpe_ratio: float | None
    annual_risk_free_rate: float
    iterations: int
    target_return: float | None = None

    @property
    def asset_count(self) -> int:
        """Return the number of portfolio assets."""
        return len(self.weights)


def validate_covariance_matrix(
    covariance: pd.DataFrame,
    assets: list[str] | None = None,
) -> pd.DataFrame:
    """Validate and align an annualized covariance matrix."""
    if not isinstance(covariance, pd.DataFrame):
        raise PortfolioValidationError("Covariance must be a pandas DataFrame.")

    row_assets = validate_assets(covariance.index.tolist())
    column_assets = validate_assets(covariance.columns.tolist())

    if set(row_assets) != set(column_assets):
        raise PortfolioValidationError("Covariance row and column labels must match.")

    requested = column_assets if assets is None else validate_assets(assets)

    if set(requested) != set(column_assets):
        raise PortfolioValidationError("Covariance labels must match the requested assets.")

    for dtype in covariance.dtypes:
        if (
            not pd.api.types.is_numeric_dtype(dtype)
            or pd.api.types.is_bool_dtype(dtype)
            or pd.api.types.is_complex_dtype(dtype)
        ):
            raise PortfolioValidationError("Covariance must contain real numeric values.")

    if covariance.isna().any().any():
        raise PortfolioValidationError("Covariance cannot contain missing values.")

    aligned = covariance.loc[requested, requested].astype("float64").copy()
    values = aligned.to_numpy()

    if not np.isfinite(values).all():
        raise PortfolioValidationError("Covariance must contain finite values.")

    scale = max(
        float(np.abs(values).max()),
        np.finfo(float).tiny,
    )

    normalized = values / scale

    if not np.allclose(
        normalized,
        normalized.T,
        rtol=1e-10,
        atol=1e-10,
    ):
        raise PortfolioValidationError("Covariance matrix must be symmetric.")

    symmetric = normalized / 2.0 + normalized.T / 2.0

    try:
        eigenvalues = np.linalg.eigvalsh(symmetric)
    except np.linalg.LinAlgError as exc:
        raise PortfolioOptimizationError("Covariance eigenvalue calculation failed.") from exc

    if not np.isfinite(eigenvalues).all():
        raise PortfolioOptimizationError("Covariance eigenvalues are not finite.")

    if eigenvalues.min() < -1e-10:
        raise PortfolioValidationError("Covariance matrix must be positive semidefinite.")

    return pd.DataFrame(
        symmetric * scale,
        index=requested,
        columns=requested,
        dtype="float64",
    )


def _prepare_inputs(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    constraints: PortfolioConstraints | None,
    annual_risk_free_rate: float,
) -> tuple[pd.Series, np.ndarray, PortfolioConstraints, float]:
    """Prepare consistent numerical optimization inputs."""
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

    return (
        estimates,
        aligned_covariance.to_numpy(),
        constraints,
        risk_free_rate,
    )


def _extreme_return_weights(
    estimates: np.ndarray,
    constraints: PortfolioConstraints,
    maximize: bool,
) -> np.ndarray:
    """Construct an allocation with an extreme feasible return."""
    count = len(estimates)

    constraints.validate_feasibility(count)

    weights = np.full(
        count,
        constraints.min_weight,
        dtype="float64",
    )

    remaining = 1.0 - float(weights.sum())

    order = np.argsort(estimates, kind="stable")

    if maximize:
        order = order[::-1]

    capacity = constraints.max_weight - constraints.min_weight

    for index in order:
        additional = min(
            capacity,
            max(remaining, 0.0),
        )

        weights[index] += additional
        remaining -= additional

    if abs(remaining) > SOLVER_TOLERANCE:
        raise PortfolioConstraintError("Cannot construct a fully invested feasible allocation.")

    return weights


def calculate_feasible_return_range(
    expected_returns: pd.Series,
    constraints: PortfolioConstraints | None = None,
) -> tuple[float, float]:
    """Calculate minimum and maximum feasible expected returns."""
    estimates = validate_expected_returns(expected_returns)

    if constraints is None:
        constraints = PortfolioConstraints()

    if not isinstance(constraints, PortfolioConstraints):
        raise PortfolioValidationError("Invalid portfolio constraints.")

    values = estimates.to_numpy()

    minimum_weights = _extreme_return_weights(
        values,
        constraints,
        maximize=False,
    )

    maximum_weights = _extreme_return_weights(
        values,
        constraints,
        maximize=True,
    )

    minimum_return = float(minimum_weights @ values)
    maximum_return = float(maximum_weights @ values)

    if not np.isfinite([minimum_return, maximum_return]).all():
        raise PortfolioOptimizationError("Feasible expected returns are not finite.")

    return minimum_return, maximum_return


def _build_result(
    method: OptimizationMethod,
    raw_weights: np.ndarray,
    estimates: pd.Series,
    covariance: np.ndarray,
    constraints: PortfolioConstraints,
    risk_free_rate: float,
    iterations: int,
    target_return: float | None = None,
) -> PortfolioOptimizationResult:
    """Independently verify and summarize optimizer output."""
    values = np.asarray(raw_weights, dtype="float64")

    if values.shape != (len(estimates),):
        raise PortfolioOptimizationError("Optimizer returned an invalid allocation shape.")

    if not np.isfinite(values).all():
        raise PortfolioOptimizationError("Optimizer returned non-finite weights.")

    if (values < -SOLVER_TOLERANCE).any() or (values > 1.0 + SOLVER_TOLERANCE).any():
        raise PortfolioOptimizationError("Optimizer violated long-only allocation boundaries.")

    # Remove tiny numerical boundary errors only.
    values = np.clip(values, 0.0, 1.0)

    weights = pd.Series(
        values,
        index=estimates.index,
        dtype="float64",
        name="weight",
    )

    try:
        weights = constraints.validate(weights)
    except PortfolioValidationError as exc:
        raise PortfolioOptimizationError("Optimizer returned an infeasible portfolio.") from exc

    values = weights.to_numpy()

    with np.errstate(over="ignore", invalid="ignore"):
        expected_return = float(values @ estimates.to_numpy())
        variance = float(values @ covariance @ values)

    if not np.isfinite([expected_return, variance]).all():
        raise PortfolioOptimizationError("Optimized portfolio metrics are not finite.")

    covariance_scale = max(
        float(np.abs(covariance).max()),
        np.finfo(float).tiny,
    )

    if variance < -1e-10 * covariance_scale:
        raise PortfolioOptimizationError("Optimized portfolio variance is negative.")

    variance = max(variance, 0.0)
    volatility = float(np.sqrt(variance))

    sharpe_ratio = None

    if volatility > 0.0:
        sharpe_ratio = (expected_return - risk_free_rate) / volatility

        if not np.isfinite(sharpe_ratio):
            raise PortfolioOptimizationError("Optimized Sharpe ratio is not finite.")

    if target_return is not None and not np.isclose(
        expected_return,
        target_return,
        rtol=0.0,
        atol=RETURN_TOLERANCE,
    ):
        raise PortfolioOptimizationError("Optimizer did not achieve the target return.")

    return PortfolioOptimizationResult(
        method=method,
        weights=weights,
        expected_return=expected_return,
        variance=variance,
        volatility=volatility,
        sharpe_ratio=sharpe_ratio,
        annual_risk_free_rate=risk_free_rate,
        iterations=iterations,
        target_return=target_return,
    )


def optimize_minimum_variance(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    constraints: PortfolioConstraints | None = None,
    annual_risk_free_rate: float = 0.0,
) -> PortfolioOptimizationResult:
    """Find the fully invested minimum-variance portfolio."""
    estimates, matrix, constraints, risk_free_rate = _prepare_inputs(
        expected_returns,
        covariance,
        constraints,
        annual_risk_free_rate,
    )

    count = len(estimates)

    initial = np.full(count, 1.0 / count)

    if (
        count == 1
        or np.isclose(
            constraints.min_weight * count,
            1.0,
            atol=SOLVER_TOLERANCE,
            rtol=0.0,
        )
        or np.isclose(
            constraints.max_weight * count,
            1.0,
            atol=SOLVER_TOLERANCE,
            rtol=0.0,
        )
    ):
        return _build_result(
            "minimum_variance",
            initial,
            estimates,
            matrix,
            constraints,
            risk_free_rate,
            0,
        )

    scale = max(
        float(np.abs(matrix).max()),
        np.finfo(float).tiny,
    )

    scaled_matrix = matrix / scale

    result = minimize(
        fun=lambda w: float(w @ scaled_matrix @ w),
        x0=initial,
        jac=lambda w: 2.0 * scaled_matrix @ w,
        method="SLSQP",
        bounds=constraints.bounds(count),
        constraints=[
            {
                "type": "eq",
                "fun": lambda w: np.sum(w) - 1.0,
                "jac": lambda w: np.ones_like(w),
            }
        ],
        options={
            "ftol": SOLVER_TOLERANCE,
            "maxiter": 1000,
        },
    )

    if not result.success:
        raise PortfolioOptimizationError("Minimum-variance optimization did not converge.")

    return _build_result(
        "minimum_variance",
        result.x,
        estimates,
        matrix,
        constraints,
        risk_free_rate,
        int(result.nit),
    )


def optimize_target_return(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    target_return: float,
    constraints: PortfolioConstraints | None = None,
    annual_risk_free_rate: float = 0.0,
) -> PortfolioOptimizationResult:
    """Minimize variance at a specified expected return."""
    estimates, matrix, constraints, risk_free_rate = _prepare_inputs(
        expected_returns,
        covariance,
        constraints,
        annual_risk_free_rate,
    )

    target = validate_real_number(
        target_return,
        "Target return",
    )

    values = estimates.to_numpy()
    count = len(values)

    minimum_weights = _extreme_return_weights(
        values,
        constraints,
        maximize=False,
    )

    maximum_weights = _extreme_return_weights(
        values,
        constraints,
        maximize=True,
    )

    minimum_return = float(minimum_weights @ values)
    maximum_return = float(maximum_weights @ values)

    if target < minimum_return - RETURN_TOLERANCE or target > maximum_return + RETURN_TOLERANCE:
        raise PortfolioConstraintError("Target return is outside the feasible return range.")

    if np.isclose(
        minimum_return,
        maximum_return,
        rtol=0.0,
        atol=SOLVER_TOLERANCE,
    ):
        minimum = optimize_minimum_variance(
            estimates,
            covariance,
            constraints,
            risk_free_rate,
        )

        return _build_result(
            "target_return",
            minimum.weights.to_numpy(),
            estimates,
            matrix,
            constraints,
            risk_free_rate,
            minimum.iterations,
            target,
        )

    effective_target = float(np.clip(target, minimum_return, maximum_return))

    fraction = (effective_target - minimum_return) / (maximum_return - minimum_return)

    initial = (1.0 - fraction) * minimum_weights + fraction * maximum_weights

    scale = max(
        float(np.abs(matrix).max()),
        np.finfo(float).tiny,
    )

    scaled_matrix = matrix / scale

    return_scale = max(
        float(np.abs(values).max()),
        np.finfo(float).tiny,
    )

    scaled_returns = values / return_scale
    scaled_target = effective_target / return_scale

    result = minimize(
        fun=lambda w: float(w @ scaled_matrix @ w),
        x0=initial,
        jac=lambda w: 2.0 * scaled_matrix @ w,
        method="SLSQP",
        bounds=constraints.bounds(count),
        constraints=[
            {
                "type": "eq",
                "fun": lambda w: np.sum(w) - 1.0,
                "jac": lambda w: np.ones_like(w),
            },
            {
                "type": "eq",
                "fun": lambda w: w @ scaled_returns - scaled_target,
                "jac": lambda w: scaled_returns,
            },
        ],
        options={
            "ftol": SOLVER_TOLERANCE,
            "maxiter": 1000,
        },
    )

    if not result.success:
        raise PortfolioOptimizationError("Target-return optimization did not converge.")

    return _build_result(
        "target_return",
        result.x,
        estimates,
        matrix,
        constraints,
        risk_free_rate,
        int(result.nit),
        target,
    )


def optimize_maximum_sharpe(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    constraints: PortfolioConstraints | None = None,
    annual_risk_free_rate: float = 0.0,
) -> PortfolioOptimizationResult:
    """Maximize positive expected excess return per unit of risk."""
    estimates, matrix, constraints, risk_free_rate = _prepare_inputs(
        expected_returns,
        covariance,
        constraints,
        annual_risk_free_rate,
    )

    count = len(estimates)
    values = estimates.to_numpy()
    excess = values - risk_free_rate

    if not np.isfinite(excess).all():
        raise PortfolioOptimizationError("Expected excess returns are not finite.")

    maximum_weights = _extreme_return_weights(
        values,
        constraints,
        maximize=True,
    )

    maximum_excess = float(maximum_weights @ excess)

    if maximum_excess <= 0.0:
        raise PortfolioOptimizationError(
            "No feasible portfolio has positive expected excess return."
        )

    scale = max(
        float(np.abs(matrix).max()),
        np.finfo(float).tiny,
    )

    scaled_matrix = matrix / scale

    eigenvalues = np.linalg.eigvalsh(scaled_matrix)

    if eigenvalues.min() <= 1e-12:
        raise PortfolioOptimizationError(
            "Maximum-Sharpe optimization requires a well-conditioned "
            "positive definite covariance matrix."
        )

    equal_weights = np.full(count, 1.0 / count)

    if (
        count == 1
        or np.isclose(
            count * constraints.min_weight,
            1.0,
            atol=SOLVER_TOLERANCE,
            rtol=0.0,
        )
        or np.isclose(
            count * constraints.max_weight,
            1.0,
            atol=SOLVER_TOLERANCE,
            rtol=0.0,
        )
    ):
        return _build_result(
            "maximum_sharpe",
            equal_weights,
            estimates,
            matrix,
            constraints,
            risk_free_rate,
            0,
        )

    excess_scale = float(np.abs(excess).max())
    scaled_excess = excess / excess_scale

    # Transform w into y = w / (scaled_excess @ w).
    # Then minimize y.T @ covariance @ y subject to:
    # scaled_excess @ y = 1 and transformed allocation bounds.
    initial_excess = float(maximum_weights @ scaled_excess)
    initial = maximum_weights / initial_excess

    identity = np.eye(count)
    ones = np.ones((count, count))

    lower_matrix = identity - constraints.min_weight * ones

    upper_matrix = constraints.max_weight * ones - identity

    result = minimize(
        fun=lambda y: float(y @ scaled_matrix @ y),
        x0=initial,
        jac=lambda y: 2.0 * scaled_matrix @ y,
        method="SLSQP",
        bounds=[(0.0, None)] * count,
        constraints=[
            {
                "type": "eq",
                "fun": lambda y: y @ scaled_excess - 1.0,
                "jac": lambda y: scaled_excess,
            },
            {
                "type": "ineq",
                "fun": lambda y: lower_matrix @ y,
                "jac": lambda y: lower_matrix,
            },
            {
                "type": "ineq",
                "fun": lambda y: upper_matrix @ y,
                "jac": lambda y: upper_matrix,
            },
        ],
        options={
            "ftol": SOLVER_TOLERANCE,
            "maxiter": 1000,
        },
    )

    if not result.success:
        raise PortfolioOptimizationError("Maximum-Sharpe optimization did not converge.")

    transformed = np.asarray(result.x, dtype="float64")
    total = float(transformed.sum())

    if not np.isfinite(total) or total <= 0.0:
        raise PortfolioOptimizationError("Maximum-Sharpe transformation produced invalid weights.")

    if not np.isclose(
        transformed @ scaled_excess,
        1.0,
        atol=RETURN_TOLERANCE,
        rtol=0.0,
    ):
        raise PortfolioOptimizationError("Maximum-Sharpe equality constraint was violated.")

    optimized = _build_result(
        "maximum_sharpe",
        transformed / total,
        estimates,
        matrix,
        constraints,
        risk_free_rate,
        int(result.nit),
    )

    if optimized.sharpe_ratio is None or optimized.sharpe_ratio <= 0.0:
        raise PortfolioOptimizationError("Maximum-Sharpe optimization returned an invalid ratio.")

    return optimized
