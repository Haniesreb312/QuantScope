"""Financial dependence and portfolio covariance calculations."""

from typing import Literal

import numpy as np
import pandas as pd

from quantscope.analytics.exceptions import (
    AnalyticsCalculationError,
    AnalyticsValidationError,
    InsufficientDataError,
)
from quantscope.analytics.performance import DEFAULT_PERIODS_PER_YEAR
from quantscope.analytics.validation import (
    validate_periods_per_year,
    validate_returns,
)

CorrelationMethod = Literal["pearson", "spearman"]


def _validate_return_matrix(
    returns: pd.DataFrame,
) -> None:
    """Validate a matrix of aligned financial returns."""
    if not isinstance(returns, pd.DataFrame):
        raise AnalyticsValidationError("Asset returns must be provided as a DataFrame.")

    validate_returns(returns, min_observations=2)


def _validate_finite_matrix(
    matrix: pd.DataFrame,
) -> None:
    """Reject non-finite matrix results."""
    if not np.isfinite(matrix.to_numpy()).all():
        raise AnalyticsCalculationError("Matrix calculation produced non-finite values.")


def calculate_covariance_matrix(
    returns: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate the sample covariance matrix of asset returns."""
    _validate_return_matrix(returns)

    numeric_returns = returns.astype("float64")

    with np.errstate(over="ignore", invalid="ignore"):
        covariance = numeric_returns.cov(ddof=1)

    _validate_finite_matrix(covariance)

    return covariance


def calculate_annualized_covariance_matrix(
    returns: pd.DataFrame,
    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
) -> pd.DataFrame:
    """Annualize the covariance matrix."""
    validate_periods_per_year(periods_per_year)

    covariance = calculate_covariance_matrix(returns)

    with np.errstate(over="ignore", invalid="ignore"):
        annualized = covariance * periods_per_year

    _validate_finite_matrix(annualized)

    return annualized


def calculate_correlation_matrix(
    returns: pd.DataFrame,
    method: CorrelationMethod = "pearson",
) -> pd.DataFrame:
    """Calculate Pearson or Spearman asset correlations."""
    _validate_return_matrix(returns)

    if method not in {"pearson", "spearman"}:
        raise AnalyticsValidationError(f"Unsupported correlation method: {method}.")

    numeric_returns = returns.astype("float64")

    if (numeric_returns.nunique() < 2).any():
        raise AnalyticsCalculationError("Correlation is undefined for constant return series.")

    correlation = numeric_returns.corr(method=method)

    _validate_finite_matrix(correlation)

    return correlation


def calculate_rolling_correlation(
    first_returns: pd.Series,
    second_returns: pd.Series,
    window: int = 30,
) -> pd.Series:
    """Calculate rolling Pearson correlations between two assets.

    Initial incomplete windows are represented by NaN.
    Windows containing constant returns may also be undefined.
    """
    if not isinstance(first_returns, pd.Series) or not isinstance(second_returns, pd.Series):
        raise AnalyticsValidationError("Rolling correlation requires two pandas Series.")

    validate_returns(first_returns, min_observations=2)
    validate_returns(second_returns, min_observations=2)

    if not first_returns.index.equals(second_returns.index):
        raise AnalyticsValidationError("Return series must have identical observation indices.")

    if isinstance(window, bool) or not isinstance(window, int) or window < 2:
        raise AnalyticsValidationError("Rolling window must be an integer of at least two.")

    if window > len(first_returns):
        raise InsufficientDataError("Rolling window exceeds the available observations.")

    first = first_returns.astype("float64")
    second = second_returns.astype("float64")

    correlation = first.rolling(
        window=window,
        min_periods=window,
    ).corr(second)

    first_constant = first.rolling(window).min().eq(first.rolling(window).max())
    second_constant = second.rolling(window).min().eq(second.rolling(window).max())

    correlation = correlation.mask(first_constant | second_constant)

    if np.isinf(correlation.to_numpy()).any():
        raise AnalyticsCalculationError("Rolling correlation produced infinite values.")

    return correlation.clip(lower=-1.0, upper=1.0)


def calculate_portfolio_variance(
    weights: pd.Series,
    covariance: pd.DataFrame,
) -> float:
    """Calculate portfolio variance using labeled asset weights.

    Weights must sum to one. Negative weights are supported
    for future short-selling and leveraged portfolio research.
    """
    if not isinstance(weights, pd.Series):
        raise AnalyticsValidationError("Portfolio weights must be a pandas Series.")

    if not isinstance(covariance, pd.DataFrame):
        raise AnalyticsValidationError("Covariance must be a pandas DataFrame.")

    if weights.empty or covariance.empty:
        raise InsufficientDataError("Portfolio weights and covariance must not be empty.")

    if weights.index.has_duplicates:
        raise AnalyticsValidationError("Portfolio weights contain duplicate asset labels.")

    if covariance.index.has_duplicates or covariance.columns.has_duplicates:
        raise AnalyticsValidationError("Covariance contains duplicate asset labels.")

    if weights.index.hasnans or covariance.index.hasnans or covariance.columns.hasnans:
        raise AnalyticsValidationError("Asset labels must not be missing.")

    if not covariance.index.equals(covariance.columns):
        raise AnalyticsValidationError("Covariance row and column labels must match.")

    if set(weights.index) != set(covariance.columns):
        raise AnalyticsValidationError("Portfolio assets must match covariance assets.")

    for dtype in [weights.dtype, *covariance.dtypes]:
        if (
            not pd.api.types.is_numeric_dtype(dtype)
            or pd.api.types.is_bool_dtype(dtype)
            or pd.api.types.is_complex_dtype(dtype)
        ):
            raise AnalyticsValidationError(
                "Weights and covariance must contain real numeric values."
            )

    if weights.isna().any() or covariance.isna().to_numpy().any():
        raise AnalyticsValidationError("Weights and covariance must not contain missing values.")

    weight_values = weights.reindex(covariance.columns).to_numpy(dtype=np.float64)

    covariance_values = covariance.to_numpy(dtype=np.float64)

    if not np.isfinite(weight_values).all():
        raise AnalyticsValidationError("Portfolio weights must be finite.")

    if not np.isfinite(covariance_values).all():
        raise AnalyticsValidationError("Covariance values must be finite.")

    if not np.isclose(
        weight_values.sum(),
        1.0,
        atol=1e-10,
        rtol=0.0,
    ):
        raise AnalyticsValidationError("Portfolio weights must sum to one.")

    scale = max(
        float(np.abs(covariance_values).max()),
        np.finfo(np.float64).tiny,
    )

    tolerance = 1e-10 * scale

    if not np.allclose(
        covariance_values,
        covariance_values.T,
        rtol=1e-10,
        atol=tolerance,
    ):
        raise AnalyticsValidationError("Covariance matrix must be symmetric.")

    symmetric_covariance = covariance_values / 2.0 + covariance_values.T / 2.0

    try:
        eigenvalues = np.linalg.eigvalsh(symmetric_covariance)
    except np.linalg.LinAlgError:
        raise AnalyticsCalculationError("Covariance eigenvalue calculation failed.") from None

    if not np.isfinite(eigenvalues).all():
        raise AnalyticsCalculationError("Covariance eigenvalues must be finite.")

    if eigenvalues.min() < -tolerance:
        raise AnalyticsValidationError("Covariance matrix must be positive semidefinite.")

    with np.errstate(over="ignore", invalid="ignore"):
        variance = float(weight_values @ symmetric_covariance @ weight_values)

    if not np.isfinite(variance):
        raise AnalyticsCalculationError("Portfolio variance produced a non-finite value.")

    if variance < 0:
        rounding_tolerance = tolerance * float(weight_values @ weight_values)

        if variance < -rounding_tolerance:
            raise AnalyticsCalculationError("Portfolio variance cannot be negative.")

    return max(variance, 0.0)


def calculate_portfolio_volatility(
    weights: pd.Series,
    covariance: pd.DataFrame,
) -> float:
    """Calculate portfolio volatility from a covariance matrix."""
    variance = calculate_portfolio_variance(
        weights,
        covariance,
    )

    return float(np.sqrt(variance))
