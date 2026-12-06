"""Input validation for quantitative financial analytics."""

import numpy as np
import pandas as pd

from quantscope.analytics.exceptions import (
    AnalyticsValidationError,
    InsufficientDataError,
)

FinancialData = pd.Series | pd.DataFrame


def validate_financial_data(
    data: FinancialData,
    min_observations: int = 1,
) -> None:
    """Validate a numeric financial time series or matrix."""
    if not isinstance(data, (pd.Series, pd.DataFrame)):
        raise AnalyticsValidationError("Financial data must be a pandas Series or DataFrame.")

    if (
        isinstance(min_observations, bool)
        or not isinstance(min_observations, int)
        or min_observations < 1
    ):
        raise AnalyticsValidationError("Minimum observations must be a positive integer.")

    if data.empty:
        raise InsufficientDataError("Financial data is empty.")

    if len(data) < min_observations:
        raise InsufficientDataError(f"At least {min_observations} observations are required.")

    if data.index.has_duplicates:
        raise AnalyticsValidationError("Financial data contains duplicate index values.")

    if data.index.hasnans:
        raise AnalyticsValidationError("Financial data contains missing index values.")

    if not data.index.is_monotonic_increasing:
        raise AnalyticsValidationError("Financial observations must be chronologically ordered.")

    if isinstance(data, pd.DataFrame):
        if data.columns.has_duplicates:
            raise AnalyticsValidationError("Financial data contains duplicate column names.")

        dtypes = data.dtypes
    else:
        dtypes = [data.dtype]

    for dtype in dtypes:
        if (
            not pd.api.types.is_numeric_dtype(dtype)
            or pd.api.types.is_bool_dtype(dtype)
            or pd.api.types.is_complex_dtype(dtype)
        ):
            raise AnalyticsValidationError(
                "Financial observations must contain real numeric values."
            )

    if data.isna().to_numpy().any():
        raise AnalyticsValidationError("Financial data contains missing observations.")

    values = data.to_numpy(dtype=np.float64)

    if not np.isfinite(values).all():
        raise AnalyticsValidationError("Financial data contains non-finite observations.")


def validate_prices(
    prices: FinancialData,
    min_observations: int = 2,
) -> None:
    """Validate strictly positive financial prices."""
    validate_financial_data(
        prices,
        min_observations=min_observations,
    )

    values = prices.to_numpy(dtype=np.float64)

    if (values <= 0).any():
        raise AnalyticsValidationError("Financial prices must be strictly positive.")


def validate_returns(
    returns: FinancialData,
    min_observations: int = 1,
) -> None:
    """Validate simple returns for a positive-price financial process."""
    validate_financial_data(
        returns,
        min_observations=min_observations,
    )

    values = returns.to_numpy(dtype=np.float64)

    if (values <= -1).any():
        raise AnalyticsValidationError("Simple returns must be greater than -100%.")


def validate_periods_per_year(
    periods_per_year: int,
) -> None:
    """Validate the annualization frequency."""
    if (
        isinstance(periods_per_year, bool)
        or not isinstance(periods_per_year, int)
        or periods_per_year <= 0
    ):
        raise AnalyticsValidationError("Periods per year must be a positive integer.")


def validate_confidence_level(
    confidence_level: float,
) -> None:
    """Validate a statistical confidence level."""
    if (
        isinstance(confidence_level, bool)
        or not isinstance(
            confidence_level,
            (int, float, np.integer, np.floating),
        )
        or not np.isfinite(confidence_level)
        or not 0 < confidence_level < 1
    ):
        raise AnalyticsValidationError("Confidence level must be strictly between zero and one.")
