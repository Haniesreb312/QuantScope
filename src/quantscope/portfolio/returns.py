"""Historical portfolio return and wealth calculations."""

import numpy as np
import pandas as pd

from quantscope.analytics.exceptions import AnalyticsError
from quantscope.analytics.validation import (
    validate_prices,
    validate_returns,
)
from quantscope.portfolio.exceptions import (
    PortfolioCalculationError,
    PortfolioValidationError,
)
from quantscope.portfolio.validation import (
    validate_assets,
    validate_portfolio_returns,
    validate_real_number,
    validate_weights,
)


def calculate_portfolio_returns(
    returns: pd.DataFrame,
    weights: pd.Series,
) -> pd.Series:
    """Calculate constant-weight portfolio simple returns."""
    validated = validate_portfolio_returns(
        returns,
        min_observations=1,
    )

    aligned_weights = validate_weights(
        weights,
        assets=validated.columns.tolist(),
    )

    with np.errstate(over="ignore", invalid="ignore"):
        values = validated.to_numpy() @ aligned_weights.to_numpy()

    if not np.isfinite(values).all():
        raise PortfolioCalculationError("Portfolio returns contain non-finite values.")

    result = pd.Series(
        values,
        index=validated.index,
        name="portfolio_return",
        dtype="float64",
    )

    try:
        validate_returns(result)
    except AnalyticsError as exc:
        raise PortfolioCalculationError(str(exc)) from exc

    return result


def calculate_portfolio_cumulative_returns(
    portfolio_returns: pd.Series,
) -> pd.Series:
    """Calculate compounded portfolio returns."""
    if not isinstance(portfolio_returns, pd.Series):
        raise PortfolioValidationError("Portfolio returns must be a pandas Series.")

    try:
        validate_returns(portfolio_returns)
    except AnalyticsError as exc:
        raise PortfolioValidationError(str(exc)) from exc

    with np.errstate(over="ignore", invalid="ignore"):
        result = (1.0 + portfolio_returns.astype("float64")).cumprod() - 1.0

    if not np.isfinite(result.to_numpy()).all():
        raise PortfolioCalculationError("Cumulative portfolio returns are not finite.")

    result.name = "portfolio_cumulative_return"

    return result


def calculate_portfolio_wealth(
    portfolio_returns: pd.Series,
    initial_capital: float = 10000.0,
) -> pd.Series:
    """Calculate wealth after each portfolio return observation."""
    capital = validate_real_number(
        initial_capital,
        "Initial capital",
    )

    if capital <= 0.0:
        raise PortfolioValidationError("Initial capital must be positive.")

    cumulative = calculate_portfolio_cumulative_returns(portfolio_returns)

    with np.errstate(over="ignore", invalid="ignore"):
        wealth = capital * (1.0 + cumulative)

    if not np.isfinite(wealth.to_numpy()).all() or (wealth <= 0.0).any():
        raise PortfolioCalculationError("Portfolio wealth must be finite and positive.")

    wealth.name = "portfolio_wealth"

    return wealth


def calculate_buy_and_hold_wealth(
    prices: pd.DataFrame,
    weights: pd.Series,
    initial_capital: float = 10000.0,
) -> pd.Series:
    """Calculate wealth without rebalancing initial allocations."""
    if not isinstance(prices, pd.DataFrame):
        raise PortfolioValidationError("Historical prices must be a pandas DataFrame.")

    if isinstance(prices.index, pd.MultiIndex):
        raise PortfolioValidationError("Historical prices require a single-level index.")

    validate_assets(prices.columns.tolist())

    try:
        validate_prices(
            prices,
            min_observations=2,
        )
    except AnalyticsError as exc:
        raise PortfolioValidationError(str(exc)) from exc

    aligned_weights = validate_weights(
        weights,
        assets=prices.columns.tolist(),
    )

    capital = validate_real_number(
        initial_capital,
        "Initial capital",
    )

    if capital <= 0.0:
        raise PortfolioValidationError("Initial capital must be positive.")

    invested = aligned_weights > 0.0
    invested_assets = aligned_weights.index[invested].tolist()

    values = prices[invested_assets].to_numpy(dtype="float64")

    allocations = aligned_weights.loc[invested_assets].to_numpy() * capital

    with np.errstate(
        over="ignore",
        invalid="ignore",
        divide="ignore",
    ):
        relative_prices = values / values[0]
        portfolio_values = relative_prices @ allocations

    if not np.isfinite(portfolio_values).all() or (portfolio_values <= 0.0).any():
        raise PortfolioCalculationError("Buy-and-hold portfolio wealth is invalid.")

    return pd.Series(
        portfolio_values,
        index=prices.index,
        name="buy_and_hold_wealth",
        dtype="float64",
    )


def calculate_buy_and_hold_returns(
    prices: pd.DataFrame,
    weights: pd.Series,
) -> pd.Series:
    """Calculate historical returns of a buy-and-hold portfolio."""
    wealth = calculate_buy_and_hold_wealth(
        prices,
        weights,
        initial_capital=1.0,
    )

    with np.errstate(over="ignore", invalid="ignore"):
        returns = wealth.pct_change(fill_method=None).iloc[1:]

    try:
        validate_returns(returns)
    except AnalyticsError as exc:
        raise PortfolioCalculationError(str(exc)) from exc

    returns.name = "buy_and_hold_return"

    return returns
