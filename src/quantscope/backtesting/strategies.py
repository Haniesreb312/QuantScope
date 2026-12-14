"""Historical portfolio strategies for chronological backtesting."""

import numpy as np
import pandas as pd

from quantscope.analytics.exceptions import AnalyticsError
from quantscope.analytics.validation import validate_prices
from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.exceptions import (
    BacktestDataError,
    BacktestStrategyError,
)
from quantscope.backtesting.validation import (
    validate_backtest_assets,
    validate_backtest_config,
    validate_backtest_weights,
    validate_historical_index,
)
from quantscope.portfolio.allocation import (
    create_custom_weight_portfolio,
    create_equal_weight_portfolio,
)
from quantscope.portfolio.exceptions import PortfolioError
from quantscope.portfolio.service import (
    PortfolioConfig,
    analyze_portfolio,
)


def validate_strategy_prices(
    training_prices: object,
    config: BacktestConfig,
) -> pd.DataFrame:
    """Validate a historical training window independently."""
    config = validate_backtest_config(config)

    if not isinstance(training_prices, pd.DataFrame):
        raise BacktestDataError("Strategy training prices must be a DataFrame.")

    validate_backtest_assets(training_prices.columns.tolist())

    validate_historical_index(
        training_prices.index,
        min_observations=(config.min_training_observations + 1),
    )

    if config.window_type == "rolling" and len(training_prices) > config.lookback + 1:
        raise BacktestDataError("Rolling training window exceeds configured lookback.")

    try:
        validate_prices(
            training_prices,
            min_observations=(config.min_training_observations + 1),
        )

        result = training_prices.astype(np.float64).copy(deep=True)

    except AnalyticsError as exc:
        raise BacktestDataError(str(exc)) from exc

    except (TypeError, ValueError, OverflowError) as exc:
        raise BacktestDataError("Training prices cannot be represented as float64.") from exc

    values = result.to_numpy()

    if not np.isfinite(values).all():
        raise BacktestDataError("Strategy training prices must be finite.")

    if (values <= 0.0).any():
        raise BacktestDataError("Strategy training prices must be positive.")

    return result


def build_strategy_portfolio_config(
    config: BacktestConfig,
) -> PortfolioConfig:
    """Translate backtesting settings into portfolio optimization settings."""
    config = validate_backtest_config(config)

    if not config.requires_optimization:
        raise BacktestStrategyError(
            "Portfolio optimization configuration requires an optimized backtesting method."
        )

    return PortfolioConfig(
        method=config.method,
        strategy="constant_weight",
        initial_capital=config.initial_capital,
        periods_per_year=config.periods_per_year,
        annual_risk_free_rate=config.annual_risk_free_rate,
        confidence_level=config.confidence_level,
        expected_return_method=config.expected_return_method,
        exponential_span=config.exponential_span,
        constraints=config.constraints,
        target_return=config.target_return,
        include_frontier=False,
        price_field=config.price_field,
    )


def calculate_strategy_weights(
    training_prices: pd.DataFrame,
    config: BacktestConfig,
    custom_weights: pd.Series | None = None,
) -> pd.Series:
    """Calculate portfolio weights using only supplied training prices.

    This function receives no execution prices or future observations.

    Optimized strategies reuse the existing portfolio engine.
    Fixed-weight strategies bypass unnecessary optimization.
    """
    config = validate_backtest_config(config)

    prices = validate_strategy_prices(
        training_prices,
        config,
    )

    assets = prices.columns.tolist()

    if config.method == "custom_weight":
        if custom_weights is None:
            raise BacktestStrategyError("Custom-weight strategy requires custom_weights.")

    elif custom_weights is not None:
        raise BacktestStrategyError(
            "custom_weights is only supported by the custom_weight strategy."
        )

    try:
        if config.method == "equal_weight":
            weights = create_equal_weight_portfolio(
                assets,
                constraints=config.constraints,
            )

        elif config.method == "custom_weight":
            weights = create_custom_weight_portfolio(
                custom_weights,
                assets=assets,
                constraints=config.constraints,
            )

        else:
            portfolio_config = build_strategy_portfolio_config(config)

            result = analyze_portfolio(
                prices,
                config=portfolio_config,
            )

            weights = result.weights

        weights = validate_backtest_weights(
            weights,
            assets,
        )

        weights = config.constraints.validate(weights)

    except PortfolioError as exc:
        raise BacktestStrategyError(f"Historical portfolio allocation failed: {exc}") from exc

    return weights.copy(deep=True)
