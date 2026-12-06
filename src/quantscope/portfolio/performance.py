"""Portfolio-level historical performance and risk analysis."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from quantscope.analytics.drawdown import (
    calculate_current_drawdown,
    calculate_drawdown,
    calculate_max_drawdown,
    calculate_max_drawdown_duration,
)
from quantscope.analytics.exceptions import AnalyticsError
from quantscope.analytics.performance import (
    DEFAULT_PERIODS_PER_YEAR,
    calculate_annualized_arithmetic_return,
    calculate_annualized_return,
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
    convert_annual_risk_free_rate,
)
from quantscope.analytics.returns import calculate_simple_returns
from quantscope.analytics.risk import (
    calculate_annualized_downside_deviation,
    calculate_annualized_volatility,
    calculate_volatility,
)
from quantscope.analytics.tail_risk import (
    calculate_expected_shortfall,
    calculate_historical_var,
    calculate_parametric_expected_shortfall,
    calculate_parametric_var,
)
from quantscope.analytics.validation import (
    validate_confidence_level,
    validate_prices,
)
from quantscope.portfolio.exceptions import (
    PortfolioCalculationError,
    PortfolioValidationError,
)
from quantscope.portfolio.returns import (
    calculate_buy_and_hold_wealth,
    calculate_portfolio_cumulative_returns,
    calculate_portfolio_returns,
    calculate_portfolio_wealth,
)
from quantscope.portfolio.validation import (
    validate_assets,
    validate_real_number,
    validate_weights,
)

PortfolioStrategy = Literal["constant_weight", "buy_and_hold"]


@dataclass(frozen=True, slots=True)
class PortfolioPerformanceResult:
    """Historical portfolio performance and risk measurements."""

    strategy: PortfolioStrategy
    weights: pd.Series
    returns: pd.Series
    cumulative_returns: pd.Series
    wealth: pd.Series
    drawdowns: pd.Series

    initial_capital: float
    final_wealth: float
    total_return: float
    annualized_return: float
    annualized_arithmetic_return: float

    periodic_volatility: float
    annualized_volatility: float
    annualized_downside_deviation: float

    sharpe_ratio: float | None
    sortino_ratio: float | None

    max_drawdown: float
    current_drawdown: float
    max_drawdown_duration: int

    historical_var: float
    historical_expected_shortfall: float
    parametric_var: float
    parametric_expected_shortfall: float

    periods_per_year: int
    annual_risk_free_rate: float
    confidence_level: float

    @property
    def asset_count(self) -> int:
        """Return the number of portfolio assets."""
        return len(self.weights)

    @property
    def observation_count(self) -> int:
        """Return the number of portfolio return observations."""
        return len(self.returns)


def analyze_portfolio_performance(
    prices: pd.DataFrame,
    weights: pd.Series,
    strategy: PortfolioStrategy = "constant_weight",
    initial_capital: float = 10000.0,
    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
    annual_risk_free_rate: float = 0.0,
    confidence_level: float = 0.95,
) -> PortfolioPerformanceResult:
    """Calculate historical performance of a specified portfolio."""
    if not isinstance(prices, pd.DataFrame):
        raise PortfolioValidationError("Portfolio analysis requires a price DataFrame.")

    if isinstance(prices.index, pd.MultiIndex):
        raise PortfolioValidationError("Price observations require a single-level index.")

    validate_assets(prices.columns.tolist())

    if strategy not in ("constant_weight", "buy_and_hold"):
        raise PortfolioValidationError("Unsupported portfolio strategy.")

    capital = validate_real_number(
        initial_capital,
        "Initial capital",
    )

    if capital <= 0.0:
        raise PortfolioValidationError("Initial capital must be positive.")

    risk_free_rate = validate_real_number(
        annual_risk_free_rate,
        "Annual risk-free rate",
    )

    try:
        validate_prices(prices, min_observations=3)

        validate_confidence_level(confidence_level)

        periodic_rf = convert_annual_risk_free_rate(
            risk_free_rate,
            periods_per_year,
        )

    except AnalyticsError as exc:
        raise PortfolioValidationError(str(exc)) from exc

    aligned_weights = validate_weights(
        weights,
        assets=prices.columns.tolist(),
    )

    try:
        if strategy == "constant_weight":
            asset_returns = calculate_simple_returns(prices)

            portfolio_returns = calculate_portfolio_returns(
                asset_returns,
                aligned_weights,
            )

            subsequent_wealth = calculate_portfolio_wealth(
                portfolio_returns,
                initial_capital=capital,
            )

            initial_wealth = pd.Series(
                [capital],
                index=prices.index[:1],
                dtype="float64",
            )

            wealth = pd.concat([initial_wealth, subsequent_wealth])

        else:
            wealth = calculate_buy_and_hold_wealth(
                prices,
                aligned_weights,
                initial_capital=capital,
            )

            portfolio_returns = calculate_simple_returns(wealth)

        portfolio_returns.name = "portfolio_return"
        wealth.name = "portfolio_wealth"

        cumulative = calculate_portfolio_cumulative_returns(portfolio_returns)

        drawdowns = calculate_drawdown(wealth)
        drawdowns.name = "portfolio_drawdown"

        periodic_volatility = calculate_volatility(portfolio_returns)

        annualized_volatility = calculate_annualized_volatility(
            portfolio_returns,
            periods_per_year,
        )

        annualized_downside = calculate_annualized_downside_deviation(
            portfolio_returns,
            risk_free_rate,
            periods_per_year,
        )

        sharpe = None

        if portfolio_returns.nunique() > 1 and periodic_volatility > 0.0:
            sharpe = calculate_sharpe_ratio(
                portfolio_returns,
                risk_free_rate,
                periods_per_year,
            )

        sortino = None

        if (portfolio_returns < periodic_rf).any() and annualized_downside > 0.0:
            sortino = calculate_sortino_ratio(
                portfolio_returns,
                risk_free_rate,
                periods_per_year,
            )

        final_wealth = float(wealth.iloc[-1])
        total_return = final_wealth / capital - 1.0

        if not np.isfinite(total_return):
            raise PortfolioCalculationError("Portfolio total return is not finite.")

        return PortfolioPerformanceResult(
            strategy=strategy,
            weights=aligned_weights,
            returns=portfolio_returns,
            cumulative_returns=cumulative,
            wealth=wealth,
            drawdowns=drawdowns,
            initial_capital=capital,
            final_wealth=final_wealth,
            total_return=total_return,
            annualized_return=calculate_annualized_return(
                portfolio_returns,
                periods_per_year,
            ),
            annualized_arithmetic_return=(
                calculate_annualized_arithmetic_return(
                    portfolio_returns,
                    periods_per_year,
                )
            ),
            periodic_volatility=periodic_volatility,
            annualized_volatility=annualized_volatility,
            annualized_downside_deviation=annualized_downside,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            max_drawdown=calculate_max_drawdown(wealth),
            current_drawdown=calculate_current_drawdown(wealth),
            max_drawdown_duration=(calculate_max_drawdown_duration(wealth)),
            historical_var=calculate_historical_var(
                portfolio_returns,
                confidence_level,
            ),
            historical_expected_shortfall=(
                calculate_expected_shortfall(
                    portfolio_returns,
                    confidence_level,
                )
            ),
            parametric_var=calculate_parametric_var(
                portfolio_returns,
                confidence_level,
            ),
            parametric_expected_shortfall=(
                calculate_parametric_expected_shortfall(
                    portfolio_returns,
                    confidence_level,
                )
            ),
            periods_per_year=periods_per_year,
            annual_risk_free_rate=risk_free_rate,
            confidence_level=confidence_level,
        )

    except AnalyticsError as exc:
        raise PortfolioCalculationError(str(exc)) from exc
