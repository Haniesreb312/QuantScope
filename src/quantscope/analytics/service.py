"""Unified quantitative financial analytics service."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import pandas as pd

from quantscope.analytics.dependence import (
    calculate_annualized_covariance_matrix,
    calculate_correlation_matrix,
    calculate_covariance_matrix,
)
from quantscope.analytics.drawdown import (
    calculate_current_drawdown,
    calculate_drawdown,
    calculate_max_drawdown,
    calculate_max_drawdown_duration,
)
from quantscope.analytics.exceptions import AnalyticsValidationError
from quantscope.analytics.market_data import (
    PriceField,
    get_price_matrix,
)
from quantscope.analytics.performance import (
    DEFAULT_PERIODS_PER_YEAR,
    calculate_annualized_arithmetic_return,
    calculate_annualized_return,
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
    convert_annual_risk_free_rate,
)
from quantscope.analytics.returns import (
    calculate_cumulative_returns,
    calculate_log_returns,
    calculate_simple_returns,
    calculate_total_return,
    calculate_wealth_index,
)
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


@dataclass(frozen=True, slots=True)
class AnalyticsConfig:
    """Configuration for historical financial analysis."""

    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR
    annual_risk_free_rate: float = 0.0
    confidence_level: float = 0.95
    initial_investment: float = 10000.0
    price_field: PriceField = "adjusted_close"


@dataclass(frozen=True, slots=True)
class AnalyticsResult:
    """Structured output of a historical financial analysis."""

    config: AnalyticsConfig
    prices: pd.DataFrame
    simple_returns: pd.DataFrame
    log_returns: pd.DataFrame
    cumulative_returns: pd.DataFrame
    wealth_index: pd.DataFrame
    drawdowns: pd.DataFrame
    covariance: pd.DataFrame
    annualized_covariance: pd.DataFrame
    pearson_correlation: pd.DataFrame
    spearman_correlation: pd.DataFrame
    summary: pd.DataFrame

    @property
    def asset_count(self) -> int:
        """Return the number of analyzed financial assets."""
        return self.prices.shape[1]

    @property
    def price_observations(self) -> int:
        """Return the number of price observations per asset."""
        return len(self.prices)

    @property
    def return_observations(self) -> int:
        """Return the number of return observations per asset."""
        return len(self.simple_returns)


def analyze_prices(
    prices: pd.DataFrame,
    config: AnalyticsConfig | None = None,
) -> AnalyticsResult:
    """Analyze an aligned historical financial price matrix.

    This function is independent of database connectivity.
    Financial ratios and correlations must be mathematically defined.
    Undefined calculations raise explicit analytics exceptions.
    """
    if not isinstance(prices, pd.DataFrame):
        raise AnalyticsValidationError("Analytics requires a financial price DataFrame.")

    validate_prices(prices, min_observations=3)

    if config is None:
        config = AnalyticsConfig()

    convert_annual_risk_free_rate(
        config.annual_risk_free_rate,
        config.periods_per_year,
    )

    validate_confidence_level(config.confidence_level)

    if config.price_field not in {"close", "adjusted_close"}:
        raise AnalyticsValidationError("Unsupported analytics price field.")

    prices = prices.astype("float64").copy()

    simple_returns = calculate_simple_returns(prices)
    log_returns = calculate_log_returns(prices)

    cumulative_returns = calculate_cumulative_returns(simple_returns)

    wealth_index = calculate_wealth_index(
        prices,
        initial_value=config.initial_investment,
    )

    drawdowns = calculate_drawdown(prices)

    covariance = calculate_covariance_matrix(simple_returns)

    annualized_covariance = calculate_annualized_covariance_matrix(
        simple_returns,
        periods_per_year=config.periods_per_year,
    )

    pearson = calculate_correlation_matrix(
        simple_returns,
        method="pearson",
    )

    spearman = calculate_correlation_matrix(
        simple_returns,
        method="spearman",
    )

    summary = pd.DataFrame(
        {
            "total_return": calculate_total_return(prices),
            "annualized_return": calculate_annualized_return(
                simple_returns,
                config.periods_per_year,
            ),
            "annualized_arithmetic_return": (
                calculate_annualized_arithmetic_return(
                    simple_returns,
                    config.periods_per_year,
                )
            ),
            "daily_volatility": calculate_volatility(simple_returns),
            "annualized_volatility": (
                calculate_annualized_volatility(
                    simple_returns,
                    config.periods_per_year,
                )
            ),
            "annualized_downside_deviation": (
                calculate_annualized_downside_deviation(
                    simple_returns,
                    config.annual_risk_free_rate,
                    config.periods_per_year,
                )
            ),
            "sharpe_ratio": calculate_sharpe_ratio(
                simple_returns,
                config.annual_risk_free_rate,
                config.periods_per_year,
            ),
            "sortino_ratio": calculate_sortino_ratio(
                simple_returns,
                config.annual_risk_free_rate,
                config.periods_per_year,
            ),
            "max_drawdown": calculate_max_drawdown(prices),
            "current_drawdown": calculate_current_drawdown(prices),
            "max_drawdown_duration": (calculate_max_drawdown_duration(prices)),
            "historical_var": calculate_historical_var(
                simple_returns,
                config.confidence_level,
            ),
            "historical_expected_shortfall": (
                calculate_expected_shortfall(
                    simple_returns,
                    config.confidence_level,
                )
            ),
            "parametric_var": calculate_parametric_var(
                simple_returns,
                config.confidence_level,
            ),
            "parametric_expected_shortfall": (
                calculate_parametric_expected_shortfall(
                    simple_returns,
                    config.confidence_level,
                )
            ),
            "final_wealth": wealth_index.iloc[-1],
        },
        index=prices.columns,
    )

    summary.index.name = "symbol"

    return AnalyticsResult(
        config=config,
        prices=prices,
        simple_returns=simple_returns,
        log_returns=log_returns,
        cumulative_returns=cumulative_returns,
        wealth_index=wealth_index,
        drawdowns=drawdowns,
        covariance=covariance,
        annualized_covariance=annualized_covariance,
        pearson_correlation=pearson,
        spearman_correlation=spearman,
        summary=summary,
    )


def analyze_market(
    symbols: Sequence[str],
    start: date,
    end: date,
    config: AnalyticsConfig | None = None,
) -> AnalyticsResult:
    """Retrieve historical market prices and perform financial analysis."""
    if config is None:
        config = AnalyticsConfig()

    prices = get_price_matrix(
        symbols=symbols,
        start=start,
        end=end,
        price_field=config.price_field,
    )

    return analyze_prices(
        prices=prices,
        config=config,
    )
