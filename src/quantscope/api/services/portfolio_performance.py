"""Serialize historical portfolio performance and risk results."""

from quantscope.api.schemas.portfolio_performance import (
    PortfolioPerformanceResponse,
    PortfolioRiskResponse,
)
from quantscope.api.serialization import (
    series_to_points,
    to_json_safe,
)
from quantscope.portfolio.performance import PortfolioPerformanceResult
from quantscope.portfolio.risk_contribution import RiskContributionResult


def serialize_performance(
    result: PortfolioPerformanceResult,
) -> PortfolioPerformanceResponse:
    """Convert existing historical performance into an HTTP response."""

    return PortfolioPerformanceResponse(
        strategy=result.strategy,
        observation_count=result.observation_count,
        initial_capital=result.initial_capital,
        final_wealth=result.final_wealth,
        total_return=result.total_return,
        annualized_return=result.annualized_return,
        annualized_arithmetic_return=result.annualized_arithmetic_return,
        periodic_volatility=result.periodic_volatility,
        annualized_volatility=result.annualized_volatility,
        annualized_downside_deviation=result.annualized_downside_deviation,
        sharpe_ratio=result.sharpe_ratio,
        sortino_ratio=result.sortino_ratio,
        max_drawdown=result.max_drawdown,
        current_drawdown=result.current_drawdown,
        max_drawdown_duration=result.max_drawdown_duration,
        historical_var=result.historical_var,
        historical_expected_shortfall=result.historical_expected_shortfall,
        parametric_var=result.parametric_var,
        parametric_expected_shortfall=result.parametric_expected_shortfall,
        returns=series_to_points(result.returns),
        cumulative_returns=series_to_points(result.cumulative_returns),
        wealth=series_to_points(result.wealth),
        drawdowns=series_to_points(result.drawdowns),
    )


def serialize_portfolio_risk(
    result: RiskContributionResult,
) -> PortfolioRiskResponse:
    """Expose portfolio diversification and concentration statistics."""

    return PortfolioRiskResponse(
        portfolio_variance=result.portfolio_variance,
        portfolio_volatility=result.portfolio_volatility,
        weighted_asset_volatility=result.weighted_asset_volatility,
        diversification_ratio=result.diversification_ratio,
        concentration_index=result.concentration_index,
        effective_asset_count=result.effective_asset_count,
        largest_weight=result.largest_weight,
        marginal_risk_contributions=to_json_safe(
            result.contributions["marginal_risk_contribution"].to_dict()
        ),
    )
