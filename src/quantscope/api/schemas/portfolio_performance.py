"""Historical portfolio performance and diversification contracts."""

from quantscope.api.schemas.common import APIModel


class TimeSeriesPoint(APIModel):
    """Single observation in a historical financial series."""

    index: str
    value: float | None


class PortfolioPerformanceResponse(APIModel):
    """Historical portfolio performance and risk measurements."""

    strategy: str
    observation_count: int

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

    returns: list[TimeSeriesPoint]
    cumulative_returns: list[TimeSeriesPoint]
    wealth: list[TimeSeriesPoint]
    drawdowns: list[TimeSeriesPoint]


class PortfolioRiskResponse(APIModel):
    """Portfolio-level diversification and concentration measurements."""

    portfolio_variance: float
    portfolio_volatility: float

    weighted_asset_volatility: float
    diversification_ratio: float | None

    concentration_index: float
    effective_asset_count: float
    largest_weight: float

    marginal_risk_contributions: dict[str, float | None]
