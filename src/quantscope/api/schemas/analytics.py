"""Request and response contracts for financial analytics."""

from datetime import date
from typing import Literal

from pydantic import Field

from quantscope.api.schemas.common import APIModel


class AnalyticsRequest(APIModel):
    """Parameters for historical financial analysis."""

    symbols: list[str] = Field(
        min_length=1,
        max_length=100,
    )

    start: date
    end: date

    price_field: Literal[
        "close",
        "adjusted_close",
    ] = "adjusted_close"

    periods_per_year: int = Field(
        default=252,
        ge=1,
        le=365,
    )

    annual_risk_free_rate: float = Field(
        default=0.0,
        gt=-1.0,
        le=1.0,
    )

    confidence_level: float = Field(
        default=0.95,
        gt=0.0,
        lt=1.0,
    )

    initial_investment: float = Field(
        default=10_000.0,
        gt=0.0,
        le=1_000_000_000.0,
    )


class FinancialMatrix(APIModel):
    """Labeled numerical data for tables and charts."""

    index: list[str]
    columns: list[str]
    values: list[list[float | None]]


class AssetAnalyticsResponse(APIModel):
    """Historical performance and risk metrics for one asset."""

    symbol: str

    total_return: float
    annualized_return: float
    annualized_arithmetic_return: float

    daily_volatility: float
    annualized_volatility: float
    annualized_downside_deviation: float

    sharpe_ratio: float
    sortino_ratio: float

    max_drawdown: float
    current_drawdown: float
    max_drawdown_duration: int

    historical_var: float
    historical_expected_shortfall: float

    parametric_var: float
    parametric_expected_shortfall: float

    final_wealth: float


class AnalyticsResponse(APIModel):
    """Complete historical financial analysis response."""

    symbols: list[str]

    start: date
    end: date

    first_observation: date
    last_observation: date

    price_field: Literal[
        "close",
        "adjusted_close",
    ]

    periods_per_year: int
    annual_risk_free_rate: float
    confidence_level: float
    initial_investment: float

    asset_count: int = Field(ge=1)
    price_observations: int = Field(ge=3)
    return_observations: int = Field(ge=2)

    historical_research_only: bool = True

    summary: list[AssetAnalyticsResponse]

    prices: FinancialMatrix
    simple_returns: FinancialMatrix
    log_returns: FinancialMatrix
    cumulative_returns: FinancialMatrix
    wealth_index: FinancialMatrix
    drawdowns: FinancialMatrix

    covariance: FinancialMatrix
    annualized_covariance: FinancialMatrix

    pearson_correlation: FinancialMatrix
    spearman_correlation: FinancialMatrix
