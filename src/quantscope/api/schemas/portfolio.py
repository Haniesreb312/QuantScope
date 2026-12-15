"""HTTP contracts for portfolio optimization and analysis."""

from datetime import date
from typing import Annotated, Literal

from pydantic import Field

from quantscope.api.schemas.analytics import FinancialMatrix
from quantscope.api.schemas.common import APIModel
from quantscope.api.schemas.portfolio_performance import (
    PortfolioPerformanceResponse,
    PortfolioRiskResponse,
)

PortfolioMethod = Literal[
    "equal_weight",
    "custom_weight",
    "minimum_variance",
    "maximum_sharpe",
    "target_return",
]

Weight = Annotated[
    float,
    Field(strict=True, ge=0.0, le=1.0),
]


class PortfolioConstraintsRequest(APIModel):
    """Long-only portfolio allocation boundaries."""

    min_weight: Weight = 0.0
    max_weight: Weight = 1.0


class PortfolioRequest(APIModel):
    """Parameters for historical portfolio intelligence."""

    symbols: list[str] = Field(
        min_length=1,
        max_length=100,
    )

    start: date
    end: date

    method: PortfolioMethod = "equal_weight"

    strategy: Literal[
        "constant_weight",
        "buy_and_hold",
    ] = "constant_weight"

    initial_capital: float = Field(
        default=10_000.0,
        strict=True,
        gt=0.0,
        le=1_000_000_000.0,
    )

    periods_per_year: int = Field(
        default=252,
        strict=True,
        ge=1,
        le=365,
    )

    annual_risk_free_rate: float = Field(
        default=0.0,
        strict=True,
        gt=-1.0,
        le=1.0,
    )

    confidence_level: float = Field(
        default=0.95,
        strict=True,
        gt=0.0,
        lt=1.0,
    )

    expected_return_method: Literal[
        "historical_mean",
        "exponential",
    ] = "historical_mean"

    exponential_span: int = Field(
        default=60,
        strict=True,
        ge=2,
        le=5000,
    )

    constraints: PortfolioConstraintsRequest = Field(
        default_factory=PortfolioConstraintsRequest,
    )

    custom_weights: dict[str, Weight] | None = Field(
        default=None,
        max_length=100,
    )

    target_return: float | None = Field(
        default=None,
        strict=True,
    )

    include_frontier: bool = Field(
        default=True,
        strict=True,
    )

    frontier_points: int = Field(
        default=50,
        strict=True,
        ge=2,
        le=100,
    )

    price_field: Literal[
        "close",
        "adjusted_close",
    ] = "adjusted_close"


class PortfolioAssetResponse(APIModel):
    """Allocation and risk contribution for an individual asset."""

    symbol: str
    weight: float
    capital_allocation: float
    expected_return: float
    expected_return_contribution: float
    asset_volatility: float
    variance_contribution: float
    component_risk_contribution: float | None
    percentage_risk_contribution: float | None


class PortfolioOptimizationResponse(APIModel):
    """Numerical optimization result."""

    method: str
    weights: dict[str, float]

    expected_return: float
    variance: float
    volatility: float
    sharpe_ratio: float | None

    annual_risk_free_rate: float
    iterations: int = Field(ge=0)
    target_return: float | None


class EfficientFrontierResponse(APIModel):
    """Chart-ready efficient frontier results."""

    point_count: int = Field(ge=1)
    requested_points: int = Field(ge=2)

    efficient_only: bool

    minimum_feasible_return: float
    maximum_feasible_return: float

    points: FinancialMatrix
    weights: FinancialMatrix

    minimum_variance: PortfolioOptimizationResponse


class PortfolioResponse(APIModel):
    """Historical portfolio construction and optimization result."""

    symbols: list[str]

    start: date
    end: date

    first_observation: date
    last_observation: date

    method: PortfolioMethod
    strategy: str
    price_field: str

    initial_capital: float
    periods_per_year: int
    annual_risk_free_rate: float
    confidence_level: float

    expected_return_method: str
    exponential_span: int

    constraints: PortfolioConstraintsRequest

    asset_count: int = Field(ge=1)
    price_observations: int = Field(ge=3)
    return_observations: int = Field(ge=2)

    expected_portfolio_return: float
    expected_portfolio_volatility: float
    expected_sharpe_ratio: float | None

    minimum_feasible_return: float
    maximum_feasible_return: float

    weights: dict[str, float]
    capital_allocations: dict[str, float]
    expected_returns: dict[str, float]

    asset_summary: list[PortfolioAssetResponse]

    prices: FinancialMatrix
    asset_returns: FinancialMatrix
    annualized_covariance: FinancialMatrix

    optimization: PortfolioOptimizationResponse | None
    frontier: EfficientFrontierResponse | None

    performance: PortfolioPerformanceResponse
    risk: PortfolioRiskResponse

    historical_research_only: bool = True
    in_sample_optimization: bool = True
