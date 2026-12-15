"""HTTP contracts for historical portfolio backtesting."""

from datetime import date
from typing import Literal

from pydantic import Field

from quantscope.api.schemas.analytics import FinancialMatrix
from quantscope.api.schemas.backtest_details import (
    BacktestDetailsResponse,
)
from quantscope.api.schemas.common import APIModel
from quantscope.api.schemas.portfolio import (
    PortfolioConstraintsRequest,
    PortfolioMethod,
    Weight,
)


class BacktestRequest(APIModel):
    """Parameters for chronological historical strategy evaluation."""

    symbols: list[str] = Field(
        min_length=1,
        max_length=100,
    )

    start: date
    end: date

    method: PortfolioMethod = "equal_weight"

    initial_capital: float = Field(
        default=100_000.0,
        strict=True,
        gt=0.0,
        le=1_000_000_000.0,
    )

    window_type: Literal[
        "rolling",
        "expanding",
    ] = "rolling"

    lookback: int = Field(
        default=252,
        strict=True,
        ge=2,
        le=2520,
    )

    min_training_observations: int = Field(
        default=60,
        strict=True,
        ge=2,
        le=2520,
    )

    rebalance_frequency: Literal[
        "daily",
        "weekly",
        "monthly",
        "quarterly",
        "yearly",
        "never",
    ] = "monthly"

    transaction_cost_bps: float = Field(
        default=10.0,
        strict=True,
        ge=0.0,
        lt=10_000.0,
    )

    charge_initial_allocation: bool = Field(
        default=True,
        strict=True,
    )

    execution_delay: int = Field(
        default=1,
        strict=True,
        ge=1,
        le=20,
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

    constraints: PortfolioConstraintsRequest = Field(
        default_factory=PortfolioConstraintsRequest,
    )

    expected_return_method: Literal[
        "historical_mean",
        "exponential",
    ] = "historical_mean"

    exponential_span: int = Field(
        default=60,
        strict=True,
        ge=2,
        le=2520,
    )

    target_return: float | None = Field(
        default=None,
        strict=True,
    )

    custom_weights: dict[str, Weight] | None = Field(
        default=None,
        max_length=100,
    )

    price_field: Literal[
        "close",
        "adjusted_close",
    ] = "adjusted_close"

    include_details: bool = Field(
        default=False,
        strict=True,
    )

    benchmark_symbol: str | None = None

    fallback_policy: Literal[
        "raise",
        "minimum_variance",
    ] = "raise"


class BacktestSummary(APIModel):
    """Historical performance and strategy execution statistics."""

    method: str
    window_type: str
    rebalance_frequency: str
    price_field: str

    assets: list[str]
    asset_count: int

    historical_start: date
    historical_end: date
    historical_observations: int

    evaluation_start: date
    evaluation_end: date
    evaluation_returns: int

    initial_capital: float
    final_wealth: float

    total_return: float
    annualized_return: float
    annualized_volatility: float

    sharpe_ratio: float | None
    sortino_ratio: float | None
    calmar_ratio: float | None

    maximum_drawdown: float

    historical_var: float
    historical_expected_shortfall: float

    confidence_level: float
    annual_risk_free_rate: float

    win_rate: float

    total_transaction_cost: float
    annualized_rebalance_turnover: float

    allocation_count: int
    rebalance_count: int

    fallback_policy: str
    fallback_count: int
    walk_forward_fold_count: int

    benchmark_name: str | None = None
    benchmark_total_return: float | None = None
    benchmark_final_wealth: float | None = None

    excess_total_return: float | None = None
    relative_total_return: float | None = None

    tracking_error: float | None = None
    information_ratio: float | None = None
    beta: float | None = None
    correlation: float | None = None


class BacktestResponse(APIModel):
    """Complete historical strategy evaluation response."""

    configuration: BacktestRequest

    symbols: list[str]
    benchmark_symbol: str | None

    summary: BacktestSummary

    performance: FinancialMatrix
    details: BacktestDetailsResponse | None = None

    historical_research_only: bool = True
    chronological_evaluation: bool = True
    past_performance_not_predictive: bool = True
