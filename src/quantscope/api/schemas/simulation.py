"""HTTP contracts for Monte Carlo portfolio simulations."""

from datetime import date
from typing import Literal

from pydantic import Field, StrictInt, StrictStr, field_validator

from quantscope.api.schemas.analytics import FinancialMatrix
from quantscope.api.schemas.common import APIModel
from quantscope.api.schemas.portfolio import (
    PortfolioConstraintsRequest,
    Weight,
)


class CustomScenarioRequest(APIModel):
    """User-defined hypothetical stress assumptions."""

    name: str = Field(
        default="custom",
        min_length=1,
        max_length=100,
    )

    annual_log_drift_adjustment: float = Field(
        default=0.0,
        strict=True,
        ge=-2.0,
        le=2.0,
    )

    volatility_multiplier: float = Field(
        default=1.0,
        strict=True,
        ge=0.0,
        le=5.0,
    )

    description: str = Field(
        default="",
        max_length=1000,
    )


class SimulationAllocationRequest(APIModel):
    """Optional optimization of historical portfolio allocations."""

    method: Literal[
        "minimum_variance",
        "maximum_sharpe",
        "target_return",
    ]

    annual_risk_free_rate: float = Field(
        default=0.0,
        strict=True,
        gt=-1.0,
        le=1.0,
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

    target_return: float | None = Field(
        default=None,
        strict=True,
    )


class SimulationRequest(APIModel):
    """Parameters for historical Monte Carlo calibration."""

    symbols: list[str] = Field(
        min_length=1,
        max_length=100,
    )

    start: date
    end: date

    method: Literal[
        "gbm",
        "historical_bootstrap",
    ] = "gbm"

    strategy: Literal[
        "constant_weight",
        "buy_and_hold",
    ] = "constant_weight"

    num_simulations: int = Field(
        default=5000,
        strict=True,
        ge=1,
        le=100_000,
    )

    horizon: int = Field(
        default=252,
        strict=True,
        ge=1,
        le=2520,
    )

    periods_per_year: int = Field(
        default=252,
        strict=True,
        ge=1,
        le=365,
    )

    initial_capital: float = Field(
        default=100_000.0,
        strict=True,
        gt=0.0,
        le=1_000_000_000.0,
    )

    confidence_level: float = Field(
        default=0.95,
        strict=True,
        gt=0.0,
        lt=1.0,
    )

    target_return: float = Field(
        default=0.0,
        strict=True,
        ge=-1.0,
        le=100.0,
    )

    seed: StrictInt | StrictStr | None = 42

    @field_validator("seed")
    @classmethod
    def validate_seed(cls, value):
        if value is None:
            return None

        if type(value) is int:
            if not 0 <= value <= 2**53 - 1:
                raise ValueError("Large random seeds must be supplied as decimal strings.")

            return value

        if isinstance(value, str):
            if (
                not 1 <= len(value) <= 20
                or not value.isascii()
                or not value.isdecimal()
                or int(value) > 2**64 - 1
            ):
                raise ValueError("Invalid unsigned 64-bit random seed.")

            return str(int(value))

        raise ValueError("Invalid random seed.")

    batch_size: int = Field(
        default=1000,
        strict=True,
        ge=1,
        le=10_000,
    )

    price_field: Literal[
        "close",
        "adjusted_close",
    ] = "adjusted_close"

    scenario: Literal[
        "baseline",
        "bull_market",
        "bear_market",
        "high_volatility",
        "severe_stress",
    ] = "baseline"

    custom_scenario: CustomScenarioRequest | None = None

    weights: dict[str, Weight] | None = Field(
        default=None,
        max_length=100,
    )

    allocation: SimulationAllocationRequest | None = None

    histogram_bins: int = Field(
        default=40,
        strict=True,
        ge=5,
        le=100,
    )


class SimulationScenarioResponse(APIModel):
    """Effective hypothetical simulation assumptions."""

    name: str
    description: str
    annual_log_drift_adjustment: float
    volatility_multiplier: float
    is_baseline: bool


class HistogramBin(APIModel):
    """Terminal wealth histogram interval."""

    lower: float
    upper: float
    count: int = Field(ge=0)


class SimulationStatisticsResponse(APIModel):
    """Distributional measurements of simulated portfolio outcomes."""

    mean_terminal_wealth: float
    median_terminal_wealth: float
    minimum_terminal_wealth: float
    maximum_terminal_wealth: float

    mean_return: float
    median_return: float

    terminal_wealth_std: float | None
    terminal_return_std: float | None
    wealth_standard_error: float | None
    return_standard_error: float | None

    probability_of_loss: float
    probability_of_profit: float
    probability_of_break_even: float
    probability_of_target: float

    loss_probability_standard_error: float
    target_probability_standard_error: float


class SimulationRiskResponse(APIModel):
    """Terminal risk and path-dependent drawdown statistics."""

    confidence_level: float
    tail_probability: float
    effective_tail_observations: float

    value_at_risk: float
    expected_shortfall: float

    monetary_value_at_risk: float
    monetary_expected_shortfall: float

    mean_maximum_drawdown: float
    median_maximum_drawdown: float
    worst_maximum_drawdown: float
    drawdown_at_confidence: float


class SimulationResponse(APIModel):
    """Complete chart-ready simulation response."""

    symbols: list[str]

    start: date
    end: date

    historical_start: date
    historical_end: date
    historical_price_observations: int
    historical_return_observations: int

    method: str
    strategy: str
    price_field: str

    allocation_method: str
    weights: dict[str, float]
    capital_allocations: dict[str, float]

    asset_count: int
    simulation_count: int
    horizon: int
    horizon_years: float
    periods_per_year: int

    initial_capital: float
    target_return: float
    confidence_level: float

    effective_seed: str
    requested_seed: int | str | None
    effective_batch_size: int
    batch_count: int

    wealth_memory_bytes: int
    generated_asset_observations: int

    scenario: SimulationScenarioResponse
    statistics: SimulationStatisticsResponse
    risk: SimulationRiskResponse

    wealth_percentiles: FinancialMatrix
    mean_wealth_path: list[float]

    terminal_wealth_histogram: list[HistogramBin]

    historical_research_only: bool = True
    hypothetical_simulation: bool = True
