"""Unified portfolio construction, optimization, and analytics service."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd

from quantscope.analytics.dependence import (
    calculate_annualized_covariance_matrix,
)
from quantscope.analytics.exceptions import AnalyticsError
from quantscope.analytics.market_data import get_price_matrix
from quantscope.analytics.performance import DEFAULT_PERIODS_PER_YEAR
from quantscope.analytics.returns import calculate_simple_returns
from quantscope.analytics.validation import (
    validate_confidence_level,
    validate_periods_per_year,
    validate_prices,
)
from quantscope.portfolio.allocation import (
    calculate_capital_allocation,
    create_custom_weight_portfolio,
    create_equal_weight_portfolio,
)
from quantscope.portfolio.constraints import PortfolioConstraints
from quantscope.portfolio.exceptions import (
    PortfolioCalculationError,
    PortfolioValidationError,
)
from quantscope.portfolio.expected_returns import (
    ExpectedReturnMethod,
    calculate_expected_portfolio_return,
    estimate_expected_returns,
)
from quantscope.portfolio.frontier import (
    DEFAULT_FRONTIER_POINTS,
    MAX_FRONTIER_POINTS,
    EfficientFrontierResult,
    generate_efficient_frontier,
)
from quantscope.portfolio.optimization import (
    PortfolioOptimizationResult,
    calculate_feasible_return_range,
    optimize_maximum_sharpe,
    optimize_minimum_variance,
    optimize_target_return,
)
from quantscope.portfolio.performance import (
    PortfolioPerformanceResult,
    PortfolioStrategy,
    analyze_portfolio_performance,
)
from quantscope.portfolio.risk_contribution import (
    RiskContributionResult,
    analyze_risk_contributions,
)
from quantscope.portfolio.validation import (
    validate_assets,
    validate_real_number,
)

PortfolioMethod = Literal[
    "equal_weight",
    "custom_weight",
    "minimum_variance",
    "maximum_sharpe",
    "target_return",
]


@dataclass(frozen=True, slots=True)
class PortfolioConfig:
    """Configuration for complete portfolio analysis."""

    method: PortfolioMethod = "equal_weight"
    strategy: PortfolioStrategy = "constant_weight"

    initial_capital: float = 10000.0
    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR
    annual_risk_free_rate: float = 0.0
    confidence_level: float = 0.95

    expected_return_method: ExpectedReturnMethod = "historical_mean"
    exponential_span: int = 60

    constraints: PortfolioConstraints = field(default_factory=PortfolioConstraints)

    target_return: float | None = None

    include_frontier: bool = True
    frontier_points: int = DEFAULT_FRONTIER_POINTS

    price_field: Literal["close", "adjusted_close"] = "adjusted_close"

    def __post_init__(self) -> None:
        """Validate portfolio configuration."""
        if self.method not in (
            "equal_weight",
            "custom_weight",
            "minimum_variance",
            "maximum_sharpe",
            "target_return",
        ):
            raise PortfolioValidationError("Unsupported portfolio construction method.")

        if self.strategy not in (
            "constant_weight",
            "buy_and_hold",
        ):
            raise PortfolioValidationError("Unsupported portfolio strategy.")

        capital = validate_real_number(
            self.initial_capital,
            "Initial capital",
        )

        if capital <= 0.0:
            raise PortfolioValidationError("Initial capital must be positive.")

        risk_free = validate_real_number(
            self.annual_risk_free_rate,
            "Annual risk-free rate",
        )

        if risk_free <= -1.0:
            raise PortfolioValidationError(
                "Annual risk-free rate must be greater than negative one."
            )

        try:
            validate_periods_per_year(self.periods_per_year)
            validate_confidence_level(self.confidence_level)

        except AnalyticsError as exc:
            raise PortfolioValidationError(str(exc)) from exc

        if self.expected_return_method not in (
            "historical_mean",
            "exponential",
        ):
            raise PortfolioValidationError("Unsupported expected return estimation method.")

        if (
            isinstance(self.exponential_span, bool)
            or not isinstance(self.exponential_span, int)
            or self.exponential_span < 2
        ):
            raise PortfolioValidationError("Exponential span must be an integer of at least two.")

        if not isinstance(
            self.constraints,
            PortfolioConstraints,
        ):
            raise PortfolioValidationError("Invalid portfolio constraints.")

        if self.method == "target_return":
            if self.target_return is None:
                raise PortfolioValidationError(
                    "Target-return optimization requires a target return."
                )

            target = validate_real_number(
                self.target_return,
                "Target return",
            )

            object.__setattr__(
                self,
                "target_return",
                target,
            )

        elif self.target_return is not None:
            raise PortfolioValidationError(
                "Target return is only valid for target-return optimization."
            )

        if not isinstance(self.include_frontier, bool):
            raise PortfolioValidationError("Frontier selection must be a boolean.")

        if (
            isinstance(self.frontier_points, bool)
            or not isinstance(self.frontier_points, int)
            or not 2 <= self.frontier_points <= MAX_FRONTIER_POINTS
        ):
            raise PortfolioValidationError("Frontier point count must be between 2 and 500.")

        if self.price_field not in (
            "close",
            "adjusted_close",
        ):
            raise PortfolioValidationError("Unsupported historical price field.")

        object.__setattr__(
            self,
            "initial_capital",
            capital,
        )

        object.__setattr__(
            self,
            "annual_risk_free_rate",
            risk_free,
        )


@dataclass(frozen=True, slots=True)
class PortfolioAnalysisResult:
    """Complete portfolio intelligence service result."""

    config: PortfolioConfig

    prices: pd.DataFrame
    asset_returns: pd.DataFrame

    expected_returns: pd.Series
    annualized_covariance: pd.DataFrame

    weights: pd.Series
    capital_allocations: pd.Series

    expected_portfolio_return: float
    expected_portfolio_volatility: float
    expected_sharpe_ratio: float | None

    minimum_feasible_return: float
    maximum_feasible_return: float

    performance: PortfolioPerformanceResult
    risk_contributions: RiskContributionResult

    optimization: PortfolioOptimizationResult | None
    frontier: EfficientFrontierResult | None

    asset_summary: pd.DataFrame

    @property
    def asset_count(self) -> int:
        """Return the number of analyzed assets."""
        return len(self.weights)

    @property
    def price_observations(self) -> int:
        """Return the number of price observations."""
        return len(self.prices)

    @property
    def return_observations(self) -> int:
        """Return the number of return observations."""
        return len(self.asset_returns)


def analyze_portfolio(
    prices: pd.DataFrame,
    config: PortfolioConfig | None = None,
    custom_weights: Mapping[str, float] | pd.Series | None = None,
) -> PortfolioAnalysisResult:
    """Construct and analyze a portfolio from historical prices."""
    if config is None:
        config = PortfolioConfig()

    if not isinstance(config, PortfolioConfig):
        raise PortfolioValidationError("Invalid portfolio configuration.")

    if not isinstance(prices, pd.DataFrame):
        raise PortfolioValidationError("Portfolio analysis requires a price DataFrame.")

    if isinstance(prices.index, pd.MultiIndex):
        raise PortfolioValidationError("Price observations require a single-level index.")

    assets = validate_assets(prices.columns.tolist())

    if config.method == "custom_weight":
        if custom_weights is None:
            raise PortfolioValidationError("Custom-weight portfolios require explicit allocations.")

    elif custom_weights is not None:
        raise PortfolioValidationError(
            "Custom weights are only valid for custom-weight portfolios."
        )

    config.constraints.validate_feasibility(len(assets))

    try:
        validate_prices(
            prices,
            min_observations=3,
        )

    except AnalyticsError as exc:
        raise PortfolioValidationError(str(exc)) from exc

    validated_prices = prices.astype("float64").copy()

    try:
        asset_returns = calculate_simple_returns(validated_prices)

        covariance = calculate_annualized_covariance_matrix(
            asset_returns,
            periods_per_year=config.periods_per_year,
        )

    except AnalyticsError as exc:
        raise PortfolioCalculationError(str(exc)) from exc

    estimates = estimate_expected_returns(
        asset_returns,
        periods_per_year=config.periods_per_year,
        method=config.expected_return_method,
        span=config.exponential_span,
    )

    minimum_feasible, maximum_feasible = calculate_feasible_return_range(
        estimates,
        config.constraints,
    )

    optimization = None

    if config.method == "equal_weight":
        weights = create_equal_weight_portfolio(
            assets,
            config.constraints,
        )

    elif config.method == "custom_weight":
        weights = create_custom_weight_portfolio(
            custom_weights,
            assets=assets,
            constraints=config.constraints,
        )

    elif config.method == "minimum_variance":
        optimization = optimize_minimum_variance(
            estimates,
            covariance,
            config.constraints,
            config.annual_risk_free_rate,
        )

        weights = optimization.weights

    elif config.method == "maximum_sharpe":
        optimization = optimize_maximum_sharpe(
            estimates,
            covariance,
            config.constraints,
            config.annual_risk_free_rate,
        )

        weights = optimization.weights

    else:
        optimization = optimize_target_return(
            estimates,
            covariance,
            target_return=config.target_return,
            constraints=config.constraints,
            annual_risk_free_rate=config.annual_risk_free_rate,
        )

        weights = optimization.weights

    capital_allocations = calculate_capital_allocation(
        weights,
        config.initial_capital,
    )

    expected_return = calculate_expected_portfolio_return(
        weights,
        estimates,
    )

    performance = analyze_portfolio_performance(
        validated_prices,
        weights,
        strategy=config.strategy,
        initial_capital=config.initial_capital,
        periods_per_year=config.periods_per_year,
        annual_risk_free_rate=config.annual_risk_free_rate,
        confidence_level=config.confidence_level,
    )

    risk = analyze_risk_contributions(
        weights,
        covariance,
    )

    volatility = risk.portfolio_volatility

    expected_sharpe = None

    if volatility > 0.0:
        expected_sharpe = (expected_return - config.annual_risk_free_rate) / volatility

        if not np.isfinite(expected_sharpe):
            raise PortfolioCalculationError("Expected portfolio Sharpe ratio is not finite.")

    frontier = None

    if config.include_frontier:
        frontier = generate_efficient_frontier(
            estimates,
            covariance,
            constraints=config.constraints,
            annual_risk_free_rate=config.annual_risk_free_rate,
            num_points=config.frontier_points,
        )

    asset_summary = pd.DataFrame(
        {
            "weight": weights,
            "capital_allocation": capital_allocations,
            "expected_return": estimates,
            "expected_return_contribution": weights * estimates,
            "asset_volatility": risk.contributions["asset_volatility"],
            "variance_contribution": risk.contributions["variance_contribution"],
            "component_risk_contribution": risk.contributions["component_risk_contribution"],
            "percentage_risk_contribution": risk.contributions["percentage_risk_contribution"],
        }
    )

    return PortfolioAnalysisResult(
        config=config,
        prices=validated_prices,
        asset_returns=asset_returns,
        expected_returns=estimates,
        annualized_covariance=covariance,
        weights=weights.copy(),
        capital_allocations=capital_allocations,
        expected_portfolio_return=expected_return,
        expected_portfolio_volatility=volatility,
        expected_sharpe_ratio=expected_sharpe,
        minimum_feasible_return=minimum_feasible,
        maximum_feasible_return=maximum_feasible,
        performance=performance,
        risk_contributions=risk,
        optimization=optimization,
        frontier=frontier,
        asset_summary=asset_summary,
    )


def analyze_market_portfolio(
    symbols: Sequence[str],
    start: date,
    end: date,
    config: PortfolioConfig | None = None,
    custom_weights: Mapping[str, float] | pd.Series | None = None,
) -> PortfolioAnalysisResult:
    """Retrieve historical market prices and analyze a portfolio."""
    if config is None:
        config = PortfolioConfig()

    if not isinstance(config, PortfolioConfig):
        raise PortfolioValidationError("Invalid portfolio configuration.")

    try:
        prices = get_price_matrix(
            symbols=symbols,
            start=start,
            end=end,
            price_field=config.price_field,
        )

    except AnalyticsError as exc:
        raise PortfolioValidationError(str(exc)) from exc

    return analyze_portfolio(
        prices,
        config=config,
        custom_weights=custom_weights,
    )
