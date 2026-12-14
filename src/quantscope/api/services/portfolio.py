"""Application-facing portfolio optimization service."""

import pandas as pd

from quantscope.analytics.market_data import get_price_matrix
from quantscope.api.config import APISettings
from quantscope.api.dependencies import (
    validate_market_request,
    validate_symbol,
)
from quantscope.api.errors import APIError
from quantscope.api.schemas.analytics import FinancialMatrix
from quantscope.api.schemas.portfolio import (
    EfficientFrontierResponse,
    PortfolioAssetResponse,
    PortfolioOptimizationResponse,
    PortfolioRequest,
    PortfolioResponse,
)
from quantscope.api.serialization import (
    frame_to_matrix,
    frame_to_records,
    to_json_safe,
)
from quantscope.api.services.portfolio_performance import (
    serialize_performance,
    serialize_portfolio_risk,
)
from quantscope.portfolio.constraints import PortfolioConstraints
from quantscope.portfolio.frontier import EfficientFrontierResult
from quantscope.portfolio.optimization import PortfolioOptimizationResult
from quantscope.portfolio.service import (
    PortfolioConfig,
    analyze_portfolio,
)


def serialize_portfolio_matrix(
    frame: pd.DataFrame,
) -> FinancialMatrix:
    """Serialize matrices with stable string labels."""

    payload = frame_to_matrix(frame)

    payload["index"] = [str(label) for label in payload["index"]]

    payload["columns"] = [str(label) for label in payload["columns"]]

    return FinancialMatrix.model_validate(payload)


def serialize_optimization(
    result: PortfolioOptimizationResult,
) -> PortfolioOptimizationResponse:
    """Convert an existing optimization result into its HTTP contract."""

    return PortfolioOptimizationResponse(
        method=result.method,
        weights=to_json_safe(result.weights.to_dict()),
        expected_return=result.expected_return,
        variance=result.variance,
        volatility=result.volatility,
        sharpe_ratio=result.sharpe_ratio,
        annual_risk_free_rate=result.annual_risk_free_rate,
        iterations=result.iterations,
        target_return=result.target_return,
    )


def serialize_frontier(
    result: EfficientFrontierResult,
) -> EfficientFrontierResponse:
    """Convert the efficient frontier into chart-ready matrices."""

    return EfficientFrontierResponse(
        point_count=result.point_count,
        requested_points=result.requested_points,
        efficient_only=result.efficient_only,
        minimum_feasible_return=result.minimum_feasible_return,
        maximum_feasible_return=result.maximum_feasible_return,
        points=serialize_portfolio_matrix(result.points),
        weights=serialize_portfolio_matrix(result.weights),
        minimum_variance=serialize_optimization(result.minimum_variance),
    )


def normalize_custom_weights(
    request: PortfolioRequest,
    symbols: list[str],
) -> dict[str, float] | None:
    """Normalize custom weights without silently merging allocations."""

    if request.method != "custom_weight":
        if request.custom_weights is not None:
            raise APIError(
                422,
                "validation_error",
                "Custom weights require the custom_weight method.",
            )

        return None

    if not request.custom_weights:
        raise APIError(
            422,
            "validation_error",
            "Custom-weight portfolios require explicit allocations.",
        )

    weights = {}

    for symbol, weight in request.custom_weights.items():
        normalized = validate_symbol(symbol)

        if normalized in weights:
            raise APIError(
                422,
                "validation_error",
                "Duplicate asset allocation after symbol normalization.",
            )

        weights[normalized] = weight

    if set(weights) != set(symbols):
        raise APIError(
            422,
            "validation_error",
            "Custom allocations must match the requested assets.",
        )

    return {symbol: weights[symbol] for symbol in symbols}


def execute_portfolio(
    request: PortfolioRequest,
    settings: APISettings,
) -> PortfolioResponse:
    """Construct and analyze a historical financial portfolio."""

    symbols = validate_market_request(
        request.symbols,
        request.start,
        request.end,
        settings,
    )

    constraints = PortfolioConstraints(
        min_weight=request.constraints.min_weight,
        max_weight=request.constraints.max_weight,
    )

    constraints.validate_feasibility(len(symbols))

    custom_weights = normalize_custom_weights(
        request,
        symbols,
    )

    config = PortfolioConfig(
        method=request.method,
        strategy=request.strategy,
        initial_capital=request.initial_capital,
        periods_per_year=request.periods_per_year,
        annual_risk_free_rate=request.annual_risk_free_rate,
        confidence_level=request.confidence_level,
        expected_return_method=request.expected_return_method,
        exponential_span=request.exponential_span,
        constraints=constraints,
        target_return=request.target_return,
        include_frontier=request.include_frontier,
        frontier_points=request.frontier_points,
        price_field=request.price_field,
    )

    if custom_weights is not None:
        constraints.validate(pd.Series(custom_weights, dtype="float64"))

    prices = get_price_matrix(
        symbols=symbols,
        start=request.start,
        end=request.end,
        price_field=config.price_field,
    )

    result = analyze_portfolio(
        prices,
        config=config,
        custom_weights=custom_weights,
    )

    summary = [
        PortfolioAssetResponse.model_validate(record)
        for record in frame_to_records(result.asset_summary.rename_axis("symbol").reset_index())
    ]

    optimization = (
        serialize_optimization(result.optimization) if result.optimization is not None else None
    )

    frontier = serialize_frontier(result.frontier) if result.frontier is not None else None

    return PortfolioResponse(
        symbols=symbols,
        start=request.start,
        end=request.end,
        first_observation=result.prices.index[0].date(),
        last_observation=result.prices.index[-1].date(),
        method=config.method,
        strategy=config.strategy,
        price_field=config.price_field,
        initial_capital=config.initial_capital,
        periods_per_year=config.periods_per_year,
        annual_risk_free_rate=config.annual_risk_free_rate,
        confidence_level=config.confidence_level,
        expected_return_method=config.expected_return_method,
        exponential_span=config.exponential_span,
        constraints=request.constraints,
        asset_count=result.asset_count,
        price_observations=result.price_observations,
        return_observations=result.return_observations,
        expected_portfolio_return=result.expected_portfolio_return,
        expected_portfolio_volatility=result.expected_portfolio_volatility,
        expected_sharpe_ratio=result.expected_sharpe_ratio,
        minimum_feasible_return=result.minimum_feasible_return,
        maximum_feasible_return=result.maximum_feasible_return,
        weights=to_json_safe(result.weights.to_dict()),
        capital_allocations=to_json_safe(result.capital_allocations.to_dict()),
        expected_returns=to_json_safe(result.expected_returns.to_dict()),
        asset_summary=summary,
        prices=serialize_portfolio_matrix(result.prices),
        asset_returns=serialize_portfolio_matrix(result.asset_returns),
        annualized_covariance=serialize_portfolio_matrix(result.annualized_covariance),
        performance=serialize_performance(result.performance),
        risk=serialize_portfolio_risk(result.risk_contributions),
        optimization=optimization,
        frontier=frontier,
        in_sample_optimization=request.method
        in {
            "minimum_variance",
            "maximum_sharpe",
            "target_return",
        },
    )
