"""Application-facing historical backtesting service."""

import pandas as pd

from quantscope.analytics.exceptions import InsufficientDataError
from quantscope.analytics.market_data import get_price_matrix
from quantscope.api.config import APISettings
from quantscope.api.dependencies import (
    validate_market_request,
    validate_symbol,
)
from quantscope.api.errors import APIError
from quantscope.api.schemas.backtesting import (
    BacktestRequest,
    BacktestResponse,
    BacktestSummary,
)
from quantscope.api.serialization import to_json_safe
from quantscope.api.services.backtest_details import (
    serialize_backtest_details,
)
from quantscope.api.services.portfolio import (
    serialize_portfolio_matrix,
)
from quantscope.backtesting.allocation import validate_fallback_policy
from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.service import run_backtest
from quantscope.portfolio.constraints import PortfolioConstraints


def resolve_backtest_weights(
    request: BacktestRequest,
    symbols: list[str],
    constraints: PortfolioConstraints,
) -> pd.Series | None:
    """Validate explicit historical strategy allocations."""

    if request.method != "custom_weight":
        if request.custom_weights is not None:
            raise APIError(
                422,
                "validation_error",
                "Custom allocations require the custom_weight method.",
            )

        return None

    if not request.custom_weights:
        raise APIError(
            422,
            "validation_error",
            "The custom_weight method requires explicit allocations.",
        )

    weights = {}

    for symbol, weight in request.custom_weights.items():
        normalized = validate_symbol(symbol)

        if normalized in weights:
            raise APIError(
                422,
                "validation_error",
                "Duplicate allocation after symbol normalization.",
            )

        weights[normalized] = weight

    if set(weights) != set(symbols):
        raise APIError(
            422,
            "validation_error",
            "Custom allocations must match requested assets.",
        )

    series = pd.Series(
        weights,
        dtype="float64",
    ).reindex(symbols)

    constraints.validate(series)

    return series


def execute_backtest(
    request: BacktestRequest,
    settings: APISettings,
) -> BacktestResponse:
    """Run a chronological historical portfolio backtest."""

    symbols = validate_market_request(
        request.symbols,
        request.start,
        request.end,
        settings,
    )

    benchmark_symbol = (
        validate_symbol(request.benchmark_symbol) if request.benchmark_symbol is not None else None
    )

    constraints = PortfolioConstraints(
        min_weight=request.constraints.min_weight,
        max_weight=request.constraints.max_weight,
    )

    constraints.validate_feasibility(len(symbols))

    custom_weights = resolve_backtest_weights(
        request,
        symbols,
        constraints,
    )

    config = BacktestConfig(
        method=request.method,
        initial_capital=request.initial_capital,
        window_type=request.window_type,
        lookback=request.lookback,
        min_training_observations=request.min_training_observations,
        rebalance_frequency=request.rebalance_frequency,
        transaction_cost_bps=request.transaction_cost_bps,
        charge_initial_allocation=request.charge_initial_allocation,
        execution_delay=request.execution_delay,
        periods_per_year=request.periods_per_year,
        annual_risk_free_rate=request.annual_risk_free_rate,
        confidence_level=request.confidence_level,
        constraints=constraints,
        expected_return_method=request.expected_return_method,
        exponential_span=request.exponential_span,
        target_return=request.target_return,
        price_field=request.price_field,
    )

    validate_fallback_policy(
        request.fallback_policy,
        config,
    )

    prices = get_price_matrix(
        symbols=symbols,
        start=request.start,
        end=request.end,
        price_field=config.price_field,
    )

    if len(prices) < config.minimum_price_observations:
        raise InsufficientDataError("Insufficient historical observations for backtesting.")

    config.validate_workload(
        len(symbols),
        len(prices),
    )

    benchmark_prices = None

    if benchmark_symbol is not None:
        if benchmark_symbol in prices.columns:
            benchmark_prices = prices[benchmark_symbol]

        else:
            benchmark_matrix = get_price_matrix(
                symbols=[benchmark_symbol],
                start=request.start,
                end=request.end,
                price_field=config.price_field,
            )

            benchmark_prices = benchmark_matrix[benchmark_symbol]

    result = run_backtest(
        prices=prices,
        config=config,
        custom_weights=custom_weights,
        benchmark_prices=benchmark_prices,
        benchmark_name=benchmark_symbol,
        fallback_policy=request.fallback_policy,
    )

    normalized_configuration = request.model_copy(
        update={
            "symbols": symbols,
            "benchmark_symbol": benchmark_symbol,
            "custom_weights": (
                to_json_safe(custom_weights.to_dict()) if custom_weights is not None else None
            ),
        }
    )

    return BacktestResponse(
        configuration=normalized_configuration,
        details=(serialize_backtest_details(result) if request.include_details else None),
        symbols=list(result.assets),
        benchmark_symbol=benchmark_symbol,
        summary=BacktestSummary.model_validate(to_json_safe(result.summary())),
        performance=serialize_portfolio_matrix(result.performance_frame()),
    )
