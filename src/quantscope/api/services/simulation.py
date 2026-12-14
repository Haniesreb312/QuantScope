"""Application-facing Monte Carlo simulation service."""

import numpy as np
import pandas as pd

from quantscope.analytics.market_data import get_price_matrix
from quantscope.api.config import APISettings
from quantscope.api.dependencies import (
    validate_market_request,
    validate_symbol,
)
from quantscope.api.errors import APIError
from quantscope.api.schemas.simulation import (
    HistogramBin,
    SimulationRequest,
    SimulationResponse,
    SimulationRiskResponse,
    SimulationScenarioResponse,
    SimulationStatisticsResponse,
)
from quantscope.api.serialization import to_json_safe
from quantscope.api.services.portfolio import (
    serialize_portfolio_matrix,
)
from quantscope.portfolio.constraints import PortfolioConstraints
from quantscope.portfolio.service import PortfolioConfig
from quantscope.simulation.config import SimulationConfig
from quantscope.simulation.scenarios import (
    SimulationScenario,
    get_predefined_scenario,
)
from quantscope.simulation.service import simulate_portfolio
from quantscope.simulation.validation import (
    validate_simulation_weights,
)


def resolve_weights(
    request: SimulationRequest,
    symbols: list[str],
) -> pd.Series | None:
    """Normalize and validate explicitly supplied allocations."""

    if request.weights is None:
        return None

    if request.allocation is not None:
        raise APIError(
            422,
            "validation_error",
            "Provide explicit weights or an allocation method, not both.",
        )

    weights = {}

    for symbol, weight in request.weights.items():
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
            "Simulation weights must match requested assets.",
        )

    series = pd.Series(
        weights,
        dtype="float64",
    ).reindex(symbols)

    return validate_simulation_weights(
        series,
        symbols,
    )


def resolve_scenario(
    request: SimulationRequest,
) -> SimulationScenario:
    """Resolve predefined or explicitly supplied stress assumptions."""

    if request.custom_scenario is None:
        return get_predefined_scenario(request.scenario)

    if request.scenario != "baseline":
        raise APIError(
            422,
            "validation_error",
            "Do not combine a predefined stress scenario with custom assumptions.",
        )

    return SimulationScenario(**request.custom_scenario.model_dump())


def resolve_allocation(
    request: SimulationRequest,
    symbols: list[str],
) -> PortfolioConfig | None:
    """Construct an optional historical portfolio optimization configuration."""

    allocation = request.allocation

    if allocation is None:
        return None

    constraints = PortfolioConstraints(
        min_weight=allocation.constraints.min_weight,
        max_weight=allocation.constraints.max_weight,
    )

    constraints.validate_feasibility(len(symbols))

    return PortfolioConfig(
        method=allocation.method,
        strategy=request.strategy,
        initial_capital=request.initial_capital,
        periods_per_year=request.periods_per_year,
        annual_risk_free_rate=allocation.annual_risk_free_rate,
        confidence_level=request.confidence_level,
        expected_return_method=allocation.expected_return_method,
        exponential_span=allocation.exponential_span,
        constraints=constraints,
        target_return=allocation.target_return,
        include_frontier=False,
        price_field=request.price_field,
    )


def create_terminal_histogram(
    terminal_wealth: np.ndarray,
    bins: int,
) -> list[HistogramBin]:
    """Summarize terminal wealth without transmitting every path."""

    counts, edges = np.histogram(
        terminal_wealth,
        bins=bins,
    )

    return [
        HistogramBin(
            lower=float(edges[index]),
            upper=float(edges[index + 1]),
            count=int(count),
        )
        for index, count in enumerate(counts)
    ]


def execute_simulation(
    request: SimulationRequest,
    settings: APISettings,
) -> SimulationResponse:
    """Calibrate and execute a historical Monte Carlo experiment."""

    symbols = validate_market_request(
        request.symbols,
        request.start,
        request.end,
        settings,
    )

    if request.num_simulations > settings.max_simulation_paths:
        raise APIError(
            422,
            "workload_limit_exceeded",
            "Requested simulation count exceeds the API limit.",
        )

    if request.horizon > settings.max_simulation_horizon:
        raise APIError(
            422,
            "workload_limit_exceeded",
            "Requested simulation horizon exceeds the API limit.",
        )

    config = SimulationConfig(
        method=request.method,
        strategy=request.strategy,
        num_simulations=request.num_simulations,
        horizon=request.horizon,
        periods_per_year=request.periods_per_year,
        initial_capital=request.initial_capital,
        confidence_level=request.confidence_level,
        target_return=request.target_return,
        seed=int(request.seed) if request.seed is not None else None,
        batch_size=request.batch_size,
        price_field=request.price_field,
    )

    config.validate_asset_count(len(symbols))

    weights = resolve_weights(
        request,
        symbols,
    )

    scenario = resolve_scenario(request)

    portfolio_config = resolve_allocation(
        request,
        symbols,
    )

    prices = get_price_matrix(
        symbols=symbols,
        start=request.start,
        end=request.end,
        price_field=config.price_field,
    )

    result = simulate_portfolio(
        prices=prices,
        config=config,
        weights=weights,
        scenario=scenario,
        portfolio_config=portfolio_config,
    )

    statistics = SimulationStatisticsResponse.model_validate(
        result.statistics,
        from_attributes=True,
    )

    risk = SimulationRiskResponse.model_validate(
        result.risk,
        from_attributes=True,
    )

    scenario_response = SimulationScenarioResponse.model_validate(
        result.scenario,
        from_attributes=True,
    )

    allocation_method = "equal_weight"

    if weights is not None:
        allocation_method = "custom_weight"

    elif portfolio_config is not None:
        allocation_method = portfolio_config.method

    return SimulationResponse(
        symbols=list(result.assets),
        start=request.start,
        end=request.end,
        historical_start=pd.Timestamp(result.historical_start).date(),
        historical_end=pd.Timestamp(result.historical_end).date(),
        historical_price_observations=result.historical_price_observations,
        historical_return_observations=result.historical_return_observations,
        method=config.method,
        strategy=config.strategy,
        price_field=config.price_field,
        allocation_method=allocation_method,
        weights=to_json_safe(result.weights.to_dict()),
        capital_allocations=to_json_safe(result.capital_allocations.to_dict()),
        asset_count=result.asset_count,
        simulation_count=result.simulation_count,
        horizon=result.horizon,
        horizon_years=config.horizon_years,
        periods_per_year=config.periods_per_year,
        initial_capital=config.initial_capital,
        target_return=config.target_return,
        confidence_level=config.confidence_level,
        effective_seed=str(result.effective_seed),
        requested_seed=request.seed,
        effective_batch_size=result.effective_batch_size,
        batch_count=result.batch_count,
        wealth_memory_bytes=result.wealth_memory_bytes,
        generated_asset_observations=result.generated_asset_observations,
        scenario=scenario_response,
        statistics=statistics,
        risk=risk,
        wealth_percentiles=serialize_portfolio_matrix(result.statistics.wealth_percentiles),
        mean_wealth_path=to_json_safe(result.statistics.mean_wealth_path.to_numpy()),
        terminal_wealth_histogram=create_terminal_histogram(
            result.statistics.terminal_wealth,
            request.histogram_bins,
        ),
    )
