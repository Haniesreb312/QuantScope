"""Unified portfolio Monte Carlo simulation service."""

from dataclasses import dataclass
from datetime import date
from secrets import randbits

import numpy as np
import pandas as pd

from quantscope.analytics.exceptions import (
    AnalyticsError,
    MarketDataNotFoundError,
)
from quantscope.analytics.market_data import get_price_matrix
from quantscope.portfolio.allocation import (
    create_equal_weight_portfolio,
)
from quantscope.portfolio.exceptions import PortfolioError
from quantscope.portfolio.service import (
    PortfolioAnalysisResult,
    PortfolioConfig,
    analyze_portfolio,
)
from quantscope.simulation.bootstrap import (
    calibrate_historical_bootstrap,
    generate_bootstrap_return_batch,
)
from quantscope.simulation.config import SimulationConfig
from quantscope.simulation.exceptions import (
    SimulationCalculationError,
    SimulationValidationError,
)
from quantscope.simulation.gbm import calibrate_gbm
from quantscope.simulation.multivariate import (
    generate_gbm_return_batch,
)
from quantscope.simulation.portfolio import (
    calculate_portfolio_wealth_batch,
)
from quantscope.simulation.random import create_random_generator
from quantscope.simulation.risk import (
    SimulationRisk,
    analyze_simulation_risk,
)
from quantscope.simulation.scenarios import (
    BASELINE_SCENARIO,
    SimulationScenario,
    apply_bootstrap_scenario,
    apply_gbm_scenario,
    validate_scenario,
)
from quantscope.simulation.statistics import (
    SimulationStatistics,
    analyze_simulation_statistics,
)
from quantscope.simulation.validation import (
    validate_simulation_config,
    validate_simulation_prices,
    validate_simulation_weights,
)


@dataclass(frozen=True, slots=True)
class SimulationResult:
    """Complete result of a portfolio Monte Carlo experiment."""

    config: SimulationConfig
    scenario: SimulationScenario

    assets: tuple[str, ...]
    weights: pd.Series
    capital_allocations: pd.Series

    historical_start: object
    historical_end: object
    historical_price_observations: int
    historical_return_observations: int

    effective_seed: int
    effective_batch_size: int
    batch_count: int

    wealth_paths: np.ndarray

    statistics: SimulationStatistics
    risk: SimulationRisk

    portfolio_analysis: PortfolioAnalysisResult | None

    @property
    def asset_count(self) -> int:
        """Return the number of simulated assets."""
        return len(self.assets)

    @property
    def simulation_count(self) -> int:
        """Return the number of completed simulation paths."""
        return self.wealth_paths.shape[0]

    @property
    def horizon(self) -> int:
        """Return the number of simulated return periods."""
        return self.wealth_paths.shape[1] - 1

    @property
    def wealth_memory_bytes(self) -> int:
        """Return the memory occupied by the retained wealth matrix."""
        return self.wealth_paths.nbytes

    @property
    def generated_asset_observations(self) -> int:
        """Return the number of simulated asset return observations."""
        return self.simulation_count * self.horizon * self.asset_count


def _resolve_portfolio_weights(
    prices: pd.DataFrame,
    config: SimulationConfig,
    weights: pd.Series | None,
    portfolio_config: PortfolioConfig | None,
) -> tuple[pd.Series, PortfolioAnalysisResult | None]:
    """Resolve equal, explicitly supplied, or optimized portfolio weights."""
    assets = prices.columns.tolist()

    if portfolio_config is not None:
        if not isinstance(portfolio_config, PortfolioConfig):
            raise SimulationValidationError("Expected a PortfolioConfig instance.")

        if weights is not None:
            raise SimulationValidationError(
                "Provide explicit weights or a portfolio configuration, not both."
            )

        if portfolio_config.method == "custom_weight":
            raise SimulationValidationError("Use the weights argument for custom allocations.")

        if portfolio_config.periods_per_year != config.periods_per_year:
            raise SimulationValidationError("Portfolio and simulation frequencies must match.")

        if portfolio_config.price_field != config.price_field:
            raise SimulationValidationError("Portfolio and simulation price fields must match.")

        try:
            analysis = analyze_portfolio(
                prices,
                config=portfolio_config,
            )

        except PortfolioError as exc:
            raise SimulationCalculationError(f"Portfolio allocation failed: {exc}") from exc

        resolved = validate_simulation_weights(
            analysis.weights,
            assets,
        )

        return resolved, analysis

    if weights is None:
        try:
            weights = create_equal_weight_portfolio(assets)

        except PortfolioError as exc:
            raise SimulationValidationError(str(exc)) from exc

    resolved = validate_simulation_weights(
        weights,
        assets,
    )

    return resolved, None


def simulate_portfolio(
    prices: pd.DataFrame,
    config: SimulationConfig | None = None,
    weights: pd.Series | None = None,
    scenario: SimulationScenario | None = None,
    portfolio_config: PortfolioConfig | None = None,
) -> SimulationResult:
    """Execute a complete portfolio Monte Carlo simulation.

    Historical observations are assumed to be equally spaced.

    Explicit weights and portfolio optimization configuration
    are mutually exclusive.

    If neither is supplied, equal weights are used.

    Portfolio optimization is performed on historical calibration
    data before simulation. PortfolioConfig governs historical
    allocation analysis, while SimulationConfig governs future
    simulated wealth.

    No database writes are performed.
    """
    if config is None:
        config = SimulationConfig()

    config = validate_simulation_config(config)

    if scenario is None:
        scenario = BASELINE_SCENARIO

    scenario = validate_scenario(scenario)

    prices = validate_simulation_prices(prices)

    assets = prices.columns.tolist()

    config.validate_asset_count(len(assets))

    batch_size = config.effective_batch_size(len(assets))

    resolved_weights, portfolio_analysis = _resolve_portfolio_weights(
        prices,
        config,
        weights,
        portfolio_config,
    )

    # Apply the same negligible weight reconciliation
    # used by the wealth compounding module.
    resolved_weights = resolved_weights / resolved_weights.sum()

    resolved_weights.name = "weight"

    capital_allocations = resolved_weights * config.initial_capital

    capital_allocations.name = "capital_allocation"

    if not np.isfinite(capital_allocations.to_numpy()).all():
        raise SimulationCalculationError("Capital allocations contain nonfinite values.")

    if config.method == "gbm":
        calibration = calibrate_gbm(
            prices,
            config,
        )

        model = apply_gbm_scenario(
            calibration,
            config,
            scenario,
        )

        generate_batch = generate_gbm_return_batch

    else:
        bootstrap = calibrate_historical_bootstrap(
            prices,
            config,
        )

        model = apply_bootstrap_scenario(
            bootstrap,
            config,
            scenario,
        )

        generate_batch = generate_bootstrap_return_batch

    if model.assets != tuple(assets):
        raise SimulationCalculationError("Simulation model asset order is inconsistent.")

    effective_seed = config.seed if config.seed is not None else randbits(64)

    generator = create_random_generator(effective_seed)

    wealth = np.empty(
        config.wealth_shape,
        dtype=np.float64,
    )

    completed = 0
    batch_count = 0

    while completed < config.num_simulations:
        current_batch = min(
            batch_size,
            config.num_simulations - completed,
        )

        gross = generate_batch(
            model,
            config,
            generator,
            current_batch,
        )

        batch_wealth = calculate_portfolio_wealth_batch(
            gross,
            resolved_weights,
            assets,
            config,
        )

        stop = completed + current_batch

        expected_shape = (
            current_batch,
            config.horizon + 1,
        )

        if batch_wealth.shape != expected_shape:
            raise SimulationCalculationError("Generated wealth batch dimensions are invalid.")

        wealth[completed:stop] = batch_wealth

        completed = stop
        batch_count += 1

        # Release batch arrays before generating the next batch.
        del gross, batch_wealth

    statistics = analyze_simulation_statistics(
        wealth,
        config,
    )

    risk = analyze_simulation_risk(
        wealth,
        config,
    )

    wealth.setflags(write=False)

    return SimulationResult(
        config=config,
        scenario=scenario,
        assets=tuple(assets),
        weights=resolved_weights,
        capital_allocations=capital_allocations,
        historical_start=prices.index[0],
        historical_end=prices.index[-1],
        historical_price_observations=len(prices),
        historical_return_observations=len(prices) - 1,
        effective_seed=effective_seed,
        effective_batch_size=batch_size,
        batch_count=batch_count,
        wealth_paths=wealth,
        statistics=statistics,
        risk=risk,
        portfolio_analysis=portfolio_analysis,
    )


def simulate_market_portfolio(
    symbols: list[str],
    start: date,
    end: date,
    config: SimulationConfig | None = None,
    weights: pd.Series | None = None,
    scenario: SimulationScenario | None = None,
    portfolio_config: PortfolioConfig | None = None,
) -> SimulationResult:
    """Retrieve historical market prices and execute a simulation.

    The historical start date is inclusive.
    The historical end date is exclusive.

    Historical prices are retrieved once per simulation request.
    """
    if config is None:
        config = SimulationConfig()

    config = validate_simulation_config(config)

    if scenario is not None:
        validate_scenario(scenario)

    try:
        prices = get_price_matrix(
            symbols,
            start,
            end,
            price_field=config.price_field,
        )

    except MarketDataNotFoundError as exc:
        raise SimulationValidationError(str(exc)) from exc

    except AnalyticsError as exc:
        raise SimulationCalculationError(f"Historical market data retrieval failed: {exc}") from exc

    return simulate_portfolio(
        prices=prices,
        config=config,
        weights=weights,
        scenario=scenario,
        portfolio_config=portfolio_config,
    )
