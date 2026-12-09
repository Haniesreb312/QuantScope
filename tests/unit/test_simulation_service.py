"""Tests for the unified Monte Carlo simulation service."""

from dataclasses import FrozenInstanceError, replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from quantscope.analytics.exceptions import (
    AnalyticsCalculationError,
    MarketDataNotFoundError,
)
from quantscope.portfolio.exceptions import PortfolioOptimizationError
from quantscope.portfolio.service import PortfolioConfig
from quantscope.simulation.config import SimulationConfig
from quantscope.simulation.exceptions import (
    SimulationCalculationError,
    SimulationResourceError,
    SimulationValidationError,
)
from quantscope.simulation.scenarios import (
    BASELINE_SCENARIO,
    SimulationScenario,
    get_predefined_scenario,
)
from quantscope.simulation.service import (
    SimulationResult,
    simulate_market_portfolio,
    simulate_portfolio,
)

ASSETS = ["AAPL", "MSFT", "SPY"]

METHODS = [
    "gbm",
    "historical_bootstrap",
]

STRATEGIES = [
    "constant_weight",
    "buy_and_hold",
]


@pytest.fixture
def prices():
    returns = np.array(
        [
            [0.02, 0.01, -0.01],
            [-0.01, 0.03, 0.02],
            [0.03, -0.01, 0.01],
            [0.01, 0.02, 0.03],
            [-0.02, -0.01, 0.01],
            [0.04, 0.01, -0.02],
            [0.01, 0.03, 0.02],
            [0.02, -0.02, 0.04],
        ],
        dtype=np.float64,
    )

    growth = np.vstack(
        [
            np.ones(3),
            np.cumprod(
                1.0 + returns,
                axis=0,
            ),
        ]
    )

    return pd.DataFrame(
        growth * [100.0, 200.0, 400.0],
        index=pd.date_range(
            "2024-01-02",
            periods=9,
        ),
        columns=ASSETS,
    )


@pytest.fixture
def config():
    return SimulationConfig(
        num_simulations=101,
        horizon=20,
        initial_capital=10_000.0,
        batch_size=25,
        seed=42,
        target_return=0.10,
    )


@pytest.fixture
def weights():
    return pd.Series(
        [0.5, 0.3, 0.2],
        index=ASSETS,
    )


@pytest.fixture
def result(prices, config):
    return simulate_portfolio(
        prices,
        config,
    )


class TestSimulationResult:
    def test_result_type(self, result):
        assert isinstance(
            result,
            SimulationResult,
        )

    def test_immutable_result(self, result):
        with pytest.raises(FrozenInstanceError):
            result.batch_count = 100

    def test_configuration(self, result, config):
        assert result.config is config

    def test_default_scenario(self, result):
        assert result.scenario is BASELINE_SCENARIO

    def test_asset_count(self, result):
        assert result.asset_count == 3

    def test_asset_order(self, result):
        assert result.assets == tuple(ASSETS)

    def test_simulation_count(self, result):
        assert result.simulation_count == 101

    def test_horizon(self, result):
        assert result.horizon == 20

    def test_historical_counts(self, result):
        assert result.historical_price_observations == 9
        assert result.historical_return_observations == 8

    def test_historical_dates(self, result, prices):
        assert result.historical_start == prices.index[0]
        assert result.historical_end == prices.index[-1]

    def test_equal_weights(self, result):
        np.testing.assert_allclose(
            result.weights,
            [1 / 3, 1 / 3, 1 / 3],
        )

    def test_weight_alignment(self, result):
        assert result.weights.index.tolist() == ASSETS

    def test_capital_allocations(self, result):
        assert result.capital_allocations.sum() == (pytest.approx(10_000.0))

        np.testing.assert_allclose(
            result.capital_allocations,
            result.weights * 10_000.0,
        )

    def test_effective_seed(self, result):
        assert result.effective_seed == 42

    def test_effective_batch_size(self, result):
        assert result.effective_batch_size == 25

    def test_partial_final_batch(self, result):
        assert result.batch_count == 5

    def test_wealth_shape(self, result):
        assert result.wealth_paths.shape == (
            101,
            21,
        )

    def test_wealth_memory(self, result):
        assert result.wealth_memory_bytes == (101 * 21 * 8)

    def test_generated_asset_observations(self, result):
        assert result.generated_asset_observations == (101 * 20 * 3)

    def test_readonly_wealth(self, result):
        assert not result.wealth_paths.flags.writeable

    def test_no_default_optimization(self, result):
        assert result.portfolio_analysis is None


class TestSimulationPipeline:
    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_complete_pipeline(
        self,
        prices,
        config,
        method,
        strategy,
    ):
        current = replace(
            config,
            method=method,
            strategy=strategy,
        )

        result = simulate_portfolio(
            prices,
            current,
        )

        wealth = result.wealth_paths

        assert wealth.shape == current.wealth_shape
        assert np.isfinite(wealth).all()
        assert (wealth > 0.0).all()

        np.testing.assert_array_equal(
            wealth[:, 0],
            np.full(
                current.num_simulations,
                current.initial_capital,
            ),
        )

        assert result.statistics.simulation_count == current.num_simulations

        assert result.risk.simulation_count == current.num_simulations

        assert result.statistics.horizon == current.horizon

        np.testing.assert_array_equal(
            result.statistics.terminal_wealth,
            wealth[:, -1],
        )

        assert result.risk.expected_shortfall >= (result.risk.value_at_risk - 1e-12)

    @pytest.mark.parametrize("method", METHODS)
    def test_custom_weights(
        self,
        prices,
        config,
        weights,
        method,
    ):
        config = replace(
            config,
            method=method,
        )

        result = simulate_portfolio(
            prices,
            config,
            weights=weights,
        )

        np.testing.assert_allclose(
            result.weights,
            weights,
        )

        assert result.portfolio_analysis is None

    def test_reordered_weights(
        self,
        prices,
        config,
        weights,
    ):
        result = simulate_portfolio(
            prices,
            config,
            weights=weights.loc[["SPY", "AAPL", "MSFT"]],
        )

        assert result.weights.index.tolist() == ASSETS

        np.testing.assert_allclose(
            result.weights,
            weights,
        )

    @pytest.mark.parametrize("method", METHODS)
    def test_reproducibility(
        self,
        prices,
        config,
        method,
    ):
        config = replace(
            config,
            method=method,
        )

        first = simulate_portfolio(
            prices,
            config,
        )

        second = simulate_portfolio(
            prices,
            config,
        )

        np.testing.assert_array_equal(
            first.wealth_paths,
            second.wealth_paths,
        )

    @pytest.mark.parametrize("method", METHODS)
    def test_unseeded_reproduction(
        self,
        prices,
        config,
        method,
    ):
        unseeded = replace(
            config,
            seed=None,
            method=method,
        )

        first = simulate_portfolio(
            prices,
            unseeded,
        )

        assert first.config.seed is None

        assert 0 <= first.effective_seed <= 2**64 - 1

        reproduced = simulate_portfolio(
            prices,
            replace(
                unseeded,
                seed=first.effective_seed,
            ),
        )

        np.testing.assert_array_equal(
            first.wealth_paths,
            reproduced.wealth_paths,
        )

    @pytest.mark.parametrize("method", METHODS)
    def test_different_seeds(
        self,
        prices,
        config,
        method,
    ):
        current = replace(
            config,
            method=method,
        )

        first = simulate_portfolio(
            prices,
            current,
        )

        second = simulate_portfolio(
            prices,
            replace(current, seed=123),
        )

        assert not np.array_equal(
            first.wealth_paths,
            second.wealth_paths,
        )

    @pytest.mark.parametrize("method", METHODS)
    def test_batch_size_consistency(
        self,
        prices,
        config,
        method,
    ):
        current = replace(
            config,
            method=method,
        )

        first = simulate_portfolio(
            prices,
            current,
        )

        second = simulate_portfolio(
            prices,
            replace(current, batch_size=10),
        )

        np.testing.assert_allclose(
            first.wealth_paths,
            second.wealth_paths,
            rtol=1e-12,
            atol=1e-8,
        )

    def test_inputs_not_modified(
        self,
        prices,
        config,
        weights,
    ):
        original_prices = prices.copy()
        original_weights = weights.copy()

        simulate_portfolio(
            prices,
            config,
            weights=weights,
        )

        pd.testing.assert_frame_equal(
            prices,
            original_prices,
        )

        pd.testing.assert_series_equal(
            weights,
            original_weights,
        )

    @pytest.mark.parametrize("method", METHODS)
    def test_constant_price_assets(
        self,
        config,
        method,
    ):
        prices = pd.DataFrame({"A": [100.0] * 5})

        result = simulate_portfolio(
            prices,
            replace(config, method=method),
        )

        np.testing.assert_allclose(
            result.wealth_paths,
            config.initial_capital,
            rtol=1e-12,
        )

        assert result.risk.value_at_risk == 0.0
        assert result.risk.expected_shortfall == 0.0

    def test_single_path(self, prices, config):
        result = simulate_portfolio(
            prices,
            replace(
                config,
                num_simulations=1,
            ),
        )

        assert result.simulation_count == 1
        assert result.batch_count == 1
        assert result.effective_batch_size == 1
        assert result.statistics.wealth_standard_error is None

    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_single_asset(
        self,
        prices,
        config,
        method,
        strategy,
    ):
        result = simulate_portfolio(
            prices[["AAPL"]],
            replace(
                config,
                method=method,
                strategy=strategy,
            ),
        )

        assert result.asset_count == 1
        assert result.weights.iloc[0] == 1.0

    def test_default_configuration(self, prices):
        result = simulate_portfolio(
            prices[["AAPL"]],
        )

        assert result.simulation_count == 10_000
        assert result.horizon == 252
        assert result.config.method == "gbm"


class TestScenarioIntegration:
    @pytest.mark.parametrize("method", METHODS)
    def test_predefined_scenario(
        self,
        prices,
        config,
        method,
    ):
        scenario = get_predefined_scenario("severe_stress")

        result = simulate_portfolio(
            prices,
            replace(config, method=method),
            scenario=scenario,
        )

        assert result.scenario is scenario
        assert np.isfinite(result.wealth_paths).all()

    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_drift_sensitivity(
        self,
        prices,
        config,
        method,
        strategy,
    ):
        current = replace(
            config,
            method=method,
            strategy=strategy,
        )

        baseline = simulate_portfolio(
            prices,
            current,
        )

        stressed = simulate_portfolio(
            prices,
            current,
            scenario=SimulationScenario(
                name="drift_stress",
                annual_log_drift_adjustment=-0.20,
            ),
        )

        expected = baseline.wealth_paths * np.exp(
            -0.20 * np.arange(current.horizon + 1) / current.periods_per_year
        )

        np.testing.assert_allclose(
            stressed.wealth_paths,
            expected,
            rtol=1e-10,
            atol=1e-8,
        )

    @pytest.mark.parametrize("method", METHODS)
    def test_zero_volatility_scenario(
        self,
        prices,
        config,
        method,
    ):
        result = simulate_portfolio(
            prices,
            replace(config, method=method),
            scenario=SimulationScenario(
                name="deterministic",
                volatility_multiplier=0.0,
            ),
        )

        np.testing.assert_allclose(
            result.wealth_paths,
            np.broadcast_to(
                result.wealth_paths[:1],
                result.wealth_paths.shape,
            ),
            rtol=1e-12,
        )


class TestPortfolioOptimizationIntegration:
    @pytest.mark.parametrize(
        "method",
        [
            "equal_weight",
            "minimum_variance",
            "maximum_sharpe",
        ],
    )
    def test_optimized_allocations(
        self,
        prices,
        config,
        method,
    ):
        portfolio = PortfolioConfig(
            method=method,
            include_frontier=False,
        )

        result = simulate_portfolio(
            prices,
            config,
            portfolio_config=portfolio,
        )

        assert result.portfolio_analysis is not None

        np.testing.assert_allclose(
            result.weights,
            result.portfolio_analysis.weights,
            atol=1e-10,
        )

        assert result.weights.sum() == pytest.approx(1.0)

        assert (result.weights >= 0.0).all()

    def test_target_return_optimization(
        self,
        prices,
        config,
    ):
        target = float(prices.pct_change().iloc[1:].mean().mean() * config.periods_per_year)

        portfolio = PortfolioConfig(
            method="target_return",
            target_return=target,
            include_frontier=False,
        )

        result = simulate_portfolio(
            prices,
            config,
            portfolio_config=portfolio,
        )

        assert result.portfolio_analysis is not None

        assert result.portfolio_analysis.expected_portfolio_return == pytest.approx(
            target, abs=1e-8
        )

    def test_allocation_conflict(
        self,
        prices,
        config,
        weights,
    ):
        with pytest.raises(SimulationValidationError):
            simulate_portfolio(
                prices,
                config,
                weights=weights,
                portfolio_config=PortfolioConfig(),
            )

    def test_invalid_portfolio_config(
        self,
        prices,
        config,
    ):
        with pytest.raises(SimulationValidationError):
            simulate_portfolio(
                prices,
                config,
                portfolio_config={},
            )

    def test_custom_method_requires_weights_argument(
        self,
        prices,
        config,
    ):
        with pytest.raises(SimulationValidationError):
            simulate_portfolio(
                prices,
                config,
                portfolio_config=PortfolioConfig(
                    method="custom_weight",
                ),
            )

    def test_frequency_mismatch(
        self,
        prices,
        config,
    ):
        with pytest.raises(SimulationValidationError):
            simulate_portfolio(
                prices,
                config,
                portfolio_config=PortfolioConfig(
                    periods_per_year=12,
                ),
            )

    def test_price_field_mismatch(
        self,
        prices,
        config,
    ):
        with pytest.raises(SimulationValidationError):
            simulate_portfolio(
                prices,
                config,
                portfolio_config=PortfolioConfig(
                    price_field="close",
                ),
            )

    def test_optimization_failure(
        self,
        prices,
        config,
        monkeypatch,
    ):
        def fail(*args, **kwargs):
            raise PortfolioOptimizationError("Synthetic optimization failure.")

        monkeypatch.setattr(
            "quantscope.simulation.service.analyze_portfolio",
            fail,
        )

        with pytest.raises(SimulationCalculationError):
            simulate_portfolio(
                prices,
                config,
                portfolio_config=PortfolioConfig(
                    method="minimum_variance",
                ),
            )


class TestServiceValidation:
    def test_invalid_configuration(self, prices):
        with pytest.raises(SimulationValidationError):
            simulate_portfolio(
                prices,
                config={},
            )

    def test_invalid_scenario(self, prices, config):
        with pytest.raises(SimulationValidationError):
            simulate_portfolio(
                prices,
                config,
                scenario="baseline",
            )

    def test_invalid_prices(self, config):
        with pytest.raises(SimulationValidationError):
            simulate_portfolio(
                [100.0, 105.0, 110.0],
                config,
            )

    def test_insufficient_prices(self, prices, config):
        with pytest.raises(SimulationValidationError):
            simulate_portfolio(
                prices.iloc[:2],
                config,
            )

    def test_invalid_weights(self, prices, config):
        weights = pd.Series(
            [0.1, 0.2, 0.3],
            index=ASSETS,
        )

        with pytest.raises(SimulationValidationError):
            simulate_portfolio(
                prices,
                config,
                weights=weights,
            )

    def test_missing_weight_asset(
        self,
        prices,
        config,
    ):
        weights = pd.Series(
            [0.5, 0.5],
            index=["AAPL", "MSFT"],
        )

        with pytest.raises(SimulationValidationError):
            simulate_portfolio(
                prices,
                config,
                weights=weights,
            )

    def test_resource_limit(self):
        prices = pd.DataFrame(
            np.ones((3, 100)),
            columns=[f"ASSET_{i}" for i in range(100)],
        )

        with pytest.raises(SimulationResourceError):
            simulate_portfolio(
                prices,
                SimulationConfig(),
            )

    def test_invalid_generated_batch(
        self,
        prices,
        config,
        monkeypatch,
    ):
        def invalid(*args, **kwargs):
            return np.ones((1, 1))

        monkeypatch.setattr(
            "quantscope.simulation.service.calculate_portfolio_wealth_batch",
            invalid,
        )

        with pytest.raises(SimulationCalculationError):
            simulate_portfolio(
                prices,
                config,
            )


class TestMarketSimulation:
    def test_market_retrieval(
        self,
        prices,
        config,
        monkeypatch,
    ):
        calls = []

        def retrieve(symbols, start, end, price_field):
            calls.append((symbols, start, end, price_field))

            return prices

        monkeypatch.setattr(
            "quantscope.simulation.service.get_price_matrix",
            retrieve,
        )

        start = date(2024, 1, 1)
        end = date(2024, 2, 1)

        result = simulate_market_portfolio(
            ASSETS,
            start,
            end,
            config,
        )

        assert calls == [
            (
                ASSETS,
                start,
                end,
                "adjusted_close",
            )
        ]

        assert result.asset_count == 3

    def test_market_and_direct_equivalence(
        self,
        prices,
        config,
        monkeypatch,
    ):
        monkeypatch.setattr(
            "quantscope.simulation.service.get_price_matrix",
            lambda *args, **kwargs: prices,
        )

        direct = simulate_portfolio(
            prices,
            config,
        )

        market = simulate_market_portfolio(
            ASSETS,
            date(2024, 1, 1),
            date(2024, 2, 1),
            config,
        )

        np.testing.assert_array_equal(
            direct.wealth_paths,
            market.wealth_paths,
        )

    def test_close_price_field(
        self,
        prices,
        config,
        monkeypatch,
    ):
        def retrieve(*args, **kwargs):
            assert kwargs["price_field"] == "close"
            return prices

        monkeypatch.setattr(
            "quantscope.simulation.service.get_price_matrix",
            retrieve,
        )

        result = simulate_market_portfolio(
            ASSETS,
            date(2024, 1, 1),
            date(2024, 2, 1),
            replace(config, price_field="close"),
        )

        assert result.config.price_field == "close"

    def test_default_market_configuration(
        self,
        prices,
        monkeypatch,
    ):
        monkeypatch.setattr(
            "quantscope.simulation.service.get_price_matrix",
            lambda *args, **kwargs: prices[["AAPL"]],
        )

        result = simulate_market_portfolio(
            ["AAPL"],
            date(2024, 1, 1),
            date(2024, 2, 1),
        )

        assert result.simulation_count == 10_000

    def test_market_data_not_found(
        self,
        config,
        monkeypatch,
    ):
        def fail(*args, **kwargs):
            raise MarketDataNotFoundError("Missing historical data.")

        monkeypatch.setattr(
            "quantscope.simulation.service.get_price_matrix",
            fail,
        )

        with pytest.raises(SimulationValidationError):
            simulate_market_portfolio(
                ASSETS,
                date(2024, 1, 1),
                date(2024, 2, 1),
                config,
            )

    def test_market_retrieval_failure(
        self,
        config,
        monkeypatch,
    ):
        def fail(*args, **kwargs):
            raise AnalyticsCalculationError("Synthetic database failure.")

        monkeypatch.setattr(
            "quantscope.simulation.service.get_price_matrix",
            fail,
        )

        with pytest.raises(SimulationCalculationError):
            simulate_market_portfolio(
                ASSETS,
                date(2024, 1, 1),
                date(2024, 2, 1),
                config,
            )

    def test_invalid_market_configuration(self):
        with pytest.raises(SimulationValidationError):
            simulate_market_portfolio(
                ASSETS,
                date(2024, 1, 1),
                date(2024, 2, 1),
                config={},
            )

    def test_invalid_market_scenario(self, config):
        with pytest.raises(SimulationValidationError):
            simulate_market_portfolio(
                ASSETS,
                date(2024, 1, 1),
                date(2024, 2, 1),
                config,
                scenario={},
            )
