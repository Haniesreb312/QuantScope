"""Numerical edge cases for the Monte Carlo simulation pipeline."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from quantscope.simulation.config import SimulationConfig
from quantscope.simulation.exceptions import (
    SimulationCalculationError,
)
from quantscope.simulation.multivariate import (
    CorrelatedReturnModel,
    generate_correlated_log_returns,
    prepare_correlated_model,
)
from quantscope.simulation.random import create_random_generator
from quantscope.simulation.risk import (
    analyze_simulation_risk,
    calculate_simulated_expected_shortfall,
    calculate_simulated_var,
)
from quantscope.simulation.scenarios import SimulationScenario
from quantscope.simulation.service import simulate_portfolio
from quantscope.simulation.statistics import (
    analyze_simulation_statistics,
)

METHODS = [
    "gbm",
    "historical_bootstrap",
]

STRATEGIES = [
    "constant_weight",
    "buy_and_hold",
]


@pytest.fixture
def config():
    return SimulationConfig(
        num_simulations=100,
        horizon=20,
        initial_capital=10_000.0,
        batch_size=25,
        seed=42,
    )


@pytest.fixture
def prices():
    return pd.DataFrame(
        {
            "A": [100.0, 105.0, 103.0, 110.0, 108.0],
            "B": [200.0, 198.0, 205.0, 203.0, 210.0],
        }
    )


class TestDegenerateMarkets:
    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_identical_assets(
        self,
        config,
        method,
        strategy,
    ):
        prices = pd.DataFrame(
            {
                "A": [100.0, 110.0, 105.0, 120.0],
                "B": [100.0, 110.0, 105.0, 120.0],
            }
        )

        current = replace(
            config,
            method=method,
            strategy=strategy,
        )

        combined = simulate_portfolio(
            prices,
            current,
        )

        assert np.isfinite(combined.wealth_paths).all()
        assert (combined.wealth_paths > 0.0).all()

        assert combined.asset_count == 2

    @pytest.mark.parametrize("method", METHODS)
    def test_constant_asset_with_variable_asset(
        self,
        config,
        method,
    ):
        prices = pd.DataFrame(
            {
                "A": [100.0] * 5,
                "B": [200.0, 210.0, 190.0, 220.0, 215.0],
            }
        )

        result = simulate_portfolio(
            prices,
            replace(config, method=method),
        )

        assert np.isfinite(result.wealth_paths).all()
        assert result.statistics.terminal_wealth_std > 0.0

    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_entirely_constant_market(
        self,
        config,
        method,
        strategy,
    ):
        prices = pd.DataFrame({"A": [100.0] * 5})

        result = simulate_portfolio(
            prices,
            replace(
                config,
                method=method,
                strategy=strategy,
            ),
        )

        np.testing.assert_array_equal(
            result.wealth_paths,
            np.full(
                config.wealth_shape,
                config.initial_capital,
            ),
        )

        assert result.statistics.probability_of_break_even == 1.0
        assert result.risk.value_at_risk == 0.0
        assert result.risk.expected_shortfall == 0.0

    @pytest.mark.parametrize("method", METHODS)
    def test_deterministic_growth(
        self,
        config,
        method,
    ):
        prices = pd.DataFrame({"A": 100.0 * np.exp(np.arange(6) * 0.01)})

        result = simulate_portfolio(
            prices,
            replace(config, method=method),
            scenario=SimulationScenario(
                name="deterministic",
                volatility_multiplier=0.0,
            ),
        )

        expected = config.initial_capital * np.exp(np.arange(config.horizon + 1) * 0.01)

        np.testing.assert_allclose(
            result.wealth_paths,
            np.broadcast_to(
                expected,
                config.wealth_shape,
            ),
            rtol=1e-12,
        )


class TestCovarianceEdgeCases:
    def test_perfect_negative_correlation(
        self,
        config,
    ):
        mean = pd.Series(
            [0.0, 0.0],
            index=["A", "B"],
        )

        covariance = pd.DataFrame(
            [
                [0.01, -0.01],
                [-0.01, 0.01],
            ],
            index=["A", "B"],
            columns=["A", "B"],
        )

        model = prepare_correlated_model(
            mean,
            covariance,
        )

        logs = generate_correlated_log_returns(
            model,
            config,
            create_random_generator(42),
            25,
        )

        np.testing.assert_allclose(
            logs[:, :, 0],
            -logs[:, :, 1],
            atol=1e-12,
            rtol=1e-12,
        )

    def test_zero_covariance(self, config):
        model = prepare_correlated_model(
            pd.Series(
                [0.0, 0.0],
                index=["A", "B"],
            ),
            pd.DataFrame(
                np.zeros((2, 2)),
                index=["A", "B"],
                columns=["A", "B"],
            ),
        )

        logs = generate_correlated_log_returns(
            model,
            config,
            create_random_generator(42),
            25,
        )

        np.testing.assert_array_equal(
            logs,
            np.zeros((25, 20, 2)),
        )

    def test_correlated_generation_overflow(
        self,
        config,
    ):
        model = CorrelatedReturnModel(
            assets=("A", "B"),
            periodic_log_mean=np.zeros(2),
            covariance_factor=np.full(
                (2, 2),
                np.finfo(np.float64).max,
            ),
        )

        with pytest.raises(SimulationCalculationError):
            generate_correlated_log_returns(
                model,
                config,
                create_random_generator(42),
                25,
            )


class TestTailRiskEdgeCases:
    def test_repeated_loss_quantiles(self):
        returns = np.array([-0.5, -0.5, -0.2, 0.1, 0.2])

        assert (
            calculate_simulated_var(
                returns,
                0.95,
            )
            == 0.5
        )

        assert (
            calculate_simulated_expected_shortfall(
                returns,
                0.95,
            )
            == 0.5
        )

    def test_fractional_tail_with_ties(self):
        returns = np.array([-0.8, -0.4, -0.4, 0.1, 0.2])

        actual = calculate_simulated_expected_shortfall(
            returns,
            0.5,
        )

        expected = (0.8 + 0.4 + 0.5 * 0.4) / 2.5

        assert actual == pytest.approx(expected)

    def test_extremely_high_confidence(self):
        returns = np.array([-0.9, -0.4, 0.0, 0.5])

        confidence = np.nextafter(
            1.0,
            0.0,
        )

        assert (
            calculate_simulated_var(
                returns,
                confidence,
            )
            == 0.9
        )

        assert (
            calculate_simulated_expected_shortfall(
                returns,
                confidence,
            )
            == 0.9
        )

    def test_extremely_low_confidence(self):
        returns = np.array([-0.9, -0.4, 0.0, 0.5])

        confidence = np.nextafter(
            0.0,
            1.0,
        )

        expected = -returns.mean()

        actual = calculate_simulated_expected_shortfall(
            returns,
            confidence,
        )

        assert actual == pytest.approx(expected)

    def test_negative_tail_risk(self):
        returns = np.array([0.1, 0.2, 0.3, 0.4])

        var = calculate_simulated_var(
            returns,
            0.95,
        )

        es = calculate_simulated_expected_shortfall(
            returns,
            0.95,
        )

        assert var < 0.0
        assert es < 0.0
        assert es >= var


class TestExtremeWealth:
    def test_near_total_loss(self):
        config = SimulationConfig(
            num_simulations=2,
            horizon=1,
            initial_capital=100.0,
        )

        wealth = np.array(
            [
                [100.0, 1e-300],
                [100.0, 200.0],
            ]
        )

        stats = analyze_simulation_statistics(
            wealth,
            config,
        )

        risk = analyze_simulation_risk(
            wealth,
            config,
        )

        assert stats.terminal_returns[0] == -1.0
        assert risk.value_at_risk == 1.0
        assert risk.expected_shortfall == 1.0
        assert risk.worst_maximum_drawdown == -1.0

    def test_very_large_finite_wealth(self):
        config = SimulationConfig(
            num_simulations=3,
            horizon=2,
            initial_capital=1e200,
        )

        wealth = np.array(
            [
                [1e200, 2e200, 3e200],
                [1e200, 1e200, 2e200],
                [1e200, 3e200, 1e200],
            ]
        )

        stats = analyze_simulation_statistics(
            wealth,
            config,
        )

        risk = analyze_simulation_risk(
            wealth,
            config,
        )

        assert np.isfinite(stats.mean_terminal_wealth)
        assert np.isfinite(stats.terminal_wealth_std)
        assert np.isfinite(risk.monetary_value_at_risk)

    def test_large_wealth_drawdown(self):
        config = SimulationConfig(
            num_simulations=1,
            horizon=2,
            initial_capital=1e200,
        )

        wealth = np.array([[1e200, 1e300, 1e200]])

        risk = analyze_simulation_risk(
            wealth,
            config,
        )

        assert risk.worst_maximum_drawdown == -1.0


class TestPipelineSensitivity:
    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_capital_scale_invariance(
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

        first = simulate_portfolio(
            prices,
            current,
        )

        second = simulate_portfolio(
            prices,
            replace(
                current,
                initial_capital=100_000.0,
            ),
        )

        np.testing.assert_allclose(
            second.wealth_paths,
            first.wealth_paths * 10.0,
            rtol=1e-12,
        )

        np.testing.assert_allclose(
            second.statistics.terminal_returns,
            first.statistics.terminal_returns,
            atol=1e-12,
        )

        assert second.risk.value_at_risk == pytest.approx(first.risk.value_at_risk)

        assert second.risk.monetary_expected_shortfall == pytest.approx(
            first.risk.monetary_expected_shortfall * 10.0
        )

    @pytest.mark.parametrize("method", METHODS)
    def test_large_batch_vs_single_path_batches(
        self,
        prices,
        config,
        method,
    ):
        current = replace(
            config,
            method=method,
            num_simulations=25,
        )

        first = simulate_portfolio(
            prices,
            current,
        )

        second = simulate_portfolio(
            prices,
            replace(
                current,
                batch_size=1,
            ),
        )

        np.testing.assert_allclose(
            first.wealth_paths,
            second.wealth_paths,
            atol=1e-8,
            rtol=1e-12,
        )
