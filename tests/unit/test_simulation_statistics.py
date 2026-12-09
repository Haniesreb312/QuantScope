"""Tests for portfolio simulation distributional statistics."""

from dataclasses import replace

import numpy as np
import pytest

from quantscope.simulation.config import SimulationConfig
from quantscope.simulation.exceptions import (
    SimulationCalculationError,
    SimulationValidationError,
)
from quantscope.simulation.statistics import (
    DEFAULT_PERCENTILES,
    SimulationStatistics,
    analyze_simulation_statistics,
    calculate_terminal_returns,
    calculate_wealth_percentiles,
    validate_wealth_paths,
)


@pytest.fixture
def config():
    return SimulationConfig(
        num_simulations=5,
        horizon=3,
        initial_capital=100.0,
        target_return=0.15,
    )


@pytest.fixture
def wealth():
    return np.array(
        [
            [100.0, 110.0, 120.0, 130.0],
            [100.0, 90.0, 95.0, 80.0],
            [100.0, 120.0, 90.0, 110.0],
            [100.0, 100.0, 100.0, 100.0],
            [100.0, 140.0, 130.0, 150.0],
        ],
        dtype=np.float64,
    )


@pytest.fixture
def result(wealth, config):
    return analyze_simulation_statistics(
        wealth,
        config,
    )


class TestWealthPathValidation:
    def test_valid_paths(self, wealth, config):
        assert (
            validate_wealth_paths(
                wealth,
                config,
            )
            is wealth
        )

    @pytest.mark.parametrize(
        "values",
        [
            None,
            [100.0, 110.0],
            np.ones(5),
            np.ones((5, 4, 1)),
            np.ones((5, 4), dtype=np.int64),
            np.ones((5, 4), dtype=np.float32),
            np.ones((4, 4)),
            np.ones((5, 3)),
            np.zeros((5, 4)),
            np.full((5, 4), -1.0),
            np.full((5, 4), np.nan),
            np.full((5, 4), np.inf),
        ],
    )
    def test_invalid_paths(self, values, config):
        with pytest.raises(SimulationValidationError):
            validate_wealth_paths(
                values,
                config,
            )

    def test_initial_capital_mismatch(
        self,
        wealth,
        config,
    ):
        wealth[0, 0] = 99.0

        with pytest.raises(SimulationValidationError):
            validate_wealth_paths(
                wealth,
                config,
            )

    def test_invalid_config(self, wealth):
        with pytest.raises(SimulationValidationError):
            validate_wealth_paths(
                wealth,
                None,
            )


class TestTerminalReturns:
    def test_reference_returns(self, wealth, config):
        returns = calculate_terminal_returns(
            wealth,
            config,
        )

        np.testing.assert_allclose(
            returns,
            [0.3, -0.2, 0.1, 0.0, 0.5],
            atol=1e-14,
        )

    def test_positive_extreme_loss(self):
        config = SimulationConfig(
            num_simulations=1,
            horizon=1,
            initial_capital=100.0,
        )

        wealth = np.array([[100.0, 1e-300]])

        returns = calculate_terminal_returns(
            wealth,
            config,
        )

        assert returns[0] == -1.0

    def test_terminal_return_overflow(self):
        config = SimulationConfig(
            num_simulations=1,
            horizon=1,
            initial_capital=1e-200,
        )

        with pytest.raises(SimulationCalculationError):
            calculate_terminal_returns(
                np.array([[1e-200, 1e200]]),
                config,
            )


class TestPercentileBands:
    def test_default_percentiles(
        self,
        wealth,
        config,
    ):
        bands = calculate_wealth_percentiles(
            wealth,
            config,
        )

        assert bands.shape == (4, 9)

        assert tuple(bands.columns) == DEFAULT_PERCENTILES

    def test_reference_percentiles(
        self,
        wealth,
        config,
    ):
        levels = [0, 25, 50, 75, 100]

        bands = calculate_wealth_percentiles(
            wealth,
            config,
            levels,
        )

        np.testing.assert_allclose(
            bands,
            np.percentile(
                wealth,
                levels,
                axis=0,
            ).T,
        )

    def test_initial_capital(self, result):
        assert (result.wealth_percentiles.iloc[0] == 100.0).all()

    def test_terminal_percentiles(self, result):
        assert result.wealth_percentiles.loc[3, 50.0] == 110.0

    def test_percentile_ordering(self, result):
        differences = np.diff(
            result.wealth_percentiles.to_numpy(),
            axis=1,
        )

        assert (differences >= 0.0).all()

    def test_custom_numpy_scalar_percentiles(
        self,
        wealth,
        config,
    ):
        bands = calculate_wealth_percentiles(
            wealth,
            config,
            [np.int64(25), np.float64(75)],
        )

        assert list(bands.columns) == [
            25.0,
            75.0,
        ]

    @pytest.mark.parametrize(
        "percentiles",
        [
            None,
            [],
            "50",
            50,
            [True],
            [np.bool_(True)],
            ["50"],
            [np.nan],
            [np.inf],
            [-1],
            [101],
            [50, 25],
            [50, 50],
            [50] * 102,
        ],
    )
    def test_invalid_percentiles(
        self,
        wealth,
        config,
        percentiles,
    ):
        with pytest.raises(SimulationValidationError):
            calculate_wealth_percentiles(
                wealth,
                config,
                percentiles,
            )


class TestSimulationStatistics:
    def test_result_type(self, result):
        assert isinstance(
            result,
            SimulationStatistics,
        )

    def test_simulation_count(self, result):
        assert result.simulation_count == 5

    def test_horizon(self, result):
        assert result.horizon == 3

    def test_mean_terminal_wealth(self, result):
        assert result.mean_terminal_wealth == (pytest.approx(114.0))

    def test_median_terminal_wealth(self, result):
        assert result.median_terminal_wealth == 110.0

    def test_minimum_terminal_wealth(self, result):
        assert result.minimum_terminal_wealth == 80.0

    def test_maximum_terminal_wealth(self, result):
        assert result.maximum_terminal_wealth == 150.0

    def test_mean_return(self, result):
        assert result.mean_return == (pytest.approx(0.14))

    def test_median_return(self, result):
        assert result.median_return == (pytest.approx(0.10))

    def test_terminal_wealth_std(self, result, wealth):
        assert result.terminal_wealth_std == (pytest.approx(wealth[:, -1].std(ddof=1)))

    def test_terminal_return_std(self, result):
        assert result.terminal_return_std == (pytest.approx(result.terminal_returns.std(ddof=1)))

    def test_wealth_standard_error(self, result):
        assert result.wealth_standard_error == (
            pytest.approx(result.terminal_wealth_std / np.sqrt(5))
        )

    def test_return_standard_error(self, result):
        assert result.return_standard_error == (
            pytest.approx(result.terminal_return_std / np.sqrt(5))
        )

    def test_probability_of_loss(self, result):
        assert result.probability_of_loss == 0.2

    def test_probability_of_profit(self, result):
        assert result.probability_of_profit == 0.6

    def test_probability_of_break_even(self, result):
        assert result.probability_of_break_even == 0.2

    def test_probability_partition(self, result):
        total = (
            result.probability_of_profit
            + result.probability_of_loss
            + result.probability_of_break_even
        )

        assert total == pytest.approx(1.0)

    def test_target_probability(self, result):
        assert result.probability_of_target == 0.4

    def test_zero_target_includes_break_even(
        self,
        wealth,
        config,
    ):
        result = analyze_simulation_statistics(
            wealth,
            replace(config, target_return=0.0),
        )

        assert result.probability_of_target == 0.8

    def test_unreachable_target(
        self,
        wealth,
        config,
    ):
        result = analyze_simulation_statistics(
            wealth,
            replace(config, target_return=10.0),
        )

        assert result.probability_of_target == 0.0

    def test_total_loss_target(
        self,
        wealth,
        config,
    ):
        result = analyze_simulation_statistics(
            wealth,
            replace(config, target_return=-1.0),
        )

        assert result.probability_of_target == 1.0

    def test_loss_probability_error(self, result):
        assert result.loss_probability_standard_error == (pytest.approx(np.sqrt(0.2 * 0.8 / 5)))

    def test_target_probability_error(self, result):
        assert result.target_probability_standard_error == (pytest.approx(np.sqrt(0.4 * 0.6 / 5)))

    def test_mean_wealth_path(
        self,
        result,
        wealth,
    ):
        np.testing.assert_allclose(
            result.mean_wealth_path,
            wealth.mean(axis=0),
        )

    def test_readonly_terminal_outputs(self, result):
        assert not result.terminal_wealth.flags.writeable
        assert not result.terminal_returns.flags.writeable

    def test_input_not_modified(self, wealth, config):
        original = wealth.copy()

        analyze_simulation_statistics(
            wealth,
            config,
        )

        np.testing.assert_array_equal(
            wealth,
            original,
        )

    def test_single_path(self):
        config = SimulationConfig(
            num_simulations=1,
            horizon=1,
            initial_capital=100.0,
        )

        result = analyze_simulation_statistics(
            np.array([[100.0, 120.0]]),
            config,
        )

        assert result.terminal_wealth_std is None
        assert result.terminal_return_std is None
        assert result.wealth_standard_error is None
        assert result.return_standard_error is None
        assert result.probability_of_profit == 1.0

    def test_deterministic_paths(self, config):
        result = analyze_simulation_statistics(
            np.full((5, 4), 100.0),
            config,
        )

        assert result.terminal_wealth_std == 0.0
        assert result.terminal_return_std == 0.0
        assert result.wealth_standard_error == 0.0
        assert result.probability_of_break_even == 1.0

    def test_extreme_finite_wealth(self):
        config = SimulationConfig(
            num_simulations=3,
            horizon=1,
            initial_capital=1e200,
        )

        wealth = np.array(
            [
                [1e200, 1e200],
                [1e200, 2e200],
                [1e200, 3e200],
            ]
        )

        result = analyze_simulation_statistics(
            wealth,
            config,
        )

        assert np.isfinite(result.terminal_wealth_std)

        assert result.mean_terminal_wealth == (pytest.approx(2e200))
