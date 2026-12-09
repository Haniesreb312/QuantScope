"""Mathematical tests for simulated financial risk analytics."""

from dataclasses import replace

import numpy as np
import pytest

from quantscope.simulation.config import SimulationConfig
from quantscope.simulation.exceptions import (
    SimulationValidationError,
)
from quantscope.simulation.risk import (
    SimulationRisk,
    analyze_simulation_risk,
    calculate_simulated_expected_shortfall,
    calculate_simulated_maximum_drawdowns,
    calculate_simulated_var,
)


@pytest.fixture
def returns():
    return np.array([-0.4, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4])


@pytest.fixture
def config():
    return SimulationConfig(
        num_simulations=5,
        horizon=3,
        initial_capital=100.0,
        confidence_level=0.8,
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


class TestSimulatedVaR:
    def test_reference_quantile(self, returns):
        value = calculate_simulated_var(
            returns,
            0.75,
        )

        assert value == pytest.approx(0.1)

    @pytest.mark.parametrize(
        "confidence",
        [0.01, 0.5, 0.8, 0.95, 0.99],
    )
    def test_numpy_reference(
        self,
        returns,
        confidence,
    ):
        expected = np.quantile(
            -returns,
            confidence,
            method="inverted_cdf",
        )

        assert (
            calculate_simulated_var(
                returns,
                confidence,
            )
            == expected
        )

    def test_all_profitable_outcomes(self):
        returns = np.array([0.1, 0.2, 0.3])

        assert calculate_simulated_var(
            returns,
            0.95,
        ) == pytest.approx(-0.1)

    def test_all_losses(self):
        returns = np.array([-0.1, -0.2, -0.3])

        assert calculate_simulated_var(
            returns,
            0.95,
        ) == pytest.approx(0.3)

    def test_constant_returns(self):
        returns = np.full(
            20,
            -0.15,
        )

        assert calculate_simulated_var(returns) == pytest.approx(0.15)

    def test_single_observation(self):
        assert calculate_simulated_var(np.array([-0.25])) == 0.25

    def test_rounded_total_loss(self):
        assert (
            calculate_simulated_var(
                np.array([-1.0, 0.1]),
                0.95,
            )
            == 1.0
        )


class TestExpectedShortfall:
    def test_complete_tail(self, returns):
        actual = calculate_simulated_expected_shortfall(
            returns,
            0.75,
        )

        assert actual == pytest.approx(0.3)

    def test_fractional_tail(self, returns):
        actual = calculate_simulated_expected_shortfall(
            returns,
            0.8125,
        )

        expected = (0.4 + 0.5 * 0.2) / 1.5

        assert actual == pytest.approx(expected)

    def test_tail_smaller_than_one(self, returns):
        value = calculate_simulated_expected_shortfall(
            returns,
            0.999,
        )

        assert value == pytest.approx(0.4)

    def test_negative_expected_shortfall(self):
        returns = np.array([0.1, 0.2, 0.3])

        value = calculate_simulated_expected_shortfall(
            returns,
            0.95,
        )

        assert value == pytest.approx(-0.1)

    @pytest.mark.parametrize(
        "confidence",
        [0.01, 0.5, 0.75, 0.95, 0.99],
    )
    def test_expected_shortfall_not_below_var(
        self,
        returns,
        confidence,
    ):
        var = calculate_simulated_var(
            returns,
            confidence,
        )

        es = calculate_simulated_expected_shortfall(
            returns,
            confidence,
        )

        assert es >= var - 1e-14

    def test_constant_returns(self):
        returns = np.full(
            100,
            -0.2,
        )

        assert calculate_simulated_expected_shortfall(returns) == pytest.approx(0.2)

    def test_zero_returns(self):
        assert calculate_simulated_expected_shortfall(np.zeros(10)) == 0.0

    def test_single_observation(self):
        assert calculate_simulated_expected_shortfall(np.array([-0.1])) == 0.1

    def test_input_not_modified(self, returns):
        original = returns.copy()

        calculate_simulated_expected_shortfall(returns)

        np.testing.assert_array_equal(
            returns,
            original,
        )


class TestRiskInputValidation:
    @pytest.mark.parametrize(
        "function",
        [
            calculate_simulated_var,
            calculate_simulated_expected_shortfall,
        ],
    )
    @pytest.mark.parametrize(
        "returns",
        [
            None,
            [0.1, 0.2],
            np.array([], dtype=np.float64),
            np.ones((2, 2)),
            np.ones(3, dtype=np.int64),
            np.ones(3, dtype=np.float32),
            np.array([np.nan]),
            np.array([np.inf]),
            np.array([-np.inf]),
            np.array([-1.01]),
        ],
    )
    def test_invalid_returns(
        self,
        function,
        returns,
    ):
        with pytest.raises(SimulationValidationError):
            function(returns)

    @pytest.mark.parametrize(
        "function",
        [
            calculate_simulated_var,
            calculate_simulated_expected_shortfall,
        ],
    )
    @pytest.mark.parametrize(
        "confidence",
        [
            0.0,
            1.0,
            -0.1,
            1.1,
            np.nan,
            np.inf,
            True,
            np.bool_(False),
            "0.95",
            None,
        ],
    )
    def test_invalid_confidence(
        self,
        function,
        returns,
        confidence,
    ):
        with pytest.raises(SimulationValidationError):
            function(
                returns,
                confidence,
            )


class TestSimulatedDrawdowns:
    def test_reference_drawdowns(
        self,
        wealth,
        config,
    ):
        actual = calculate_simulated_maximum_drawdowns(
            wealth,
            config,
        )

        expected = [
            0.0,
            -0.2,
            -0.25,
            0.0,
            130.0 / 140.0 - 1.0,
        ]

        np.testing.assert_allclose(
            actual,
            expected,
            atol=1e-14,
        )

    def test_first_period_loss(self):
        config = SimulationConfig(
            num_simulations=1,
            horizon=2,
            initial_capital=100.0,
        )

        result = calculate_simulated_maximum_drawdowns(
            np.array([[100.0, 50.0, 150.0]]),
            config,
        )

        assert result[0] == -0.5

    def test_monotonic_growth(self, config):
        wealth = np.broadcast_to(
            [100.0, 110.0, 120.0, 130.0],
            (5, 4),
        )

        result = calculate_simulated_maximum_drawdowns(
            wealth,
            config,
        )

        np.testing.assert_array_equal(
            result,
            np.zeros(5),
        )

    def test_constant_wealth(self, config):
        result = calculate_simulated_maximum_drawdowns(
            np.full((5, 4), 100.0),
            config,
        )

        np.testing.assert_array_equal(
            result,
            np.zeros(5),
        )

    def test_near_total_loss(self):
        config = SimulationConfig(
            num_simulations=1,
            horizon=1,
            initial_capital=100.0,
        )

        result = calculate_simulated_maximum_drawdowns(
            np.array([[100.0, 1e-300]]),
            config,
        )

        assert result[0] == -1.0

    def test_input_not_modified(self, wealth, config):
        original = wealth.copy()

        calculate_simulated_maximum_drawdowns(
            wealth,
            config,
        )

        np.testing.assert_array_equal(
            wealth,
            original,
        )


class TestIntegratedRisk:
    def test_result_type(self, wealth, config):
        result = analyze_simulation_risk(
            wealth,
            config,
        )

        assert isinstance(
            result,
            SimulationRisk,
        )

    def test_terminal_risk(self, wealth, config):
        result = analyze_simulation_risk(
            wealth,
            config,
        )

        assert result.value_at_risk == 0.0

        assert result.expected_shortfall == (pytest.approx(0.2))

    def test_monetary_risk(self, wealth, config):
        result = analyze_simulation_risk(
            wealth,
            replace(config, confidence_level=0.95),
        )

        assert result.monetary_value_at_risk == (pytest.approx(20.0))

        assert result.monetary_expected_shortfall == (pytest.approx(20.0))

    def test_tail_observation_count(
        self,
        wealth,
        config,
    ):
        result = analyze_simulation_risk(
            wealth,
            config,
        )

        assert result.effective_tail_observations == (pytest.approx(1.0))

        assert result.tail_probability == (pytest.approx(0.2))

    def test_drawdown_statistics(self, wealth, config):
        result = analyze_simulation_risk(
            wealth,
            config,
        )

        expected = np.array(
            [
                0.0,
                -0.2,
                -0.25,
                0.0,
                130.0 / 140.0 - 1.0,
            ]
        )

        assert result.mean_maximum_drawdown == (pytest.approx(expected.mean()))

        assert result.median_maximum_drawdown == (pytest.approx(np.median(expected)))

        assert result.worst_maximum_drawdown == -0.25

    def test_drawdown_at_confidence(
        self,
        wealth,
        config,
    ):
        result = analyze_simulation_risk(
            wealth,
            config,
        )

        assert result.drawdown_at_confidence == (pytest.approx(0.2))

    def test_readonly_drawdowns(self, wealth, config):
        result = analyze_simulation_risk(
            wealth,
            config,
        )

        assert not result.maximum_drawdowns.flags.writeable

    def test_simulation_count(self, wealth, config):
        result = analyze_simulation_risk(
            wealth,
            config,
        )

        assert result.simulation_count == 5

    def test_deterministic_portfolio(self, config):
        result = analyze_simulation_risk(
            np.full((5, 4), 100.0),
            config,
        )

        assert result.value_at_risk == 0.0
        assert result.expected_shortfall == 0.0
        assert result.worst_maximum_drawdown == 0.0
        assert result.drawdown_at_confidence == 0.0
