"""Tests for hypothetical financial simulation scenarios."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pandas as pd
import pytest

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
    generate_correlated_log_returns,
    prepare_gbm_model,
)
from quantscope.simulation.random import create_random_generator
from quantscope.simulation.scenarios import (
    BASELINE_SCENARIO,
    PREDEFINED_SCENARIOS,
    SimulationScenario,
    apply_bootstrap_scenario,
    apply_gbm_scenario,
    get_predefined_scenario,
    prepare_bootstrap_scenario,
    validate_scenario,
)

ASSETS = ["A", "B", "C"]


@pytest.fixture
def prices():
    return pd.DataFrame(
        {
            "A": [100.0, 105.0, 103.0, 110.0, 112.0],
            "B": [200.0, 202.0, 210.0, 208.0, 215.0],
            "C": [400.0, 405.0, 407.0, 410.0, 408.0],
        }
    )


@pytest.fixture
def config():
    return SimulationConfig(
        num_simulations=100,
        horizon=20,
        batch_size=50,
        periods_per_year=252,
        seed=42,
    )


@pytest.fixture
def calibration(prices, config):
    return calibrate_gbm(
        prices,
        config,
    )


@pytest.fixture
def bootstrap(prices, config):
    return calibrate_historical_bootstrap(
        prices,
        config,
    )


@pytest.fixture
def scenario():
    return SimulationScenario(
        name="custom_stress",
        annual_log_drift_adjustment=-0.20,
        volatility_multiplier=1.5,
    )


class TestScenarioConfiguration:
    def test_baseline_defaults(self):
        scenario = SimulationScenario(name="test")

        assert scenario.is_baseline
        assert scenario.annual_log_drift_adjustment == 0.0
        assert scenario.volatility_multiplier == 1.0

    def test_custom_scenario(self, scenario):
        assert scenario.name == "custom_stress"
        assert scenario.annual_log_drift_adjustment == -0.20
        assert scenario.volatility_multiplier == 1.5
        assert not scenario.is_baseline

    def test_immutable_scenario(self, scenario):
        with pytest.raises(FrozenInstanceError):
            scenario.volatility_multiplier = 2.0

    def test_normalized_name(self):
        scenario = SimulationScenario(name="  custom  ")

        assert scenario.name == "custom"

    def test_numpy_scalar_parameters(self):
        scenario = SimulationScenario(
            name="numpy",
            annual_log_drift_adjustment=np.float64(0.1),
            volatility_multiplier=np.int64(2),
        )

        assert type(scenario.annual_log_drift_adjustment) is float

        assert type(scenario.volatility_multiplier) is float

    @pytest.mark.parametrize(
        "parameters",
        [
            {"name": None},
            {"name": 123},
            {"name": ""},
            {"name": "   "},
            {"name": "x" * 101},
            {"description": None},
            {"description": 123},
            {"description": "x" * 1001},
            {"annual_log_drift_adjustment": -2.01},
            {"annual_log_drift_adjustment": 2.01},
            {"annual_log_drift_adjustment": np.nan},
            {"annual_log_drift_adjustment": np.inf},
            {"annual_log_drift_adjustment": True},
            {"annual_log_drift_adjustment": "0.1"},
            {"annual_log_drift_adjustment": 10**400},
            {"volatility_multiplier": -0.1},
            {"volatility_multiplier": 5.01},
            {"volatility_multiplier": np.nan},
            {"volatility_multiplier": np.inf},
            {"volatility_multiplier": True},
            {"volatility_multiplier": np.bool_(False)},
            {"volatility_multiplier": "1.5"},
            {"volatility_multiplier": None},
        ],
    )
    def test_invalid_parameters(self, parameters):
        arguments = {"name": "custom"}

        arguments.update(parameters)

        with pytest.raises(SimulationValidationError):
            SimulationScenario(**arguments)

    @pytest.mark.parametrize(
        "drift",
        [-2.0, 0.0, 2.0],
    )
    @pytest.mark.parametrize(
        "multiplier",
        [0.0, 1.0, 5.0],
    )
    def test_boundary_parameters(
        self,
        drift,
        multiplier,
    ):
        scenario = SimulationScenario(
            name="boundary",
            annual_log_drift_adjustment=drift,
            volatility_multiplier=multiplier,
        )

        assert scenario.annual_log_drift_adjustment == drift

        assert scenario.volatility_multiplier == multiplier

    def test_validate_scenario(self, scenario):
        assert validate_scenario(scenario) is scenario

    @pytest.mark.parametrize(
        "scenario",
        [None, {}, "baseline", 42],
    )
    def test_invalid_scenario_type(self, scenario):
        with pytest.raises(SimulationValidationError):
            validate_scenario(scenario)


class TestPredefinedScenarios:
    def test_predefined_count(self):
        assert len(PREDEFINED_SCENARIOS) == 5

    @pytest.mark.parametrize(
        "name",
        [
            "baseline",
            "bull_market",
            "bear_market",
            "high_volatility",
            "severe_stress",
        ],
    )
    def test_predefined_lookup(self, name):
        scenario = get_predefined_scenario(name)

        assert scenario.name == name

    def test_normalized_lookup(self):
        assert get_predefined_scenario(" BASELINE ") is BASELINE_SCENARIO

    def test_bear_market_parameters(self):
        scenario = get_predefined_scenario("bear_market")

        assert scenario.annual_log_drift_adjustment == -0.20
        assert scenario.volatility_multiplier == 1.3

    def test_severe_stress_parameters(self):
        scenario = get_predefined_scenario("severe_stress")

        assert scenario.annual_log_drift_adjustment == -0.35
        assert scenario.volatility_multiplier == 2.0

    def test_immutable_registry(self):
        with pytest.raises(TypeError):
            PREDEFINED_SCENARIOS["custom"] = BASELINE_SCENARIO

    @pytest.mark.parametrize(
        "name",
        [None, 42, "", "unknown"],
    )
    def test_invalid_lookup(self, name):
        with pytest.raises(SimulationValidationError):
            get_predefined_scenario(name)


class TestGBMScenarios:
    def test_baseline_equivalence(
        self,
        calibration,
        config,
    ):
        baseline = prepare_gbm_model(
            calibration,
            config,
        )

        actual = apply_gbm_scenario(
            calibration,
            config,
            BASELINE_SCENARIO,
        )

        np.testing.assert_array_equal(
            actual.periodic_log_mean,
            baseline.periodic_log_mean,
        )

        np.testing.assert_array_equal(
            actual.covariance_factor,
            baseline.covariance_factor,
        )

    def test_mean_adjustment(
        self,
        calibration,
        config,
        scenario,
    ):
        actual = apply_gbm_scenario(
            calibration,
            config,
            scenario,
        )

        expected = (
            calibration.periodic_log_mean
            + scenario.annual_log_drift_adjustment / config.periods_per_year
        )

        np.testing.assert_allclose(
            actual.periodic_log_mean,
            expected,
            atol=1e-14,
        )

    def test_covariance_adjustment(
        self,
        calibration,
        config,
        scenario,
    ):
        actual = apply_gbm_scenario(
            calibration,
            config,
            scenario,
        )

        expected = calibration.periodic_log_covariance * scenario.volatility_multiplier**2

        np.testing.assert_allclose(
            actual.covariance_factor @ actual.covariance_factor.T,
            expected,
            atol=1e-14,
            rtol=1e-10,
        )

    def test_asset_order(
        self,
        calibration,
        config,
        scenario,
    ):
        actual = apply_gbm_scenario(
            calibration,
            config,
            scenario,
        )

        assert actual.assets == tuple(ASSETS)

    def test_zero_volatility(
        self,
        calibration,
        config,
    ):
        scenario = SimulationScenario(
            name="deterministic",
            volatility_multiplier=0.0,
        )

        model = apply_gbm_scenario(
            calibration,
            config,
            scenario,
        )

        np.testing.assert_array_equal(
            model.covariance_factor,
            np.zeros((3, 3)),
        )

        generated = generate_correlated_log_returns(
            model,
            config,
            create_random_generator(42),
            10,
        )

        np.testing.assert_array_equal(
            generated,
            np.broadcast_to(
                model.periodic_log_mean,
                generated.shape,
            ),
        )

    def test_correlation_preserved(
        self,
        calibration,
        config,
        scenario,
    ):
        model = apply_gbm_scenario(
            calibration,
            config,
            scenario,
        )

        covariance = model.covariance_factor @ model.covariance_factor.T

        original = calibration.periodic_log_covariance.to_numpy()

        original_std = np.sqrt(np.diag(original))

        adjusted_std = np.sqrt(np.diag(covariance))

        np.testing.assert_allclose(
            covariance / np.outer(adjusted_std, adjusted_std),
            original / np.outer(original_std, original_std),
            atol=1e-12,
        )

    def test_frequency_adjustment(
        self,
        prices,
        config,
        scenario,
    ):
        config = replace(
            config,
            periods_per_year=12,
        )

        calibration = calibrate_gbm(
            prices,
            config,
        )

        model = apply_gbm_scenario(
            calibration,
            config,
            scenario,
        )

        np.testing.assert_allclose(
            model.periodic_log_mean,
            calibration.periodic_log_mean - 0.20 / 12,
            atol=1e-14,
        )

    def test_original_calibration_unchanged(
        self,
        calibration,
        config,
        scenario,
    ):
        mean = calibration.periodic_log_mean.copy()

        covariance = calibration.periodic_log_covariance.copy()

        apply_gbm_scenario(
            calibration,
            config,
            scenario,
        )

        pd.testing.assert_series_equal(
            calibration.periodic_log_mean,
            mean,
        )

        pd.testing.assert_frame_equal(
            calibration.periodic_log_covariance,
            covariance,
        )

    def test_invalid_scenario(
        self,
        calibration,
        config,
    ):
        with pytest.raises(SimulationValidationError):
            apply_gbm_scenario(
                calibration,
                config,
                None,
            )

    def test_invalid_calibration(
        self,
        config,
        scenario,
    ):
        with pytest.raises(SimulationValidationError):
            apply_gbm_scenario(
                None,
                config,
                scenario,
            )

    def test_invalid_config(
        self,
        calibration,
        scenario,
    ):
        with pytest.raises(SimulationValidationError):
            apply_gbm_scenario(
                calibration,
                None,
                scenario,
            )


class TestBootstrapScenarios:
    def test_baseline_equivalence(
        self,
        bootstrap,
        config,
    ):
        actual = apply_bootstrap_scenario(
            bootstrap,
            config,
            BASELINE_SCENARIO,
        )

        assert actual is bootstrap

    def test_transformed_values(
        self,
        bootstrap,
        config,
        scenario,
    ):
        actual = apply_bootstrap_scenario(
            bootstrap,
            config,
            scenario,
        )

        logs = np.log(bootstrap.historical_gross_returns)

        mean = logs.mean(axis=0)

        expected = np.exp(mean + 1.5 * (logs - mean) - 0.20 / 252)

        np.testing.assert_allclose(
            actual.historical_gross_returns,
            expected,
            atol=1e-14,
        )

    def test_log_mean_adjustment(
        self,
        bootstrap,
        config,
        scenario,
    ):
        actual = apply_bootstrap_scenario(
            bootstrap,
            config,
            scenario,
        )

        original = np.log(bootstrap.historical_gross_returns)

        adjusted = np.log(actual.historical_gross_returns)

        np.testing.assert_allclose(
            adjusted.mean(axis=0),
            original.mean(axis=0) - 0.20 / 252,
            atol=1e-14,
        )

    def test_log_volatility_adjustment(
        self,
        bootstrap,
        config,
        scenario,
    ):
        actual = apply_bootstrap_scenario(
            bootstrap,
            config,
            scenario,
        )

        original = np.log(bootstrap.historical_gross_returns)

        adjusted = np.log(actual.historical_gross_returns)

        np.testing.assert_allclose(
            adjusted.std(axis=0),
            original.std(axis=0) * 1.5,
            atol=1e-14,
        )

    def test_log_correlation_preserved(
        self,
        bootstrap,
        config,
        scenario,
    ):
        actual = apply_bootstrap_scenario(
            bootstrap,
            config,
            scenario,
        )

        original = np.log(bootstrap.historical_gross_returns)

        adjusted = np.log(actual.historical_gross_returns)

        np.testing.assert_allclose(
            np.corrcoef(adjusted, rowvar=False),
            np.corrcoef(original, rowvar=False),
            atol=1e-12,
        )

    def test_zero_volatility(
        self,
        bootstrap,
        config,
    ):
        scenario = SimulationScenario(
            name="deterministic",
            volatility_multiplier=0.0,
        )

        actual = apply_bootstrap_scenario(
            bootstrap,
            config,
            scenario,
        )

        expected = np.exp(np.log(bootstrap.historical_gross_returns).mean(axis=0))

        np.testing.assert_allclose(
            actual.historical_gross_returns,
            np.broadcast_to(
                expected,
                actual.historical_gross_returns.shape,
            ),
            atol=1e-14,
        )

    def test_observation_count_preserved(
        self,
        bootstrap,
        config,
        scenario,
    ):
        actual = apply_bootstrap_scenario(
            bootstrap,
            config,
            scenario,
        )

        assert actual.observation_count == bootstrap.observation_count

        assert actual.assets == bootstrap.assets

    def test_readonly_result(
        self,
        bootstrap,
        config,
        scenario,
    ):
        actual = apply_bootstrap_scenario(
            bootstrap,
            config,
            scenario,
        )

        assert not (actual.historical_gross_returns.flags.writeable)

    def test_original_model_unchanged(
        self,
        bootstrap,
        config,
        scenario,
    ):
        original = bootstrap.historical_gross_returns.copy()

        apply_bootstrap_scenario(
            bootstrap,
            config,
            scenario,
        )

        np.testing.assert_array_equal(
            bootstrap.historical_gross_returns,
            original,
        )

    def test_scenario_from_returns(
        self,
        prices,
        config,
        scenario,
    ):
        returns = prices.pct_change().iloc[1:]

        actual = prepare_bootstrap_scenario(
            returns,
            config,
            scenario,
        )

        assert actual.asset_count == 3
        assert actual.observation_count == 4

    def test_generate_scenario_batch(
        self,
        bootstrap,
        config,
        scenario,
    ):
        model = apply_bootstrap_scenario(
            bootstrap,
            config,
            scenario,
        )

        result = generate_bootstrap_return_batch(
            model,
            config,
            create_random_generator(42),
            10,
        )

        assert result.shape == (10, 20, 3)
        assert np.isfinite(result).all()
        assert (result > 0.0).all()

    @pytest.mark.parametrize(
        "historical",
        [
            None,
            np.ones(3),
            np.ones((1, 3)),
            np.ones((4, 2)),
            np.ones((4, 3), dtype=np.float32),
            np.zeros((4, 3)),
            np.full((4, 3), np.inf),
            np.full((4, 3), np.nan),
        ],
    )
    def test_invalid_historical_parameters(
        self,
        bootstrap,
        config,
        scenario,
        historical,
    ):
        model = replace(
            bootstrap,
            historical_gross_returns=historical,
        )

        with pytest.raises(SimulationValidationError):
            apply_bootstrap_scenario(
                model,
                config,
                scenario,
            )

    def test_invalid_model(self, config, scenario):
        with pytest.raises(SimulationValidationError):
            apply_bootstrap_scenario(
                None,
                config,
                scenario,
            )

    def test_overflow(self, config):
        from quantscope.simulation.bootstrap import (
            HistoricalBootstrapModel,
        )

        model = HistoricalBootstrapModel(
            assets=("A",),
            historical_gross_returns=np.array([[1e-200], [1e200]]),
        )

        scenario = SimulationScenario(
            name="extreme",
            volatility_multiplier=5.0,
        )

        with pytest.raises(SimulationCalculationError):
            apply_bootstrap_scenario(
                model,
                config,
                scenario,
            )


class TestScenarioSensitivity:
    @pytest.mark.parametrize(
        "method",
        ["gbm", "historical_bootstrap"],
    )
    def test_drift_only_sensitivity(
        self,
        calibration,
        bootstrap,
        config,
        method,
    ):
        scenario = SimulationScenario(
            name="negative_drift",
            annual_log_drift_adjustment=-0.20,
        )

        adjustment = -0.20 / config.periods_per_year

        if method == "gbm":
            baseline = prepare_gbm_model(
                calibration,
                config,
            )

            stressed = apply_gbm_scenario(
                calibration,
                config,
                scenario,
            )

            base_returns = generate_correlated_log_returns(
                baseline,
                config,
                create_random_generator(42),
                50,
            )

            stress_returns = generate_correlated_log_returns(
                stressed,
                config,
                create_random_generator(42),
                50,
            )

            np.testing.assert_allclose(
                stress_returns,
                base_returns + adjustment,
                atol=1e-14,
            )

        else:
            stressed = apply_bootstrap_scenario(
                bootstrap,
                config,
                scenario,
            )

            base_returns = generate_bootstrap_return_batch(
                bootstrap,
                config,
                create_random_generator(42),
                50,
            )

            stress_returns = generate_bootstrap_return_batch(
                stressed,
                config,
                create_random_generator(42),
                50,
            )

            np.testing.assert_allclose(
                stress_returns,
                base_returns * np.exp(adjustment),
                atol=1e-14,
            )
