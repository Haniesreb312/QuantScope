"""Tests for empirical historical bootstrap simulations."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from quantscope.simulation.bootstrap import (
    HistoricalBootstrapModel,
    calibrate_historical_bootstrap,
    generate_bootstrap_return_batch,
    prepare_bootstrap_model,
)
from quantscope.simulation.config import SimulationConfig
from quantscope.simulation.exceptions import (
    SimulationCalibrationError,
    SimulationResourceError,
    SimulationValidationError,
)
from quantscope.simulation.random import create_random_generator

ASSETS = ["AAPL", "MSFT", "SPY"]


@pytest.fixture
def returns():
    return pd.DataFrame(
        [
            [0.01, 0.02, 0.005],
            [-0.03, -0.02, -0.015],
            [0.04, 0.03, 0.02],
            [-0.01, -0.005, -0.002],
            [0.02, 0.01, 0.008],
        ],
        index=pd.date_range(
            "2024-01-02",
            periods=5,
        ),
        columns=ASSETS,
    )


@pytest.fixture
def prices(returns):
    initial = np.array([100.0, 200.0, 400.0])

    cumulative = np.vstack(
        [
            np.ones(3),
            np.cumprod(
                1.0 + returns.to_numpy(),
                axis=0,
            ),
        ]
    )

    return pd.DataFrame(
        initial * cumulative,
        index=pd.date_range(
            "2024-01-01",
            periods=6,
        ),
        columns=ASSETS,
    )


@pytest.fixture
def config():
    return SimulationConfig(
        method="historical_bootstrap",
        num_simulations=1000,
        horizon=20,
        batch_size=500,
        seed=42,
    )


@pytest.fixture
def model(returns, config):
    return prepare_bootstrap_model(
        returns,
        config,
    )


class TestBootstrapPreparation:
    def test_model_type(self, model):
        assert isinstance(
            model,
            HistoricalBootstrapModel,
        )

    def test_asset_count(self, model):
        assert model.asset_count == 3

    def test_observation_count(self, model):
        assert model.observation_count == 5

    def test_asset_order(self, model):
        assert model.assets == tuple(ASSETS)

    def test_historical_shape(self, model):
        assert model.historical_gross_returns.shape == (5, 3)

    def test_historical_values(
        self,
        model,
        returns,
    ):
        np.testing.assert_array_equal(
            model.historical_gross_returns,
            1.0 + returns.to_numpy(),
        )

    def test_float64_dtype(self, model):
        assert model.historical_gross_returns.dtype == np.float64

    def test_readonly_historical_values(
        self,
        model,
    ):
        assert not (model.historical_gross_returns.flags.writeable)

    def test_independent_copy(
        self,
        returns,
        config,
    ):
        model = prepare_bootstrap_model(
            returns,
            config,
        )

        returns.iloc[0, 0] = 999.0

        assert model.historical_gross_returns[0, 0] == pytest.approx(1.01)

    def test_default_configuration(self, returns):
        model = prepare_bootstrap_model(returns)

        assert model.asset_count == 3

    def test_minimum_observations(
        self,
        returns,
        config,
    ):
        model = prepare_bootstrap_model(
            returns.iloc[:2],
            config,
        )

        assert model.observation_count == 2

    def test_single_asset(self, returns, config):
        model = prepare_bootstrap_model(
            returns[["AAPL"]],
            config,
        )

        assert model.asset_count == 1

    def test_zero_returns(self, config):
        returns = pd.DataFrame({"AAPL": [0.0, 0.0, 0.0]})

        model = prepare_bootstrap_model(
            returns,
            config,
        )

        np.testing.assert_array_equal(
            model.historical_gross_returns,
            np.ones((3, 1)),
        )

    def test_large_positive_return(
        self,
        returns,
        config,
    ):
        returns.iloc[0, 0] = 10.0

        model = prepare_bootstrap_model(
            returns,
            config,
        )

        assert model.historical_gross_returns[0, 0] == 11.0

    def test_near_total_loss(self, config):
        returns = pd.DataFrame(
            {
                "AAPL": [
                    np.nextafter(-1.0, 0.0),
                    0.1,
                ]
            }
        )

        model = prepare_bootstrap_model(
            returns,
            config,
        )

        assert model.historical_gross_returns[0, 0] > 0.0

    def test_invalid_configuration(self, returns):
        with pytest.raises(SimulationValidationError):
            prepare_bootstrap_model(
                returns,
                config={},
            )

    @pytest.mark.parametrize(
        "value",
        [-1.0, -1.1, np.nan, np.inf, -np.inf],
    )
    def test_invalid_returns(
        self,
        returns,
        config,
        value,
    ):
        returns.iloc[0, 0] = value

        with pytest.raises(SimulationValidationError):
            prepare_bootstrap_model(
                returns,
                config,
            )

    def test_insufficient_observations(
        self,
        returns,
        config,
    ):
        with pytest.raises(SimulationValidationError):
            prepare_bootstrap_model(
                returns.iloc[:1],
                config,
            )

    def test_resource_limit(self):
        returns = pd.DataFrame(
            np.zeros((3, 100)),
            columns=[f"ASSET_{i}" for i in range(100)],
        )

        with pytest.raises(SimulationResourceError):
            prepare_bootstrap_model(
                returns,
                SimulationConfig(),
            )


class TestBootstrapCalibration:
    def test_calibration_type(self, prices, config):
        model = calibrate_historical_bootstrap(
            prices,
            config,
        )

        assert isinstance(
            model,
            HistoricalBootstrapModel,
        )

    def test_calibration_from_prices(
        self,
        prices,
        returns,
        config,
    ):
        model = calibrate_historical_bootstrap(
            prices,
            config,
        )

        np.testing.assert_allclose(
            model.historical_gross_returns,
            1.0 + returns.to_numpy(),
            atol=1e-14,
            rtol=1e-12,
        )

    def test_default_configuration(self, prices):
        model = calibrate_historical_bootstrap(prices)

        assert model.observation_count == 5

    def test_prices_not_modified(
        self,
        prices,
        config,
    ):
        original = prices.copy(deep=True)

        calibrate_historical_bootstrap(
            prices,
            config,
        )

        pd.testing.assert_frame_equal(
            prices,
            original,
        )

    def test_constant_price_asset(self, config):
        prices = pd.DataFrame({"AAPL": [100.0] * 5})

        model = calibrate_historical_bootstrap(
            prices,
            config,
        )

        np.testing.assert_array_equal(
            model.historical_gross_returns,
            np.ones((4, 1)),
        )

    def test_invalid_prices(self, prices, config):
        prices.iloc[0, 0] = 0.0

        with pytest.raises(SimulationValidationError):
            calibrate_historical_bootstrap(
                prices,
                config,
            )

    def test_insufficient_prices(
        self,
        prices,
        config,
    ):
        with pytest.raises(SimulationValidationError):
            calibrate_historical_bootstrap(
                prices.iloc[:2],
                config,
            )

    def test_extreme_price_ratio(self, config):
        prices = pd.DataFrame(
            {
                "AAPL": [
                    1e-200,
                    1e200,
                    1e-100,
                ]
            }
        )

        with pytest.raises(SimulationCalibrationError):
            calibrate_historical_bootstrap(
                prices,
                config,
            )

    def test_calibration_failure(
        self,
        prices,
        config,
        monkeypatch,
    ):
        from quantscope.analytics.exceptions import (
            AnalyticsCalculationError,
        )

        def fail(*args, **kwargs):
            raise AnalyticsCalculationError("Synthetic calculation failure.")

        monkeypatch.setattr(
            "quantscope.simulation.bootstrap.calculate_simple_returns",
            fail,
        )

        with pytest.raises(SimulationCalibrationError):
            calibrate_historical_bootstrap(
                prices,
                config,
            )


class TestBootstrapGeneration:
    def test_output_shape(self, model, config):
        result = generate_bootstrap_return_batch(
            model,
            config,
            create_random_generator(42),
            100,
        )

        assert result.shape == (100, 20, 3)

    def test_output_dtype(self, model, config):
        result = generate_bootstrap_return_batch(
            model,
            config,
            create_random_generator(42),
            100,
        )

        assert result.dtype == np.float64

    def test_finite_positive_returns(
        self,
        model,
        config,
    ):
        result = generate_bootstrap_return_batch(
            model,
            config,
            create_random_generator(42),
            100,
        )

        assert np.isfinite(result).all()
        assert (result > 0.0).all()

    def test_reference_sampling(
        self,
        model,
        config,
    ):
        indices = create_random_generator(42).integers(
            0,
            model.observation_count,
            size=(100, config.horizon),
            dtype=np.int64,
        )

        expected = model.historical_gross_returns[indices]

        actual = generate_bootstrap_return_batch(
            model,
            config,
            create_random_generator(42),
            100,
        )

        np.testing.assert_array_equal(
            actual,
            expected,
        )

    def test_complete_row_sampling(
        self,
        model,
        config,
    ):
        result = generate_bootstrap_return_batch(
            model,
            config,
            create_random_generator(42),
            100,
        )

        historical_rows = {tuple(row) for row in model.historical_gross_returns}

        for row in result.reshape(-1, 3):
            assert tuple(row) in historical_rows

    def test_reproducibility(self, model, config):
        first = generate_bootstrap_return_batch(
            model,
            config,
            create_random_generator(42),
            100,
        )

        second = generate_bootstrap_return_batch(
            model,
            config,
            create_random_generator(42),
            100,
        )

        np.testing.assert_array_equal(
            first,
            second,
        )

    def test_different_seeds(self, model, config):
        first = generate_bootstrap_return_batch(
            model,
            config,
            create_random_generator(42),
            100,
        )

        second = generate_bootstrap_return_batch(
            model,
            config,
            create_random_generator(123),
            100,
        )

        assert not np.array_equal(
            first,
            second,
        )

    def test_generator_state_advances(
        self,
        model,
        config,
    ):
        generator = create_random_generator(42)

        first = generate_bootstrap_return_batch(
            model,
            config,
            generator,
            100,
        )

        second = generate_bootstrap_return_batch(
            model,
            config,
            generator,
            100,
        )

        assert not np.array_equal(
            first,
            second,
        )

    def test_batched_generation(
        self,
        model,
        config,
    ):
        generator = create_random_generator(42)

        first = generate_bootstrap_return_batch(
            model,
            config,
            generator,
            50,
        )

        second = generate_bootstrap_return_batch(
            model,
            config,
            generator,
            50,
        )

        reference = generate_bootstrap_return_batch(
            model,
            config,
            create_random_generator(42),
            100,
        )

        np.testing.assert_array_equal(
            np.concatenate(
                [first, second],
                axis=0,
            ),
            reference,
        )

    def test_sampling_with_replacement(
        self,
        model,
        config,
    ):
        result = generate_bootstrap_return_batch(
            model,
            config,
            create_random_generator(42),
            1,
        )

        assert config.horizon > model.observation_count

        unique_rows = np.unique(
            result[0],
            axis=0,
        )

        assert len(unique_rows) <= (model.observation_count)

    def test_batch_limit(self, model, config):
        with pytest.raises(SimulationResourceError):
            generate_bootstrap_return_batch(
                model,
                config,
                create_random_generator(42),
                501,
            )

    def test_invalid_generator(
        self,
        model,
        config,
    ):
        with pytest.raises(SimulationValidationError):
            generate_bootstrap_return_batch(
                model,
                config,
                None,
                100,
            )

    def test_invalid_model(self, config):
        with pytest.raises(SimulationValidationError):
            generate_bootstrap_return_batch(
                None,
                config,
                create_random_generator(42),
                100,
            )

    @pytest.mark.parametrize(
        "historical",
        [
            [[1.0, 1.0, 1.0]],
            np.ones((2, 3), dtype=np.float32),
            np.ones((2, 3), dtype=np.int64),
            np.ones(3),
            np.ones((1, 3)),
            np.ones((0, 3)),
            np.ones((3, 2)),
            np.ones((2, 3, 1)),
            np.full((2, 3), np.nan),
            np.full((2, 3), np.inf),
            np.zeros((2, 3)),
            np.full((2, 3), -1.0),
        ],
    )
    def test_invalid_historical_parameters(
        self,
        model,
        config,
        historical,
    ):
        invalid = replace(
            model,
            historical_gross_returns=historical,
        )

        with pytest.raises(SimulationValidationError):
            generate_bootstrap_return_batch(
                invalid,
                config,
                create_random_generator(42),
                100,
            )

    def test_result_independent_from_model(
        self,
        model,
        config,
    ):
        original = model.historical_gross_returns.copy()

        batch = generate_bootstrap_return_batch(
            model,
            config,
            create_random_generator(42),
            100,
        )

        batch[0, 0, 0] = 999.0

        np.testing.assert_array_equal(
            model.historical_gross_returns,
            original,
        )


class TestBootstrapStatistics:
    def test_uniform_sampling_frequencies(
        self,
        model,
    ):
        config = SimulationConfig(
            method="historical_bootstrap",
            num_simulations=100_000,
            horizon=1,
            batch_size=10_000,
        )

        generator = create_random_generator(42)

        observations = np.concatenate(
            [
                generate_bootstrap_return_batch(
                    model,
                    config,
                    generator,
                    10_000,
                )
                for _ in range(10)
            ],
            axis=0,
        ).reshape(-1, 3)

        historical = model.historical_gross_returns

        expected_count = len(observations) / len(historical)

        probability = 1.0 / len(historical)

        standard_error = np.sqrt(len(observations) * probability * (1.0 - probability))

        for row in historical:
            count = np.count_nonzero((observations == row).all(axis=1))

            assert abs(count - expected_count) <= 5.0 * standard_error

    def test_empirical_mean_and_covariance(
        self,
        model,
    ):
        config = SimulationConfig(
            method="historical_bootstrap",
            num_simulations=100_000,
            horizon=1,
            batch_size=10_000,
        )

        generator = create_random_generator(42)

        observations = np.concatenate(
            [
                generate_bootstrap_return_batch(
                    model,
                    config,
                    generator,
                    10_000,
                )
                for _ in range(10)
            ],
            axis=0,
        ).reshape(-1, 3)

        historical = model.historical_gross_returns

        expected_mean = historical.mean(axis=0)

        standard_errors = np.sqrt(historical.var(axis=0, ddof=0) / len(observations))

        assert (np.abs(observations.mean(axis=0) - expected_mean) <= 5.0 * standard_errors).all()

        expected_covariance = np.cov(
            historical,
            rowvar=False,
            ddof=0,
        )

        empirical_covariance = np.cov(
            observations,
            rowvar=False,
            ddof=1,
        )

        np.testing.assert_allclose(
            empirical_covariance,
            expected_covariance,
            atol=1e-6,
            rtol=0.03,
        )

    def test_deterministic_bootstrap(self):
        config = SimulationConfig(
            method="historical_bootstrap",
            num_simulations=100,
            horizon=20,
        )

        returns = pd.DataFrame(
            {
                "AAPL": [0.01] * 5,
                "MSFT": [-0.01] * 5,
            }
        )

        model = prepare_bootstrap_model(
            returns,
            config,
        )

        actual = generate_bootstrap_return_batch(
            model,
            config,
            create_random_generator(42),
            100,
        )

        expected = np.broadcast_to(
            [1.01, 0.99],
            (100, 20, 2),
        )

        np.testing.assert_array_equal(
            actual,
            expected,
        )

    def test_perfect_dependence_preserved(self):
        config = SimulationConfig(
            method="historical_bootstrap",
            num_simulations=100,
            horizon=20,
        )

        returns = pd.DataFrame(
            {
                "A": [0.01, -0.02, 0.03],
                "B": [0.01, -0.02, 0.03],
            }
        )

        model = prepare_bootstrap_model(
            returns,
            config,
        )

        batch = generate_bootstrap_return_batch(
            model,
            config,
            create_random_generator(42),
            100,
        )

        np.testing.assert_array_equal(
            batch[:, :, 0],
            batch[:, :, 1],
        )
