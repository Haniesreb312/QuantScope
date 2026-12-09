"""Tests for correlated multivariate Monte Carlo return generation."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from quantscope.simulation.config import SimulationConfig
from quantscope.simulation.exceptions import (
    SimulationCalculationError,
    SimulationResourceError,
    SimulationValidationError,
)
from quantscope.simulation.gbm import calibrate_gbm
from quantscope.simulation.multivariate import (
    CorrelatedReturnModel,
    factorize_covariance,
    generate_correlated_log_returns,
    generate_gbm_return_batch,
    log_returns_to_gross_returns,
    prepare_correlated_model,
    prepare_gbm_model,
)
from quantscope.simulation.random import create_random_generator

ASSETS = ["A", "B", "C"]


@pytest.fixture
def mean():
    return pd.Series(
        [0.001, -0.0005, 0.002],
        index=ASSETS,
    )


@pytest.fixture
def covariance():
    return pd.DataFrame(
        [
            [0.0004, 0.00012, -0.00004],
            [0.00012, 0.0001, 0.00002],
            [-0.00004, 0.00002, 0.0009],
        ],
        index=ASSETS,
        columns=ASSETS,
    )


@pytest.fixture
def config():
    return SimulationConfig(
        num_simulations=1000,
        horizon=20,
        batch_size=500,
        seed=42,
    )


@pytest.fixture
def model(mean, covariance):
    return prepare_correlated_model(
        mean,
        covariance,
    )


@pytest.fixture
def prices():
    return pd.DataFrame(
        {
            "A": [100.0, 105.0, 103.0, 110.0, 112.0],
            "B": [200.0, 202.0, 210.0, 208.0, 215.0],
            "C": [400.0, 405.0, 407.0, 410.0, 408.0],
        }
    )


class TestCovarianceFactorization:
    def test_factor_shape(self, covariance):
        factor = factorize_covariance(covariance)

        assert factor.shape == (3, 3)

    def test_factor_reconstruction(self, covariance):
        factor = factorize_covariance(covariance)

        np.testing.assert_allclose(
            factor @ factor.T,
            covariance.to_numpy(),
            atol=1e-14,
            rtol=1e-10,
        )

    def test_zero_covariance(self):
        covariance = pd.DataFrame(
            np.zeros((3, 3)),
            index=ASSETS,
            columns=ASSETS,
        )

        factor = factorize_covariance(covariance)

        np.testing.assert_array_equal(
            factor,
            np.zeros((3, 3)),
        )

    def test_single_asset(self):
        covariance = pd.DataFrame(
            [[0.04]],
            index=["A"],
            columns=["A"],
        )

        factor = factorize_covariance(covariance)

        assert factor.shape == (1, 1)
        assert abs(factor[0, 0]) == pytest.approx(0.2)

    @pytest.mark.parametrize(
        "scale",
        [1e-20, 1e-10, 1.0, 1e10, 1e20],
    )
    def test_covariance_scaling(
        self,
        covariance,
        scale,
    ):
        scaled = covariance * scale

        factor = factorize_covariance(scaled)

        np.testing.assert_allclose(
            (factor @ factor.T) / scale,
            covariance,
            atol=1e-14,
            rtol=1e-10,
        )

    @pytest.mark.parametrize(
        "correlation",
        [1.0, -1.0],
    )
    def test_singular_covariance(
        self,
        correlation,
    ):
        covariance = pd.DataFrame(
            [
                [0.04, correlation * 0.02],
                [correlation * 0.02, 0.01],
            ],
            index=["A", "B"],
            columns=["A", "B"],
        )

        factor = factorize_covariance(covariance)

        np.testing.assert_allclose(
            factor @ factor.T,
            covariance,
            atol=1e-12,
        )

    def test_rounding_negative_eigenvalue(self):
        covariance = pd.DataFrame(
            [
                [1.0, 1.0 + 1e-12],
                [1.0 + 1e-12, 1.0],
            ],
            index=["A", "B"],
            columns=["A", "B"],
        )

        factor = factorize_covariance(covariance)

        assert np.isfinite(factor).all()

        np.testing.assert_allclose(
            factor @ factor.T,
            covariance,
            atol=1e-10,
        )

    def test_indefinite_covariance(self):
        covariance = pd.DataFrame(
            [[1.0, 2.0], [2.0, 1.0]],
            index=["A", "B"],
            columns=["A", "B"],
        )

        with pytest.raises(SimulationValidationError):
            factorize_covariance(covariance)

    def test_asymmetric_covariance(self, covariance):
        covariance.iloc[0, 1] = 0.1

        with pytest.raises(SimulationValidationError):
            factorize_covariance(covariance)

    @pytest.mark.parametrize(
        "value",
        [np.nan, np.inf, -np.inf],
    )
    def test_nonfinite_covariance(
        self,
        covariance,
        value,
    ):
        covariance.iloc[0, 0] = value

        with pytest.raises(SimulationValidationError):
            factorize_covariance(covariance)

    def test_invalid_type(self):
        with pytest.raises(SimulationValidationError):
            factorize_covariance(np.eye(3))

    def test_input_not_modified(self, covariance):
        original = covariance.copy()

        factorize_covariance(covariance)

        pd.testing.assert_frame_equal(
            covariance,
            original,
        )

    def test_eigendecomposition_failure(
        self,
        covariance,
        monkeypatch,
    ):
        def fail(*args, **kwargs):
            raise np.linalg.LinAlgError("Synthetic decomposition failure.")

        monkeypatch.setattr(
            np.linalg,
            "eigh",
            fail,
        )

        with pytest.raises(SimulationCalculationError):
            factorize_covariance(covariance)


class TestPreparedModel:
    def test_model_type(self, model):
        assert isinstance(
            model,
            CorrelatedReturnModel,
        )

    def test_asset_count(self, model):
        assert model.asset_count == 3

    def test_asset_order(self, model):
        assert model.assets == tuple(ASSETS)

    def test_mean_values(self, model, mean):
        np.testing.assert_array_equal(
            model.periodic_log_mean,
            mean.to_numpy(),
        )

    def test_readonly_parameters(self, model):
        assert not model.periodic_log_mean.flags.writeable
        assert not model.covariance_factor.flags.writeable

    def test_covariance_alignment(
        self,
        mean,
        covariance,
    ):
        reordered = covariance.loc[
            ["C", "A", "B"],
            ["B", "C", "A"],
        ]

        model = prepare_correlated_model(
            mean,
            reordered,
        )

        np.testing.assert_allclose(
            model.covariance_factor @ model.covariance_factor.T,
            covariance,
            atol=1e-14,
        )

    def test_missing_asset(
        self,
        mean,
        covariance,
    ):
        reduced = covariance.loc[
            ["A", "B"],
            ["A", "B"],
        ]

        with pytest.raises(SimulationValidationError):
            prepare_correlated_model(
                mean,
                reduced,
            )

    def test_invalid_mean(self, covariance):
        with pytest.raises(SimulationValidationError):
            prepare_correlated_model(
                [0.01, 0.02, 0.03],
                covariance,
            )

    def test_nonfinite_mean(
        self,
        mean,
        covariance,
    ):
        mean.iloc[0] = np.inf

        with pytest.raises(SimulationValidationError):
            prepare_correlated_model(
                mean,
                covariance,
            )

    def test_mean_independent_copy(
        self,
        mean,
        covariance,
    ):
        model = prepare_correlated_model(
            mean,
            covariance,
        )

        mean.iloc[0] = 999.0

        assert model.periodic_log_mean[0] == 0.001

    def test_prepare_gbm(self, prices, config):
        calibration = calibrate_gbm(
            prices,
            config,
        )

        model = prepare_gbm_model(
            calibration,
            config,
        )

        assert model.assets == calibration.assets

        np.testing.assert_allclose(
            model.periodic_log_mean,
            calibration.periodic_log_mean,
        )

    def test_frequency_mismatch(
        self,
        prices,
        config,
    ):
        calibration = calibrate_gbm(
            prices,
            config,
        )

        changed = replace(
            config,
            periods_per_year=12,
        )

        with pytest.raises(SimulationValidationError):
            prepare_gbm_model(
                calibration,
                changed,
            )

    def test_invalid_calibration(self, config):
        with pytest.raises(SimulationValidationError):
            prepare_gbm_model(None, config)

    def test_inconsistent_calibration_assets(
        self,
        prices,
        config,
    ):
        calibration = calibrate_gbm(
            prices,
            config,
        )

        modified = replace(
            calibration,
            initial_prices=(calibration.initial_prices.iloc[::-1]),
        )

        with pytest.raises(SimulationValidationError):
            prepare_gbm_model(
                modified,
                config,
            )


class TestCorrelatedGeneration:
    def test_output_shape(self, model, config):
        result = generate_correlated_log_returns(
            model,
            config,
            create_random_generator(42),
            100,
        )

        assert result.shape == (100, 20, 3)

    def test_output_dtype(self, model, config):
        result = generate_correlated_log_returns(
            model,
            config,
            create_random_generator(42),
            100,
        )

        assert result.dtype == np.float64
        assert np.isfinite(result).all()

    def test_reproducibility(self, model, config):
        first = generate_correlated_log_returns(
            model,
            config,
            create_random_generator(42),
            100,
        )

        second = generate_correlated_log_returns(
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
        first = generate_correlated_log_returns(
            model,
            config,
            create_random_generator(42),
            100,
        )

        second = generate_correlated_log_returns(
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

        first = generate_correlated_log_returns(
            model,
            config,
            generator,
            100,
        )

        second = generate_correlated_log_returns(
            model,
            config,
            generator,
            100,
        )

        assert not np.array_equal(first, second)

    def test_reference_transformation(
        self,
        model,
        config,
    ):
        generator = create_random_generator(42)

        independent = generator.standard_normal((10, config.horizon, 3))

        expected = independent @ model.covariance_factor.T + model.periodic_log_mean

        actual = generate_correlated_log_returns(
            model,
            config,
            create_random_generator(42),
            10,
        )

        np.testing.assert_array_equal(
            actual,
            expected,
        )

    def test_batched_generation(
        self,
        model,
        config,
    ):
        generator = create_random_generator(42)

        first = generate_correlated_log_returns(
            model,
            config,
            generator,
            50,
        )

        second = generate_correlated_log_returns(
            model,
            config,
            generator,
            50,
        )

        combined = np.concatenate(
            [first, second],
            axis=0,
        )

        reference = generate_correlated_log_returns(
            model,
            config,
            create_random_generator(42),
            100,
        )

        np.testing.assert_allclose(
            combined,
            reference,
            atol=1e-15,
            rtol=1e-12,
        )

    def test_batch_limit(self, model, config):
        with pytest.raises(SimulationResourceError):
            generate_correlated_log_returns(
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
            generate_correlated_log_returns(
                model,
                config,
                None,
                100,
            )

    def test_invalid_model(self, config):
        with pytest.raises(SimulationValidationError):
            generate_correlated_log_returns(
                None,
                config,
                create_random_generator(42),
                100,
            )

    @pytest.mark.parametrize(
        "changes",
        [
            {
                "periodic_log_mean": np.zeros(2),
            },
            {
                "covariance_factor": np.eye(2),
            },
            {
                "periodic_log_mean": np.array([0.0, np.nan, 0.0]),
            },
            {
                "covariance_factor": (np.full((3, 3), np.inf)),
            },
            {
                "periodic_log_mean": [0.0, 0.0, 0.0],
            },
            {
                "periodic_log_mean": np.zeros(
                    3,
                    dtype=np.float32,
                ),
            },
        ],
    )
    def test_invalid_model_parameters(
        self,
        model,
        config,
        changes,
    ):
        invalid = replace(
            model,
            **changes,
        )

        with pytest.raises(SimulationValidationError):
            generate_correlated_log_returns(
                invalid,
                config,
                create_random_generator(42),
                100,
            )

    def test_deterministic_returns(
        self,
        mean,
        config,
    ):
        covariance = pd.DataFrame(
            np.zeros((3, 3)),
            index=ASSETS,
            columns=ASSETS,
        )

        model = prepare_correlated_model(
            mean,
            covariance,
        )

        result = generate_correlated_log_returns(
            model,
            config,
            create_random_generator(42),
            100,
        )

        expected = np.broadcast_to(
            mean.to_numpy(),
            result.shape,
        )

        np.testing.assert_array_equal(
            result,
            expected,
        )

    def test_empirical_mean_and_covariance(
        self,
        model,
        mean,
        covariance,
    ):
        config = SimulationConfig(
            num_simulations=100_000,
            horizon=1,
            batch_size=10_000,
        )

        generator = create_random_generator(42)

        batches = [
            generate_correlated_log_returns(
                model,
                config,
                generator,
                10_000,
            )
            for _ in range(10)
        ]

        observations = np.concatenate(
            batches,
            axis=0,
        ).reshape(-1, 3)

        theoretical_mean = mean.to_numpy()
        theoretical_covariance = covariance.to_numpy()

        standard_errors = np.sqrt(np.diag(theoretical_covariance) / len(observations))

        mean_errors = np.abs(observations.mean(axis=0) - theoretical_mean)

        assert (mean_errors <= 5.0 * standard_errors).all()

        empirical_covariance = np.cov(
            observations,
            rowvar=False,
            ddof=1,
        )

        np.testing.assert_allclose(
            empirical_covariance,
            theoretical_covariance,
            atol=1.5e-5,
            rtol=0.03,
        )


class TestGrossReturnConversion:
    def test_gross_returns(self):
        logs = np.array([[[0.0, np.log(1.1), np.log(0.9)]]])

        result = log_returns_to_gross_returns(logs)

        np.testing.assert_allclose(
            result,
            [[[1.0, 1.1, 0.9]]],
        )

    def test_output_shape(self):
        values = np.zeros((10, 20, 3))

        result = log_returns_to_gross_returns(values)

        assert result.shape == values.shape

    def test_input_not_modified(self):
        values = np.array([[[0.01, -0.02]]])
        original = values.copy()

        log_returns_to_gross_returns(values)

        np.testing.assert_array_equal(
            values,
            original,
        )

    def test_very_small_positive_growth(self):
        result = log_returns_to_gross_returns(np.array([[[-500.0]]]))

        assert result[0, 0, 0] > 0.0

    @pytest.mark.parametrize(
        "values",
        [
            None,
            [0.01, 0.02],
            np.zeros((10, 3)),
            np.zeros((0, 3, 2)),
            np.zeros((2, 3, 2), dtype=np.int64),
            np.array([[[np.nan]]]),
            np.array([[[np.inf]]]),
        ],
    )
    def test_invalid_inputs(self, values):
        with pytest.raises(SimulationValidationError):
            log_returns_to_gross_returns(values)

    def test_exponential_overflow(self):
        with pytest.raises(SimulationCalculationError):
            log_returns_to_gross_returns(np.array([[[1000.0]]]))

    def test_exponential_underflow(self):
        with pytest.raises(SimulationCalculationError):
            log_returns_to_gross_returns(np.array([[[-1000.0]]]))

    def test_complete_gbm_batch(
        self,
        model,
        config,
    ):
        result = generate_gbm_return_batch(
            model,
            config,
            create_random_generator(42),
            100,
        )

        assert result.shape == (100, 20, 3)
        assert np.isfinite(result).all()
        assert (result > 0.0).all()

        expected = np.exp(
            generate_correlated_log_returns(
                model,
                config,
                create_random_generator(42),
                100,
            )
        )

        np.testing.assert_array_equal(
            result,
            expected,
        )


class TestTheoreticalGBMMoments:
    def test_terminal_wealth_distribution(self):
        initial_capital = 100.0
        annual_drift = 0.08
        annual_volatility = 0.20
        frequency = 252

        periodic_mean = (annual_drift - 0.5 * annual_volatility**2) / frequency

        periodic_variance = annual_volatility**2 / frequency

        mean = pd.Series(
            [periodic_mean],
            index=["A"],
        )

        covariance = pd.DataFrame(
            [[periodic_variance]],
            index=["A"],
            columns=["A"],
        )

        config = SimulationConfig(
            num_simulations=100_000,
            horizon=1,
            batch_size=10_000,
            periods_per_year=1,
        )

        # A single simulated increment represents a full year.
        model = prepare_correlated_model(
            mean * frequency,
            covariance * frequency,
        )

        generator = create_random_generator(42)

        terminal_values = np.concatenate(
            [
                initial_capital
                * generate_gbm_return_batch(
                    model,
                    config,
                    generator,
                    10_000,
                )[:, 0, 0]
                for _ in range(10)
            ]
        )

        theoretical_mean = initial_capital * np.exp(annual_drift)

        theoretical_variance = (
            initial_capital**2 * np.exp(2.0 * annual_drift) * np.expm1(annual_volatility**2)
        )

        theoretical_median = initial_capital * np.exp(annual_drift - 0.5 * annual_volatility**2)

        standard_error = np.sqrt(theoretical_variance / len(terminal_values))

        assert abs(terminal_values.mean() - theoretical_mean) < 5.0 * standard_error

        assert terminal_values.var(ddof=1) == (
            pytest.approx(
                theoretical_variance,
                rel=0.04,
            )
        )

        assert np.median(terminal_values) == (
            pytest.approx(
                theoretical_median,
                rel=0.01,
            )
        )
