"""Mathematical and numerical tests for GBM calibration."""

from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

from quantscope.simulation.config import SimulationConfig
from quantscope.simulation.exceptions import (
    SimulationResourceError,
    SimulationValidationError,
)
from quantscope.simulation.gbm import (
    GBMCalibration,
    calibrate_gbm,
)


@pytest.fixture
def known_log_returns():
    return np.array(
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


@pytest.fixture
def prices(known_log_returns):
    initial = np.array([100.0, 200.0, 400.0])

    cumulative = np.vstack(
        [
            np.zeros(3),
            np.cumsum(
                known_log_returns,
                axis=0,
            ),
        ]
    )

    return pd.DataFrame(
        initial * np.exp(cumulative),
        index=pd.date_range(
            "2024-01-02",
            periods=9,
        ),
        columns=["AAPL", "MSFT", "SPY"],
    )


@pytest.fixture
def config():
    return SimulationConfig(
        num_simulations=100,
        horizon=12,
        periods_per_year=12,
    )


@pytest.fixture
def calibration(prices, config):
    return calibrate_gbm(
        prices,
        config,
    )


class TestGBMCalibration:
    def test_result_type(self, calibration):
        assert isinstance(
            calibration,
            GBMCalibration,
        )

    def test_immutable_result(self, calibration):
        with pytest.raises(FrozenInstanceError):
            calibration.periods_per_year = 252

    def test_asset_count(self, calibration):
        assert calibration.asset_count == 3

    def test_observation_count(self, calibration):
        assert calibration.observation_count == 8

    def test_asset_labels(self, calibration):
        assert calibration.assets == (
            "AAPL",
            "MSFT",
            "SPY",
        )

    def test_log_returns_shape(self, calibration):
        assert calibration.log_returns.shape == (
            8,
            3,
        )

    def test_log_return_values(
        self,
        calibration,
        known_log_returns,
    ):
        np.testing.assert_allclose(
            calibration.log_returns.to_numpy(),
            known_log_returns,
            atol=1e-14,
            rtol=0.0,
        )

    def test_initial_prices(
        self,
        calibration,
        prices,
    ):
        np.testing.assert_allclose(
            calibration.initial_prices,
            prices.iloc[-1],
        )

    def test_date_alignment(
        self,
        calibration,
        prices,
    ):
        pd.testing.assert_index_equal(
            calibration.log_returns.index,
            prices.index[1:],
        )

    def test_periodic_mean(
        self,
        calibration,
        known_log_returns,
    ):
        expected = known_log_returns.mean(axis=0)

        np.testing.assert_allclose(
            calibration.periodic_log_mean,
            expected,
            atol=1e-14,
        )

    def test_periodic_covariance(
        self,
        calibration,
        known_log_returns,
    ):
        expected = np.cov(
            known_log_returns,
            rowvar=False,
            ddof=1,
        )

        np.testing.assert_allclose(
            calibration.periodic_log_covariance,
            expected,
            atol=1e-14,
        )

    def test_covariance_shape(self, calibration):
        assert calibration.periodic_log_covariance.shape == (3, 3)

    def test_covariance_labels(self, calibration):
        covariance = calibration.periodic_log_covariance

        assert covariance.index.tolist() == list(calibration.assets)

        assert covariance.columns.tolist() == list(calibration.assets)

    def test_covariance_symmetry(self, calibration):
        covariance = calibration.periodic_log_covariance

        np.testing.assert_allclose(
            covariance,
            covariance.T,
            atol=1e-14,
        )

    def test_covariance_positive_semidefinite(
        self,
        calibration,
    ):
        eigenvalues = np.linalg.eigvalsh(calibration.periodic_log_covariance)

        assert eigenvalues.min() >= -1e-12

    def test_annualized_log_mean(
        self,
        calibration,
        known_log_returns,
    ):
        expected = known_log_returns.mean(axis=0) * 12

        np.testing.assert_allclose(
            calibration.annualized_log_mean,
            expected,
            atol=1e-14,
        )

    def test_annualized_covariance(
        self,
        calibration,
        known_log_returns,
    ):
        expected = (
            np.cov(
                known_log_returns,
                rowvar=False,
                ddof=1,
            )
            * 12
        )

        np.testing.assert_allclose(
            calibration.annualized_covariance,
            expected,
            atol=1e-14,
        )

    def test_annualized_volatility(
        self,
        calibration,
        known_log_returns,
    ):
        expected = known_log_returns.std(
            axis=0,
            ddof=1,
        ) * np.sqrt(12)

        np.testing.assert_allclose(
            calibration.annualized_volatility,
            expected,
            atol=1e-14,
        )

    def test_annualized_drift(
        self,
        calibration,
        known_log_returns,
    ):
        expected = 12 * (
            known_log_returns.mean(axis=0)
            + 0.5
            * known_log_returns.var(
                axis=0,
                ddof=1,
            )
        )

        np.testing.assert_allclose(
            calibration.annualized_drift,
            expected,
            atol=1e-14,
        )

    def test_drift_reconciliation(
        self,
        calibration,
    ):
        reconstructed = calibration.annualized_drift - 0.5 * calibration.annualized_volatility**2

        np.testing.assert_allclose(
            reconstructed,
            calibration.annualized_log_mean,
            atol=1e-14,
        )

    def test_periods_per_year(self, calibration):
        assert calibration.periods_per_year == 12

    def test_default_configuration(self, prices):
        result = calibrate_gbm(prices)

        assert result.periods_per_year == 252

    def test_custom_annualization(self, prices):
        monthly = calibrate_gbm(
            prices,
            SimulationConfig(periods_per_year=12),
        )

        daily = calibrate_gbm(
            prices,
            SimulationConfig(periods_per_year=252),
        )

        np.testing.assert_allclose(
            daily.annualized_drift,
            monthly.annualized_drift * 21,
        )

        np.testing.assert_allclose(
            daily.annualized_volatility,
            monthly.annualized_volatility * np.sqrt(21),
        )

    def test_asset_order_preserved(
        self,
        prices,
        config,
    ):
        reordered = prices[["SPY", "MSFT", "AAPL"]]

        result = calibrate_gbm(
            reordered,
            config,
        )

        assert result.assets == (
            "SPY",
            "MSFT",
            "AAPL",
        )

    def test_inputs_not_modified(
        self,
        prices,
        config,
    ):
        original = prices.copy(deep=True)

        calibrate_gbm(
            prices,
            config,
        )

        pd.testing.assert_frame_equal(
            prices,
            original,
        )

    def test_repeatability(
        self,
        prices,
        config,
    ):
        first = calibrate_gbm(
            prices,
            config,
        )

        second = calibrate_gbm(
            prices,
            config,
        )

        pd.testing.assert_frame_equal(
            first.periodic_log_covariance,
            second.periodic_log_covariance,
        )

        pd.testing.assert_series_equal(
            first.annualized_drift,
            second.annualized_drift,
        )


class TestGBMDegenerateCalibration:
    def test_single_asset(
        self,
        prices,
        config,
    ):
        result = calibrate_gbm(
            prices[["AAPL"]],
            config,
        )

        assert result.asset_count == 1

        assert result.periodic_log_covariance.shape == (1, 1)

    def test_constant_price_asset(self, config):
        prices = pd.DataFrame({"AAPL": [100.0] * 10})

        result = calibrate_gbm(
            prices,
            config,
        )

        assert result.periodic_log_mean.iloc[0] == 0.0

        assert result.annualized_volatility.iloc[0] == 0.0

        assert result.annualized_drift.iloc[0] == 0.0

    def test_deterministic_growth(self, config):
        log_growth = 0.02

        prices = pd.DataFrame({"AAPL": 100.0 * np.exp(np.arange(10) * log_growth)})

        result = calibrate_gbm(
            prices,
            config,
        )

        assert result.periodic_log_mean.iloc[0] == (pytest.approx(log_growth))

        assert result.annualized_volatility.iloc[0] == (pytest.approx(0.0, abs=1e-12))

        assert result.annualized_drift.iloc[0] == (pytest.approx(log_growth * 12))

    def test_perfectly_correlated_assets(
        self,
        config,
    ):
        prices = pd.DataFrame(
            {
                "A": [100.0, 110.0, 105.0, 120.0],
                "B": [100.0, 110.0, 105.0, 120.0],
            }
        )

        result = calibrate_gbm(
            prices,
            config,
        )

        covariance = result.periodic_log_covariance.to_numpy()

        assert np.linalg.matrix_rank(covariance) == 1

        assert covariance[0, 0] == pytest.approx(covariance[0, 1])

    def test_constant_and_variable_asset(
        self,
        config,
    ):
        prices = pd.DataFrame(
            {
                "A": [100.0] * 4,
                "B": [100.0, 110.0, 105.0, 120.0],
            }
        )

        result = calibrate_gbm(
            prices,
            config,
        )

        assert result.annualized_volatility["A"] == 0.0
        assert result.annualized_volatility["B"] > 0.0

        assert (
            result.periodic_log_covariance.loc[
                "A",
                "B",
            ]
            == 0.0
        )

    def test_negative_drift(self, config):
        prices = pd.DataFrame({"AAPL": 100.0 * np.exp(np.arange(10) * -0.02)})

        result = calibrate_gbm(
            prices,
            config,
        )

        assert result.annualized_drift.iloc[0] < 0.0

    def test_minimum_observations(self, config):
        prices = pd.DataFrame({"AAPL": [100.0, 110.0, 105.0]})

        result = calibrate_gbm(
            prices,
            config,
        )

        assert result.observation_count == 2

    def test_extreme_positive_prices(self, config):
        prices = pd.DataFrame(
            {
                "AAPL": [
                    1e-200,
                    1e200,
                    1e-100,
                ]
            }
        )

        result = calibrate_gbm(
            prices,
            config,
        )

        assert np.isfinite(result.log_returns.to_numpy()).all()

        assert np.isfinite(result.annualized_volatility).all()


class TestGBMCalibrationValidation:
    def test_invalid_configuration(self, prices):
        with pytest.raises(SimulationValidationError):
            calibrate_gbm(
                prices,
                config={},
            )

    def test_invalid_prices_type(self, config):
        with pytest.raises(SimulationValidationError):
            calibrate_gbm(
                [100.0, 105.0, 110.0],
                config,
            )

    def test_insufficient_observations(
        self,
        prices,
        config,
    ):
        with pytest.raises(SimulationValidationError):
            calibrate_gbm(
                prices.iloc[:2],
                config,
            )

    @pytest.mark.parametrize(
        "value",
        [0.0, -1.0, np.nan, np.inf],
    )
    def test_invalid_prices(
        self,
        prices,
        config,
        value,
    ):
        prices.iloc[0, 0] = value

        with pytest.raises(SimulationValidationError):
            calibrate_gbm(
                prices,
                config,
            )

    def test_resource_limit(self):
        prices = pd.DataFrame(
            np.ones((3, 100)),
            columns=[f"ASSET_{i}" for i in range(100)],
        )

        with pytest.raises(SimulationResourceError):
            calibrate_gbm(
                prices,
                SimulationConfig(),
            )
