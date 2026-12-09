"""Unit tests for financial simulation input validation."""

import numpy as np
import pandas as pd
import pytest

from quantscope.simulation.config import SimulationConfig
from quantscope.simulation.exceptions import (
    SimulationConfigurationError,
    SimulationResourceError,
    SimulationValidationError,
)
from quantscope.simulation.validation import (
    validate_batch_request,
    validate_simulation_assets,
    validate_simulation_config,
    validate_simulation_prices,
    validate_simulation_returns,
    validate_simulation_weights,
)


@pytest.fixture
def prices():
    return pd.DataFrame(
        {
            "AAPL": [100.0, 105.0, 103.0, 110.0],
            "MSFT": [200.0, 202.0, 210.0, 208.0],
            "SPY": [400.0, 405.0, 407.0, 410.0],
        },
        index=pd.date_range(
            "2024-01-02",
            periods=4,
        ),
    )


@pytest.fixture
def returns(prices):
    return prices.pct_change().iloc[1:]


@pytest.fixture
def weights():
    return pd.Series(
        [0.4, 0.35, 0.25],
        index=["AAPL", "MSFT", "SPY"],
    )


class TestSimulationConfigValidation:
    def test_valid_config(self):
        config = SimulationConfig()

        assert validate_simulation_config(config) is config

    @pytest.mark.parametrize(
        "config",
        [None, {}, "config", 42, False],
    )
    def test_invalid_config(self, config):
        with pytest.raises(SimulationValidationError):
            validate_simulation_config(config)


class TestSimulationAssets:
    def test_valid_assets(self):
        assets = ["MSFT", "AAPL", "SPY"]

        assert validate_simulation_assets(assets) == assets

    def test_single_asset(self):
        assert validate_simulation_assets(["AAPL"]) == ["AAPL"]

    @pytest.mark.parametrize(
        "assets",
        [
            [],
            ["AAPL", "AAPL"],
            [""],
            [" AAPL"],
            ["AAPL "],
            [None],
            [123],
            "AAPL",
            None,
        ],
    )
    def test_invalid_assets(self, assets):
        with pytest.raises(SimulationValidationError):
            validate_simulation_assets(assets)

    def test_maximum_assets(self):
        assets = [f"ASSET_{i}" for i in range(100)]

        assert len(validate_simulation_assets(assets)) == 100

    def test_excessive_assets(self):
        assets = [f"ASSET_{i}" for i in range(101)]

        with pytest.raises(SimulationResourceError):
            validate_simulation_assets(assets)


class TestSimulationPrices:
    def test_valid_prices(self, prices):
        validated = validate_simulation_prices(prices)

        pd.testing.assert_frame_equal(
            validated,
            prices,
        )

    def test_float64_conversion(self, prices):
        validated = validate_simulation_prices(prices.astype(np.int64))

        assert all(dtype == np.dtype("float64") for dtype in validated.dtypes)

    def test_independent_copy(self, prices):
        validated = validate_simulation_prices(prices)

        validated.iloc[0, 0] = 999.0

        assert prices.iloc[0, 0] == 100.0

    def test_single_asset(self, prices):
        validated = validate_simulation_prices(prices[["AAPL"]])

        assert validated.shape == (4, 1)

    def test_minimum_observations(self, prices):
        validated = validate_simulation_prices(prices.iloc[:3])

        assert len(validated) == 3

    @pytest.mark.parametrize(
        "value",
        [0.0, -1.0, np.nan, np.inf, -np.inf],
    )
    def test_invalid_price_values(
        self,
        prices,
        value,
    ):
        prices.iloc[0, 0] = value

        with pytest.raises(SimulationValidationError):
            validate_simulation_prices(prices)

    @pytest.mark.parametrize(
        "value",
        [None, [100, 105], np.array([100, 105])],
    )
    def test_invalid_price_type(self, value):
        with pytest.raises(SimulationValidationError):
            validate_simulation_prices(value)

    def test_series_rejected(self, prices):
        with pytest.raises(SimulationValidationError):
            validate_simulation_prices(prices["AAPL"])

    def test_empty_prices(self, prices):
        with pytest.raises(SimulationValidationError):
            validate_simulation_prices(prices.iloc[:0])

    def test_insufficient_observations(self, prices):
        with pytest.raises(SimulationValidationError):
            validate_simulation_prices(prices.iloc[:2])

    def test_duplicate_assets(self, prices):
        prices.columns = [
            "AAPL",
            "AAPL",
            "SPY",
        ]

        with pytest.raises(SimulationValidationError):
            validate_simulation_prices(prices)

    def test_duplicate_observations(self, prices):
        duplicated = pd.concat([prices.iloc[:1], prices])

        with pytest.raises(SimulationValidationError):
            validate_simulation_prices(duplicated)

    def test_unsorted_observations(self, prices):
        with pytest.raises(SimulationValidationError):
            validate_simulation_prices(prices.iloc[::-1])

    def test_multiindex_observations(self, prices):
        prices.index = pd.MultiIndex.from_arrays(
            [
                np.arange(len(prices)),
                np.zeros(len(prices)),
            ]
        )

        with pytest.raises(SimulationValidationError):
            validate_simulation_prices(prices)

    def test_multiindex_assets(self, prices):
        prices.columns = pd.MultiIndex.from_arrays(
            [
                ["equity", "equity", "etf"],
                ["AAPL", "MSFT", "SPY"],
            ]
        )

        with pytest.raises(SimulationValidationError):
            validate_simulation_prices(prices)

    @pytest.mark.parametrize(
        "dtype",
        [str, bool, complex],
    )
    def test_invalid_price_dtype(
        self,
        prices,
        dtype,
    ):
        with pytest.raises(SimulationValidationError):
            validate_simulation_prices(prices.astype(dtype))

    def test_constant_prices(self):
        prices = pd.DataFrame({"AAPL": [100.0] * 4})

        validated = validate_simulation_prices(prices)

        pd.testing.assert_frame_equal(
            validated,
            prices,
        )


class TestSimulationReturns:
    def test_valid_returns(self, returns):
        validated = validate_simulation_returns(returns)

        pd.testing.assert_frame_equal(
            validated,
            returns,
        )

    def test_minimum_observations(self, returns):
        validated = validate_simulation_returns(returns.iloc[:2])

        assert len(validated) == 2

    def test_insufficient_observations(self, returns):
        with pytest.raises(SimulationValidationError):
            validate_simulation_returns(returns.iloc[:1])

    @pytest.mark.parametrize(
        "value",
        [
            -1.0,
            -1.1,
            np.nan,
            np.inf,
            -np.inf,
        ],
    )
    def test_invalid_returns(
        self,
        returns,
        value,
    ):
        returns.iloc[0, 0] = value

        with pytest.raises(SimulationValidationError):
            validate_simulation_returns(returns)

    def test_large_positive_return(self, returns):
        returns.iloc[0, 0] = 10.0

        result = validate_simulation_returns(returns)

        assert result.iloc[0, 0] == 10.0

    def test_zero_returns(self):
        returns = pd.DataFrame({"AAPL": [0.0, 0.0, 0.0]})

        validated = validate_simulation_returns(returns)

        assert (validated == 0.0).all().all()

    def test_invalid_type(self):
        with pytest.raises(SimulationValidationError):
            validate_simulation_returns([0.01, 0.02])

    def test_duplicate_assets(self, returns):
        returns.columns = [
            "AAPL",
            "AAPL",
            "SPY",
        ]

        with pytest.raises(SimulationValidationError):
            validate_simulation_returns(returns)

    def test_unsorted_returns(self, returns):
        with pytest.raises(SimulationValidationError):
            validate_simulation_returns(returns.iloc[::-1])

    def test_independent_copy(self, returns):
        original = returns.copy()

        validated = validate_simulation_returns(returns)

        validated.iloc[0, 0] = 0.9

        pd.testing.assert_frame_equal(
            original,
            returns,
        )


class TestSimulationWeights:
    def test_valid_weights(self, weights):
        validated = validate_simulation_weights(
            weights,
            ["AAPL", "MSFT", "SPY"],
        )

        np.testing.assert_allclose(
            validated,
            weights,
        )

    def test_weight_alignment(self, weights):
        validated = validate_simulation_weights(
            weights,
            ["SPY", "AAPL", "MSFT"],
        )

        assert validated.index.tolist() == [
            "SPY",
            "AAPL",
            "MSFT",
        ]

        np.testing.assert_allclose(
            validated,
            [0.25, 0.4, 0.35],
        )

    def test_single_asset(self):
        weights = pd.Series(
            [1.0],
            index=["AAPL"],
        )

        validated = validate_simulation_weights(
            weights,
            ["AAPL"],
        )

        assert validated.iloc[0] == 1.0

    def test_zero_weight_allowed(self):
        weights = pd.Series(
            [1.0, 0.0],
            index=["AAPL", "MSFT"],
        )

        validated = validate_simulation_weights(
            weights,
            ["AAPL", "MSFT"],
        )

        assert validated.iloc[1] == 0.0

    @pytest.mark.parametrize(
        "values",
        [
            [0.2, 0.2, 0.2],
            [0.5, 0.5, 0.5],
            [-0.1, 0.5, 0.6],
            [1.1, 0.0, -0.1],
            [np.nan, 0.5, 0.5],
            [np.inf, 0.5, 0.5],
        ],
    )
    def test_invalid_weights(
        self,
        weights,
        values,
    ):
        invalid = pd.Series(
            values,
            index=weights.index,
        )

        with pytest.raises(SimulationValidationError):
            validate_simulation_weights(
                invalid,
                weights.index.tolist(),
            )

    def test_missing_asset(self, weights):
        with pytest.raises(SimulationValidationError):
            validate_simulation_weights(
                weights,
                ["AAPL", "MSFT", "SPY", "GLD"],
            )

    def test_unexpected_asset(self, weights):
        with pytest.raises(SimulationValidationError):
            validate_simulation_weights(
                weights,
                ["AAPL", "MSFT"],
            )

    def test_invalid_weight_type(self):
        with pytest.raises(SimulationValidationError):
            validate_simulation_weights(
                [0.5, 0.5],
                ["AAPL", "MSFT"],
            )

    def test_input_not_modified(self, weights):
        original = weights.copy()

        validate_simulation_weights(
            weights,
            ["SPY", "MSFT", "AAPL"],
        )

        pd.testing.assert_series_equal(
            original,
            weights,
        )


class TestBatchValidation:
    def test_valid_batch(self):
        assert (
            validate_batch_request(
                SimulationConfig(),
                asset_count=15,
                num_paths=100,
            )
            == 100
        )

    def test_exact_batch_limit(self):
        config = SimulationConfig()

        limit = config.effective_batch_size(15)

        assert (
            validate_batch_request(
                config,
                asset_count=15,
                num_paths=limit,
            )
            == limit
        )

    def test_numpy_path_count(self):
        result = validate_batch_request(
            SimulationConfig(),
            asset_count=15,
            num_paths=np.int64(100),
        )

        assert result == 100
        assert type(result) is int

    def test_excessive_batch(self):
        with pytest.raises(SimulationResourceError):
            validate_batch_request(
                SimulationConfig(),
                asset_count=15,
                num_paths=530,
            )

    def test_excessive_asset_workload(self):
        with pytest.raises(SimulationResourceError):
            validate_batch_request(
                SimulationConfig(),
                asset_count=100,
                num_paths=1,
            )

    @pytest.mark.parametrize(
        "num_paths",
        [
            0,
            -1,
            1.5,
            100.0,
            True,
            np.bool_(False),
            "100",
            None,
        ],
    )
    def test_invalid_path_count(
        self,
        num_paths,
    ):
        with pytest.raises(SimulationValidationError):
            validate_batch_request(
                SimulationConfig(),
                asset_count=15,
                num_paths=num_paths,
            )

    def test_invalid_asset_count(self):
        with pytest.raises(SimulationConfigurationError):
            validate_batch_request(
                SimulationConfig(),
                asset_count=0,
                num_paths=100,
            )

    def test_invalid_configuration(self):
        with pytest.raises(SimulationValidationError):
            validate_batch_request(
                None,
                asset_count=15,
                num_paths=100,
            )
