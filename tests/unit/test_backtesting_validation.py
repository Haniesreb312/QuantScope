"""Tests for chronological backtesting input validation."""

import numpy as np
import pandas as pd
import pytest

from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.exceptions import (
    BacktestConfigurationError,
    BacktestDataError,
    BacktestValidationError,
)
from quantscope.backtesting.validation import (
    calculate_backtest_returns,
    validate_backtest_assets,
    validate_backtest_config,
    validate_backtest_prices,
    validate_backtest_weights,
    validate_benchmark_prices,
    validate_historical_index,
)


@pytest.fixture
def config():
    return BacktestConfig(
        lookback=4,
        min_training_observations=3,
    )


@pytest.fixture
def prices():
    return pd.DataFrame(
        {
            "AAPL": [100, 105, 103, 110, 108, 115, 120, 118],
            "MSFT": [200, 202, 205, 203, 210, 212, 215, 220],
            "SPY": [400, 404, 408, 406, 410, 414, 416, 420],
        },
        index=pd.bdate_range(
            "2024-01-02",
            periods=8,
        ),
    )


class TestConfigurationValidation:
    def test_valid_config(self, config):
        assert validate_backtest_config(config) is config

    @pytest.mark.parametrize(
        "value",
        [None, {}, [], "default", 1, True],
    )
    def test_invalid_config(self, value):
        with pytest.raises(BacktestConfigurationError):
            validate_backtest_config(value)


class TestAssetValidation:
    def test_valid_assets(self):
        assets = ["MSFT", "AAPL", "SPY"]

        assert validate_backtest_assets(assets) == assets

    def test_single_asset(self):
        assert validate_backtest_assets(["AAPL"]) == ["AAPL"]

    @pytest.mark.parametrize(
        "assets",
        [
            [],
            ["AAPL", "AAPL"],
            ["AAPL", ""],
            [" AAPL"],
            ["AAPL "],
            [None],
            [123],
            "AAPL",
            None,
            [f"ASSET_{i}" for i in range(101)],
        ],
    )
    def test_invalid_assets(self, assets):
        with pytest.raises(BacktestDataError):
            validate_backtest_assets(assets)


class TestHistoricalIndex:
    def test_valid_index(self, prices):
        assert validate_historical_index(prices.index).equals(prices.index)

    def test_weekend_gaps_are_allowed(self):
        index = pd.DatetimeIndex(["2024-01-05", "2024-01-08", "2024-01-09"])

        assert validate_historical_index(index).equals(index)

    @pytest.mark.parametrize(
        "index",
        [
            pd.RangeIndex(5),
            pd.Index(["2024-01-01", "2024-01-02"]),
            pd.DatetimeIndex([]),
            pd.DatetimeIndex(["2024-01-01"]),
            pd.DatetimeIndex(["2024-01-01", pd.NaT]),
            pd.DatetimeIndex(["2024-01-01", "2024-01-01"]),
            pd.DatetimeIndex(["2024-01-02", "2024-01-01"]),
            pd.date_range("2024-01-01", periods=5, tz="UTC"),
            pd.date_range(
                "2024-01-01 09:30",
                periods=5,
            ),
            pd.date_range(
                "2024-01-01",
                periods=5,
                freq="h",
            ),
            pd.MultiIndex.from_tuples(
                [
                    ("2024-01-01", "A"),
                    ("2024-01-02", "A"),
                ]
            ),
            None,
        ],
    )
    def test_invalid_index(self, index):
        with pytest.raises(BacktestDataError):
            validate_historical_index(index)

    @pytest.mark.parametrize(
        "minimum",
        [0, -1, True, 2.5, "2", None],
    )
    def test_invalid_minimum(self, prices, minimum):
        with pytest.raises(BacktestValidationError):
            validate_historical_index(
                prices.index,
                min_observations=minimum,
            )

    def test_minimum_observation_count(self, prices):
        with pytest.raises(BacktestDataError):
            validate_historical_index(
                prices.index,
                min_observations=9,
            )


class TestHistoricalPrices:
    def test_valid_prices(self, prices, config):
        actual = validate_backtest_prices(prices, config)

        pd.testing.assert_frame_equal(
            actual,
            prices.astype(np.float64),
        )

    def test_returns_independent_copy(self, prices, config):
        result = validate_backtest_prices(prices, config)
        result.iloc[0, 0] = 999.0

        assert prices.iloc[0, 0] == 100

    def test_single_asset(self, prices, config):
        actual = validate_backtest_prices(
            prices[["AAPL"]],
            config,
        )

        assert actual.shape == (8, 1)

    def test_asset_order_preserved(self, prices, config):
        ordered = prices[["SPY", "AAPL", "MSFT"]]

        actual = validate_backtest_prices(ordered, config)

        assert actual.columns.tolist() == [
            "SPY",
            "AAPL",
            "MSFT",
        ]

    def test_exact_minimum_history(self, prices, config):
        sample = prices.iloc[: config.minimum_price_observations]

        actual = validate_backtest_prices(sample, config)

        assert len(actual) == config.minimum_price_observations

    def test_insufficient_history(self, prices, config):
        with pytest.raises(BacktestDataError):
            validate_backtest_prices(
                prices.iloc[:5],
                config,
            )

    @pytest.mark.parametrize(
        "value",
        [None, [], {}, np.array([100, 101]), pd.Series([100, 101])],
    )
    def test_invalid_price_container(self, value, config):
        with pytest.raises(BacktestDataError):
            validate_backtest_prices(value, config)

    @pytest.mark.parametrize(
        "value",
        [0.0, -1.0, np.nan, np.inf, -np.inf],
    )
    def test_invalid_price_values(self, prices, config, value):
        invalid = prices.astype(np.float64)
        invalid.iloc[2, 0] = value

        with pytest.raises(BacktestDataError):
            validate_backtest_prices(invalid, config)

    @pytest.mark.parametrize(
        "dtype",
        ["str", "bool", "complex128"],
    )
    def test_invalid_price_types(self, prices, config, dtype):
        invalid = prices.astype(dtype)

        with pytest.raises(BacktestDataError):
            validate_backtest_prices(invalid, config)

    def test_duplicate_asset_columns(self, prices, config):
        prices.columns = ["AAPL", "AAPL", "SPY"]

        with pytest.raises(BacktestDataError):
            validate_backtest_prices(prices, config)

    def test_multiindex_columns(self, prices, config):
        prices.columns = pd.MultiIndex.from_tuples(
            [
                ("AAPL", "close"),
                ("MSFT", "close"),
                ("SPY", "close"),
            ]
        )

        with pytest.raises(BacktestDataError):
            validate_backtest_prices(prices, config)

    def test_unsorted_prices(self, prices, config):
        with pytest.raises(BacktestDataError):
            validate_backtest_prices(
                prices.iloc[::-1],
                config,
            )

    def test_empty_asset_universe(self, prices, config):
        with pytest.raises(BacktestDataError):
            validate_backtest_prices(
                prices.iloc[:, :0],
                config,
            )


class TestHistoricalReturns:
    def test_return_calculation(self, prices, config):
        actual = calculate_backtest_returns(
            prices,
            config,
        )

        expected = prices.astype(np.float64).pct_change().iloc[1:]

        pd.testing.assert_frame_equal(
            actual,
            expected,
        )

    def test_return_date_alignment(self, prices, config):
        actual = calculate_backtest_returns(
            prices,
            config,
        )

        assert actual.index.equals(prices.index[1:])
        assert len(actual) == len(prices) - 1

    def test_first_return(self, prices, config):
        actual = calculate_backtest_returns(
            prices,
            config,
        )

        assert actual.iloc[0]["AAPL"] == pytest.approx(0.05)
        assert actual.iloc[0]["MSFT"] == pytest.approx(0.01)

    def test_constant_prices(self, prices, config):
        constant = prices.astype(np.float64)
        constant.loc[:, :] = 100.0

        returns = calculate_backtest_returns(
            constant,
            config,
        )

        np.testing.assert_array_equal(
            returns.to_numpy(),
            np.zeros((7, 3)),
        )

    def test_extreme_return_overflow(self, prices, config):
        extreme = prices.astype(np.float64)

        extreme.iloc[0, 0] = 1e-300
        extreme.iloc[1, 0] = 1e300

        with pytest.raises(BacktestDataError):
            calculate_backtest_returns(extreme, config)

    def test_return_underflow(self, prices, config):
        extreme = prices.astype(np.float64)

        extreme.iloc[0, 0] = 1e300
        extreme.iloc[1, 0] = 1e-300

        with pytest.raises(BacktestDataError):
            calculate_backtest_returns(extreme, config)

    def test_price_input_not_mutated(self, prices, config):
        before = prices.copy(deep=True)

        calculate_backtest_returns(prices, config)

        pd.testing.assert_frame_equal(
            prices,
            before,
        )


class TestAllocationValidation:
    def test_valid_weights(self):
        weights = pd.Series(
            [0.5, 0.3, 0.2],
            index=["AAPL", "MSFT", "SPY"],
        )

        actual = validate_backtest_weights(
            weights,
            ["AAPL", "MSFT", "SPY"],
        )

        np.testing.assert_allclose(
            actual,
            [0.5, 0.3, 0.2],
        )

    def test_weight_alignment(self):
        weights = pd.Series(
            [0.2, 0.5, 0.3],
            index=["SPY", "AAPL", "MSFT"],
        )

        actual = validate_backtest_weights(
            weights,
            ["AAPL", "MSFT", "SPY"],
        )

        np.testing.assert_allclose(
            actual,
            [0.5, 0.3, 0.2],
        )

    @pytest.mark.parametrize(
        "values",
        [
            [0.3, 0.3, 0.3],
            [0.5, 0.5, 0.5],
            [-0.1, 0.6, 0.5],
            [1.1, 0.0, -0.1],
            [np.nan, 0.5, 0.5],
            [np.inf, 0.0, 0.0],
            ["0.5", "0.3", "0.2"],
        ],
    )
    def test_invalid_weights(self, values):
        weights = pd.Series(
            values,
            index=["AAPL", "MSFT", "SPY"],
        )

        with pytest.raises(BacktestValidationError):
            validate_backtest_weights(
                weights,
                ["AAPL", "MSFT", "SPY"],
            )

    def test_missing_asset_weight(self):
        weights = pd.Series(
            [0.5, 0.5],
            index=["AAPL", "MSFT"],
        )

        with pytest.raises(BacktestValidationError):
            validate_backtest_weights(
                weights,
                ["AAPL", "MSFT", "SPY"],
            )

    def test_unknown_asset_weight(self):
        weights = pd.Series(
            [0.5, 0.5],
            index=["AAPL", "UNKNOWN"],
        )

        with pytest.raises(BacktestValidationError):
            validate_backtest_weights(
                weights,
                ["AAPL", "MSFT"],
            )


class TestBenchmarkValidation:
    def test_valid_benchmark(self, prices):
        benchmark = prices["SPY"]

        result = validate_benchmark_prices(
            benchmark,
            prices.index,
        )

        pd.testing.assert_series_equal(
            result,
            benchmark.astype(np.float64),
        )

    def test_benchmark_copy(self, prices):
        benchmark = prices["SPY"]

        result = validate_benchmark_prices(
            benchmark,
            prices.index,
        )

        result.iloc[0] = 999.0

        assert benchmark.iloc[0] == 400

    def test_missing_benchmark_observation(self, prices):
        with pytest.raises(BacktestDataError):
            validate_benchmark_prices(
                prices["SPY"].iloc[1:],
                prices.index,
            )

    def test_mismatched_benchmark_dates(self, prices):
        benchmark = prices["SPY"].copy()

        benchmark.index = benchmark.index + pd.Timedelta(days=1)

        with pytest.raises(BacktestDataError):
            validate_benchmark_prices(
                benchmark,
                prices.index,
            )

    def test_dataframe_benchmark_rejected(self, prices):
        with pytest.raises(BacktestDataError):
            validate_benchmark_prices(
                prices[["SPY"]],
                prices.index,
            )

    @pytest.mark.parametrize(
        "value",
        [0.0, -1.0, np.nan, np.inf, -np.inf],
    )
    def test_invalid_benchmark_values(self, prices, value):
        benchmark = prices["SPY"].astype(np.float64)
        benchmark.iloc[0] = value

        with pytest.raises(BacktestDataError):
            validate_benchmark_prices(
                benchmark,
                prices.index,
            )

    def test_invalid_benchmark_dtype(self, prices):
        with pytest.raises(BacktestDataError):
            validate_benchmark_prices(
                prices["SPY"].astype(str),
                prices.index,
            )
