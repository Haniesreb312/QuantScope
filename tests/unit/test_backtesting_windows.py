"""Chronological estimation and look-ahead bias prevention tests."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pandas as pd
import pytest

from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.exceptions import (
    BacktestConfigurationError,
    BacktestDataError,
    BacktestWindowError,
)
from quantscope.backtesting.validation import (
    calculate_backtest_returns,
)
from quantscope.backtesting.windows import (
    EstimationWindow,
    build_estimation_window,
    extract_training_prices,
    extract_training_returns,
    first_execution_position,
    first_signal_position,
)


@pytest.fixture
def config():
    return BacktestConfig(
        lookback=5,
        min_training_observations=3,
        execution_delay=1,
    )


@pytest.fixture
def prices():
    return pd.DataFrame(
        {
            "A": [100, 102, 101, 105, 108, 106, 110, 112, 115, 117, 116, 120],
            "B": [200, 201, 204, 202, 206, 210, 208, 212, 215, 217, 220, 223],
        },
        index=pd.bdate_range(
            "2024-01-02",
            periods=12,
        ),
        dtype=np.float64,
    )


class TestInitialChronology:
    def test_default_first_signal(self):
        assert first_signal_position(BacktestConfig()) == 60

    def test_default_first_execution(self):
        assert first_execution_position(BacktestConfig()) == 61

    def test_custom_signal(self, config):
        assert first_signal_position(config) == 3

    def test_custom_execution(self, config):
        assert first_execution_position(config) == 4

    @pytest.mark.parametrize("delay", [1, 2, 3, 5])
    def test_execution_delay(self, config, delay):
        current = replace(
            config,
            execution_delay=delay,
        )

        assert first_execution_position(current) == 3 + delay

    def test_invalid_config(self):
        with pytest.raises(BacktestConfigurationError):
            first_signal_position(None)


class TestRollingWindows:
    @pytest.mark.parametrize(
        ("signal", "start", "end", "return_count"),
        [
            (3, 0, 3, 3),
            (4, 0, 4, 4),
            (5, 0, 5, 5),
            (6, 1, 6, 5),
            (7, 2, 7, 5),
            (8, 3, 8, 5),
            (9, 4, 9, 5),
        ],
    )
    def test_rolling_window_positions(
        self,
        prices,
        config,
        signal,
        start,
        end,
        return_count,
    ):
        window = build_estimation_window(
            prices.index,
            signal,
            config,
        )

        assert window.training_start_position == start
        assert window.training_end_position == end
        assert window.signal_position == signal
        assert window.execution_position == signal + 1

        assert window.training_return_count == return_count
        assert window.training_price_count == return_count + 1

    def test_training_dates(self, prices, config):
        window = build_estimation_window(
            prices.index,
            7,
            config,
        )

        assert window.training_start_date == prices.index[2]
        assert window.training_end_date == prices.index[7]
        assert window.signal_date == prices.index[7]
        assert window.execution_date == prices.index[8]

    def test_window_slices(self, prices, config):
        window = build_estimation_window(
            prices.index,
            7,
            config,
        )

        assert window.price_slice == slice(2, 8)
        assert window.return_slice == slice(2, 7)

    def test_first_evaluation_position(self, prices, config):
        window = build_estimation_window(
            prices.index,
            7,
            config,
        )

        assert window.first_evaluation_position == 9

    def test_window_immutable(self, prices, config):
        window = build_estimation_window(
            prices.index,
            7,
            config,
        )

        with pytest.raises(FrozenInstanceError):
            window.signal_position = 8


class TestExpandingWindows:
    @pytest.mark.parametrize("signal", [3, 4, 5, 6, 7, 8, 9])
    def test_expanding_window(self, prices, config, signal):
        current = replace(
            config,
            window_type="expanding",
        )

        window = build_estimation_window(
            prices.index,
            signal,
            current,
        )

        assert window.training_start_position == 0
        assert window.training_end_position == signal
        assert window.training_return_count == signal

    def test_expanding_exceeds_rolling_lookback(self, prices, config):
        current = replace(
            config,
            window_type="expanding",
        )

        window = build_estimation_window(
            prices.index,
            9,
            current,
        )

        assert window.training_return_count == 9
        assert window.training_return_count > current.lookback


class TestExecutionDelay:
    @pytest.mark.parametrize("delay", [1, 2, 3, 4])
    def test_signal_execution_separation(self, prices, config, delay):
        current = replace(
            config,
            execution_delay=delay,
        )

        window = build_estimation_window(
            prices.index,
            5,
            current,
        )

        assert window.signal_position == 5
        assert window.training_end_position == 5
        assert window.execution_position == 5 + delay

        assert window.execution_date > window.training_end_date

        assert window.first_evaluation_position == 6 + delay

    def test_delay_measured_in_observations(self, config):
        index = pd.DatetimeIndex(
            [
                "2024-01-02",
                "2024-01-03",
                "2024-01-04",
                "2024-01-05",
                "2024-01-08",
                "2024-01-09",
                "2024-01-10",
            ]
        )

        window = build_estimation_window(
            index,
            3,
            config,
        )

        assert window.signal_date == pd.Timestamp("2024-01-05")
        assert window.execution_date == pd.Timestamp("2024-01-08")


class TestInvalidWindows:
    @pytest.mark.parametrize(
        "signal",
        [-1, 0, 1, 2, 10, 11, 12, 100, True, 3.0, "3", None],
    )
    def test_invalid_signal_position(
        self,
        prices,
        config,
        signal,
    ):
        with pytest.raises(BacktestWindowError):
            build_estimation_window(
                prices.index,
                signal,
                config,
            )

    def test_numpy_position(self, prices, config):
        window = build_estimation_window(
            prices.index,
            np.int64(5),
            config,
        )

        assert type(window.signal_position) is int

    def test_insufficient_index(self, prices, config):
        with pytest.raises(BacktestDataError):
            build_estimation_window(
                prices.index[:5],
                3,
                config,
            )

    def test_unsorted_index(self, prices, config):
        with pytest.raises(BacktestDataError):
            build_estimation_window(
                prices.index[::-1],
                3,
                config,
            )

    def test_execution_without_future_return(self, prices, config):
        current = replace(
            config,
            execution_delay=3,
        )

        with pytest.raises(BacktestWindowError):
            build_estimation_window(
                prices.index,
                8,
                current,
            )


class TestTrainingExtraction:
    def test_extract_prices(self, prices, config):
        window = build_estimation_window(
            prices.index,
            7,
            config,
        )

        actual = extract_training_prices(
            prices,
            window,
        )

        pd.testing.assert_frame_equal(
            actual,
            prices.iloc[2:8],
        )

    def test_extract_returns(self, prices, config):
        returns = calculate_backtest_returns(prices, config)

        window = build_estimation_window(
            prices.index,
            7,
            config,
        )

        actual = extract_training_returns(
            returns,
            window,
        )

        pd.testing.assert_frame_equal(
            actual,
            returns.iloc[2:7],
        )

    @pytest.mark.parametrize("window_type", ["rolling", "expanding"])
    def test_training_price_return_consistency(
        self,
        prices,
        config,
        window_type,
    ):
        current = replace(
            config,
            window_type=window_type,
        )

        returns = calculate_backtest_returns(
            prices,
            current,
        )

        window = build_estimation_window(
            prices.index,
            8,
            current,
        )

        training_prices = extract_training_prices(
            prices,
            window,
        )

        training_returns = extract_training_returns(
            returns,
            window,
        )

        expected = training_prices.pct_change().iloc[1:]

        pd.testing.assert_frame_equal(
            training_returns,
            expected,
        )

    def test_training_prices_are_independent(self, prices, config):
        original = prices.copy(deep=True)

        window = build_estimation_window(
            prices.index,
            7,
            config,
        )

        extracted = extract_training_prices(prices, window)
        extracted.iloc[0, 0] = 999.0

        pd.testing.assert_frame_equal(
            prices,
            original,
        )

    def test_training_returns_are_independent(self, prices, config):
        returns = calculate_backtest_returns(prices, config)
        original = returns.copy(deep=True)

        window = build_estimation_window(
            prices.index,
            7,
            config,
        )

        extracted = extract_training_returns(returns, window)
        extracted.iloc[0, 0] = 999.0

        pd.testing.assert_frame_equal(
            returns,
            original,
        )

    def test_wrong_price_dates(self, prices, config):
        window = build_estimation_window(
            prices.index,
            7,
            config,
        )

        invalid = prices.copy()
        invalid.index = invalid.index + pd.Timedelta(days=30)

        with pytest.raises(BacktestWindowError):
            extract_training_prices(invalid, window)

    def test_wrong_return_dates(self, prices, config):
        window = build_estimation_window(
            prices.index,
            7,
            config,
        )

        returns = calculate_backtest_returns(prices, config)
        returns.index = returns.index + pd.Timedelta(days=30)

        with pytest.raises(BacktestWindowError):
            extract_training_returns(returns, window)

    @pytest.mark.parametrize("value", [None, {}, [], 1])
    def test_invalid_window_object(self, prices, config, value):
        returns = calculate_backtest_returns(prices, config)

        with pytest.raises(BacktestWindowError):
            extract_training_prices(prices, value)

        with pytest.raises(BacktestWindowError):
            extract_training_returns(returns, value)

    def test_forged_execution_position(self, prices, config):
        window = build_estimation_window(
            prices.index,
            7,
            config,
        )

        invalid = replace(
            window,
            execution_position=7,
        )

        with pytest.raises(BacktestWindowError):
            extract_training_prices(prices, invalid)

    def test_forged_training_start(self, prices, config):
        window = build_estimation_window(
            prices.index,
            7,
            config,
        )

        invalid = replace(
            window,
            training_start_position=7,
        )

        with pytest.raises(BacktestWindowError):
            extract_training_prices(prices, invalid)

    def test_result_type(self, prices, config):
        window = build_estimation_window(
            prices.index,
            7,
            config,
        )

        assert isinstance(window, EstimationWindow)


class TestLookAheadBiasPrevention:
    @pytest.mark.parametrize("window_type", ["rolling", "expanding"])
    @pytest.mark.parametrize("signal", [3, 5, 7, 9])
    def test_future_prices_cannot_change_training_prices(
        self,
        prices,
        config,
        window_type,
        signal,
    ):
        current = replace(
            config,
            window_type=window_type,
        )

        window = build_estimation_window(
            prices.index,
            signal,
            current,
        )

        original = extract_training_prices(
            prices,
            window,
        )

        modified = prices.copy(deep=True)
        modified.iloc[signal + 1 :, :] *= 100.0

        changed = extract_training_prices(
            modified,
            window,
        )

        pd.testing.assert_frame_equal(
            original,
            changed,
        )

    @pytest.mark.parametrize("window_type", ["rolling", "expanding"])
    @pytest.mark.parametrize("signal", [3, 5, 7, 9])
    def test_future_prices_cannot_change_training_returns(
        self,
        prices,
        config,
        window_type,
        signal,
    ):
        current = replace(
            config,
            window_type=window_type,
        )

        window = build_estimation_window(
            prices.index,
            signal,
            current,
        )

        original_returns = calculate_backtest_returns(
            prices,
            current,
        )

        original = extract_training_returns(
            original_returns,
            window,
        )

        modified = prices.copy(deep=True)
        modified.iloc[signal + 1 :, :] *= 100.0

        modified_returns = calculate_backtest_returns(
            modified,
            current,
        )

        changed = extract_training_returns(
            modified_returns,
            window,
        )

        pd.testing.assert_frame_equal(
            original,
            changed,
        )

    def test_all_training_dates_precede_execution(self, prices, config):
        returns = calculate_backtest_returns(prices, config)

        for signal in range(3, 10):
            window = build_estimation_window(
                prices.index,
                signal,
                config,
            )

            training = extract_training_returns(
                returns,
                window,
            )

            assert training.index.max() == window.signal_date

            assert (training.index < window.execution_date).all()

    def test_exact_minimum_history(self, prices, config):
        sample = prices.iloc[: config.minimum_price_observations]

        window = build_estimation_window(
            sample.index,
            first_signal_position(config),
            config,
        )

        assert window.first_evaluation_position == len(sample) - 1
