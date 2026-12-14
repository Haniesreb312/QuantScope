"""Tests for shared historical execution result validation."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.exceptions import (
    BacktestCalculationError,
    BacktestDataError,
    BacktestValidationError,
)
from quantscope.backtesting.execution_validation import (
    validate_execution_result,
)
from quantscope.backtesting.service import run_backtest


@pytest.fixture
def execution():
    prices = pd.DataFrame(
        {
            "A": [90.0, 95.0, 98.0, 100.0, 110.0, 121.0],
            "B": [90.0, 95.0, 98.0, 100.0, 95.0, 95.0],
        },
        index=pd.bdate_range(
            "2024-01-02",
            periods=6,
        ),
    )

    config = BacktestConfig(
        initial_capital=100_000.0,
        lookback=2,
        min_training_observations=2,
        rebalance_frequency="never",
        transaction_cost_bps=0.0,
    )

    return run_backtest(prices, config).execution


class TestValidExecution:
    def test_valid_execution(self, execution):
        result = validate_execution_result(execution)

        assert result is execution

    def test_wealth_not_modified(self, execution):
        original = execution.wealth.copy(deep=True)

        validate_execution_result(execution)

        pd.testing.assert_series_equal(
            execution.wealth,
            original,
        )

    def test_returns_not_modified(self, execution):
        original = execution.net_returns.copy(deep=True)

        validate_execution_result(execution)

        pd.testing.assert_series_equal(
            execution.net_returns,
            original,
        )


class TestInvalidExecutionContainers:
    @pytest.mark.parametrize(
        "value",
        [None, [], {}, "execution", 100],
    )
    def test_invalid_result(self, value):
        with pytest.raises(BacktestValidationError):
            validate_execution_result(value)

    @pytest.mark.parametrize(
        "value",
        [None, [], {}, np.array([100.0, 101.0])],
    )
    def test_invalid_wealth_container(self, execution, value):
        invalid = replace(execution, wealth=value)

        with pytest.raises(BacktestValidationError):
            validate_execution_result(invalid)

    @pytest.mark.parametrize(
        "value",
        [None, [], {}, np.array([0.01, 0.02])],
    )
    def test_invalid_return_container(self, execution, value):
        invalid = replace(execution, net_returns=value)

        with pytest.raises(BacktestValidationError):
            validate_execution_result(invalid)


class TestWealthValidation:
    @pytest.mark.parametrize(
        "value",
        [0.0, -100.0, np.nan, np.inf, -np.inf],
    )
    def test_invalid_wealth(self, execution, value):
        wealth = execution.wealth.copy()
        wealth.iloc[-1] = value

        invalid = replace(execution, wealth=wealth)

        with pytest.raises(BacktestValidationError):
            validate_execution_result(invalid)

    def test_invalid_wealth_dtype(self, execution):
        wealth = execution.wealth.astype(object)
        wealth.iloc[-1] = "invalid"

        invalid = replace(execution, wealth=wealth)

        with pytest.raises(BacktestValidationError):
            validate_execution_result(invalid)

    def test_invalid_wealth_index(self, execution):
        wealth = execution.wealth.copy()
        wealth.index = pd.RangeIndex(len(wealth))

        invalid = replace(execution, wealth=wealth)

        with pytest.raises(BacktestDataError):
            validate_execution_result(invalid)

    def test_duplicate_wealth_dates(self, execution):
        wealth = execution.wealth.copy()

        wealth.index = pd.DatetimeIndex(
            [
                wealth.index[0],
                wealth.index[0],
                wealth.index[-1],
            ]
        )

        invalid = replace(execution, wealth=wealth)

        with pytest.raises(BacktestDataError):
            validate_execution_result(invalid)


class TestReturnValidation:
    @pytest.mark.parametrize(
        "value",
        [-1.0, -1.5, np.nan, np.inf, -np.inf],
    )
    def test_invalid_returns(self, execution, value):
        returns = execution.net_returns.copy()
        returns.iloc[-1] = value

        invalid = replace(
            execution,
            net_returns=returns,
        )

        with pytest.raises(BacktestValidationError):
            validate_execution_result(invalid)

    def test_invalid_return_dtype(self, execution):
        returns = execution.net_returns.astype(object)
        returns.iloc[-1] = "invalid"

        invalid = replace(
            execution,
            net_returns=returns,
        )

        with pytest.raises(BacktestValidationError):
            validate_execution_result(invalid)

    def test_return_date_mismatch(self, execution):
        returns = execution.net_returns.copy()
        returns.index += pd.Timedelta(days=1)

        invalid = replace(
            execution,
            net_returns=returns,
        )

        with pytest.raises(BacktestValidationError):
            validate_execution_result(invalid)

    def test_missing_return_observation(self, execution):
        invalid = replace(
            execution,
            net_returns=execution.net_returns.iloc[:-1],
        )

        with pytest.raises(BacktestValidationError):
            validate_execution_result(invalid)

    def test_inconsistent_returns(self, execution):
        returns = execution.net_returns.copy()
        returns.iloc[0] += 0.5

        invalid = replace(
            execution,
            net_returns=returns,
        )

        with pytest.raises(BacktestValidationError):
            validate_execution_result(invalid)

    def test_reconstruction_overflow(self, execution):
        wealth = execution.wealth.copy()

        wealth.iloc[0] = 1e-300
        wealth.iloc[1] = 1e300

        invalid = replace(
            execution,
            wealth=wealth,
        )

        with pytest.raises(BacktestCalculationError):
            validate_execution_result(invalid)
