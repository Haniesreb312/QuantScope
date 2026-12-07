"""Tests for expected returns and historical portfolio calculations."""

import numpy as np
import pandas as pd
import pytest

from quantscope.portfolio.exceptions import (
    PortfolioCalculationError,
    PortfolioConstraintError,
    PortfolioValidationError,
)
from quantscope.portfolio.expected_returns import (
    calculate_expected_excess_return,
    calculate_expected_portfolio_return,
    estimate_expected_returns,
    validate_expected_returns,
)
from quantscope.portfolio.returns import (
    calculate_buy_and_hold_returns,
    calculate_buy_and_hold_wealth,
    calculate_portfolio_cumulative_returns,
    calculate_portfolio_returns,
    calculate_portfolio_wealth,
)


@pytest.fixture
def asset_returns():
    return pd.DataFrame(
        {
            "A": [0.10, -0.05, 0.02, -0.01],
            "B": [0.02, 0.03, -0.01, 0.04],
        },
        index=pd.date_range(
            "2024-01-02",
            periods=4,
        ),
    )


@pytest.fixture
def weights():
    return pd.Series(
        [0.6, 0.4],
        index=["A", "B"],
    )


@pytest.fixture
def prices():
    return pd.DataFrame(
        {
            "A": [100.0, 120.0, 96.0],
            "B": [100.0, 100.0, 100.0],
        },
        index=pd.date_range(
            "2024-01-02",
            periods=3,
        ),
    )


@pytest.fixture
def equal_weights():
    return pd.Series(
        [0.5, 0.5],
        index=["A", "B"],
    )


class TestExpectedReturnEstimation:
    def test_historical_mean(self, asset_returns):
        result = estimate_expected_returns(asset_returns)

        np.testing.assert_allclose(
            result.to_numpy(),
            [3.78, 5.04],
        )

    def test_custom_annualization(self, asset_returns):
        result = estimate_expected_returns(
            asset_returns,
            periods_per_year=12,
        )

        np.testing.assert_allclose(
            result.to_numpy(),
            [0.18, 0.24],
        )

    def test_labels_preserved(self, asset_returns):
        result = estimate_expected_returns(asset_returns)

        assert result.index.tolist() == ["A", "B"]
        assert result.index.name == "symbol"
        assert result.name == "expected_return"

    def test_exponential_estimation(self, asset_returns):
        result = estimate_expected_returns(
            asset_returns,
            periods_per_year=12,
            method="exponential",
            span=3,
        )

        observation_weights = np.array([0.125, 0.25, 0.5, 1.0])

        observation_weights /= observation_weights.sum()

        expected = (observation_weights @ asset_returns.to_numpy()) * 12

        np.testing.assert_allclose(
            result.to_numpy(),
            expected,
        )

    def test_recent_observations_receive_more_weight(self):
        returns = pd.DataFrame({"A": [0.01, 0.02, 0.03, 0.04]})

        historical = estimate_expected_returns(
            returns,
            periods_per_year=1,
        )

        exponential = estimate_expected_returns(
            returns,
            periods_per_year=1,
            method="exponential",
            span=2,
        )

        assert exponential.iloc[0] > historical.iloc[0]

    def test_negative_expected_return(self):
        returns = pd.DataFrame({"A": [-0.01, -0.02, -0.03]})

        result = estimate_expected_returns(
            returns,
            periods_per_year=12,
        )

        assert result.iloc[0] == pytest.approx(-0.24)

    def test_constant_returns(self):
        returns = pd.DataFrame({"A": [0.01, 0.01, 0.01]})

        result = estimate_expected_returns(returns)

        assert result.iloc[0] == pytest.approx(2.52)

    def test_invalid_method(self, asset_returns):
        with pytest.raises(PortfolioValidationError):
            estimate_expected_returns(
                asset_returns,
                method="unknown",
            )

    @pytest.mark.parametrize(
        "span",
        [0, 1, -1, True, 2.5, "60", None],
    )
    def test_invalid_span(self, asset_returns, span):
        with pytest.raises(PortfolioValidationError):
            estimate_expected_returns(
                asset_returns,
                method="exponential",
                span=span,
            )

    @pytest.mark.parametrize(
        "frequency",
        [0, -1, True, 2.5, "252"],
    )
    def test_invalid_frequency(self, asset_returns, frequency):
        with pytest.raises(PortfolioValidationError):
            estimate_expected_returns(
                asset_returns,
                periods_per_year=frequency,
            )

    def test_insufficient_observations(self):
        returns = pd.DataFrame({"A": [0.01]})

        with pytest.raises(PortfolioValidationError):
            estimate_expected_returns(returns)

    def test_input_not_modified(self, asset_returns):
        original = asset_returns.copy(deep=True)

        estimate_expected_returns(asset_returns)

        pd.testing.assert_frame_equal(
            asset_returns,
            original,
        )

    def test_overflow_rejected(self):
        returns = pd.DataFrame({"A": [1e307, 1e307]})

        with pytest.raises(PortfolioCalculationError):
            estimate_expected_returns(returns)


class TestExpectedReturnValidation:
    def test_valid_expected_returns(self):
        estimates = pd.Series(
            [0.10, -0.20],
            index=["A", "B"],
        )

        result = validate_expected_returns(estimates)

        np.testing.assert_allclose(result, estimates)

    def test_arithmetic_estimates_not_limited_to_one(self):
        estimates = pd.Series(
            [2.0, -1.5],
            index=["A", "B"],
        )

        result = validate_expected_returns(estimates)

        np.testing.assert_allclose(result, estimates)

    def test_invalid_type(self):
        with pytest.raises(PortfolioValidationError):
            validate_expected_returns([0.1, 0.2])

    @pytest.mark.parametrize(
        "values",
        [
            ["0.1", "0.2"],
            [True, False],
            [0.1 + 1j, 0.2],
            [np.nan, 0.2],
            [np.inf, 0.2],
            [-np.inf, 0.2],
        ],
    )
    def test_invalid_values(self, values):
        estimates = pd.Series(
            values,
            index=["A", "B"],
        )

        with pytest.raises(PortfolioValidationError):
            validate_expected_returns(estimates)

    def test_duplicate_labels(self):
        estimates = pd.Series(
            [0.1, 0.2],
            index=["A", "A"],
        )

        with pytest.raises(PortfolioValidationError):
            validate_expected_returns(estimates)

    def test_multiindex_rejected(self):
        estimates = pd.Series(
            [0.1, 0.2],
            index=pd.MultiIndex.from_tuples([("A", 1), ("B", 2)]),
        )

        with pytest.raises(PortfolioValidationError):
            validate_expected_returns(estimates)


class TestExpectedPortfolioReturn:
    def test_known_expected_return(self, weights):
        estimates = pd.Series(
            [0.10, 0.20],
            index=["A", "B"],
        )

        result = calculate_expected_portfolio_return(
            weights,
            estimates,
        )

        assert result == pytest.approx(0.14)

    def test_label_alignment(self, weights):
        estimates = pd.Series(
            [0.20, 0.10],
            index=["B", "A"],
        )

        result = calculate_expected_portfolio_return(
            weights,
            estimates,
        )

        assert result == pytest.approx(0.14)

    def test_mismatched_labels(self, weights):
        estimates = pd.Series(
            [0.10, 0.20],
            index=["A", "C"],
        )

        with pytest.raises(PortfolioValidationError):
            calculate_expected_portfolio_return(
                weights,
                estimates,
            )

    def test_expected_excess_return(self, weights):
        estimates = pd.Series(
            [0.10, 0.20],
            index=["A", "B"],
        )

        result = calculate_expected_excess_return(
            weights,
            estimates,
            annual_risk_free_rate=0.03,
        )

        assert result == pytest.approx(0.11)

    @pytest.mark.parametrize(
        "risk_free_rate",
        [-1.0, -2.0, np.nan, True, "0.03"],
    )
    def test_invalid_risk_free_rate(self, weights, risk_free_rate):
        estimates = pd.Series(
            [0.10, 0.20],
            index=["A", "B"],
        )

        with pytest.raises(PortfolioValidationError):
            calculate_expected_excess_return(
                weights,
                estimates,
                annual_risk_free_rate=risk_free_rate,
            )


class TestHistoricalPortfolioReturns:
    def test_known_weighted_returns(self, asset_returns, weights):
        result = calculate_portfolio_returns(
            asset_returns,
            weights,
        )

        np.testing.assert_allclose(
            result.to_numpy(),
            [0.068, -0.018, 0.008, 0.010],
        )

    def test_return_index_preserved(self, asset_returns, weights):
        result = calculate_portfolio_returns(
            asset_returns,
            weights,
        )

        pd.testing.assert_index_equal(
            result.index,
            asset_returns.index,
        )

    def test_reordered_weights(self, asset_returns, weights):
        original = calculate_portfolio_returns(
            asset_returns,
            weights,
        )

        reordered = calculate_portfolio_returns(
            asset_returns,
            weights.iloc[::-1],
        )

        pd.testing.assert_series_equal(
            original,
            reordered,
        )

    def test_single_asset(self, asset_returns):
        result = calculate_portfolio_returns(
            asset_returns[["A"]],
            pd.Series([1.0], index=["A"]),
        )

        np.testing.assert_allclose(
            result,
            asset_returns["A"],
        )

    def test_one_observation(self, asset_returns, weights):
        result = calculate_portfolio_returns(
            asset_returns.iloc[:1],
            weights,
        )

        assert len(result) == 1
        assert result.iloc[0] == pytest.approx(0.068)

    def test_zero_weight_asset(self, asset_returns):
        result = calculate_portfolio_returns(
            asset_returns,
            pd.Series(
                [1.0, 0.0],
                index=["A", "B"],
            ),
        )

        np.testing.assert_allclose(
            result,
            asset_returns["A"],
        )

    def test_invalid_weights(self, asset_returns):
        weights = pd.Series(
            [0.4, 0.4],
            index=["A", "B"],
        )

        with pytest.raises(PortfolioConstraintError):
            calculate_portfolio_returns(
                asset_returns,
                weights,
            )

    def test_missing_observation(self, asset_returns, weights):
        asset_returns.iloc[0, 0] = np.nan

        with pytest.raises(PortfolioValidationError):
            calculate_portfolio_returns(
                asset_returns,
                weights,
            )

    def test_inputs_not_modified(self, asset_returns, weights):
        original_returns = asset_returns.copy(deep=True)
        original_weights = weights.copy(deep=True)

        calculate_portfolio_returns(
            asset_returns,
            weights,
        )

        pd.testing.assert_frame_equal(
            asset_returns,
            original_returns,
        )

        pd.testing.assert_series_equal(
            weights,
            original_weights,
        )


class TestCumulativeReturnsAndWealth:
    def test_known_cumulative_returns(self):
        returns = pd.Series([0.10, -0.10])

        result = calculate_portfolio_cumulative_returns(returns)

        np.testing.assert_allclose(
            result,
            [0.10, -0.01],
        )

    def test_known_wealth(self):
        result = calculate_portfolio_wealth(
            pd.Series([0.10, -0.10]),
            initial_capital=10000.0,
        )

        np.testing.assert_allclose(
            result,
            [11000.0, 9900.0],
        )

    def test_custom_capital(self):
        result = calculate_portfolio_wealth(
            pd.Series([0.10]),
            initial_capital=25000.0,
        )

        assert result.iloc[0] == pytest.approx(27500.0)

    def test_zero_returns(self):
        result = calculate_portfolio_wealth(pd.Series([0.0, 0.0, 0.0]))

        assert (result == 10000.0).all()

    @pytest.mark.parametrize(
        "capital",
        [0, -1, np.nan, np.inf, True, "10000"],
    )
    def test_invalid_capital(self, capital):
        with pytest.raises(PortfolioValidationError):
            calculate_portfolio_wealth(
                pd.Series([0.10]),
                initial_capital=capital,
            )

    @pytest.mark.parametrize(
        "returns",
        [
            [0.1, 0.2],
            pd.Series([-1.0]),
            pd.Series([np.nan]),
            pd.Series([np.inf]),
            pd.Series(dtype="float64"),
        ],
    )
    def test_invalid_returns(self, returns):
        with pytest.raises(PortfolioValidationError):
            calculate_portfolio_cumulative_returns(returns)

    def test_compounding_overflow(self):
        with pytest.raises(PortfolioCalculationError):
            calculate_portfolio_cumulative_returns(pd.Series([1e200, 1e200]))


class TestBuyAndHold:
    def test_known_wealth(self, prices, equal_weights):
        result = calculate_buy_and_hold_wealth(
            prices,
            equal_weights,
        )

        np.testing.assert_allclose(
            result,
            [10000.0, 11000.0, 9800.0],
        )

    def test_known_returns(self, prices, equal_weights):
        result = calculate_buy_and_hold_returns(
            prices,
            equal_weights,
        )

        np.testing.assert_allclose(
            result,
            [0.10, 9800.0 / 11000.0 - 1.0],
        )

    def test_initial_capital(self, prices, equal_weights):
        result = calculate_buy_and_hold_wealth(
            prices,
            equal_weights,
            initial_capital=25000.0,
        )

        assert result.iloc[0] == pytest.approx(25000.0)
        assert result.iloc[-1] == pytest.approx(24500.0)

    def test_rebalancing_difference(self, prices, equal_weights):
        returns = prices.pct_change(fill_method=None).iloc[1:]

        rebalanced_returns = calculate_portfolio_returns(
            returns,
            equal_weights,
        )

        rebalanced_wealth = calculate_portfolio_wealth(rebalanced_returns)

        buy_and_hold = calculate_buy_and_hold_wealth(
            prices,
            equal_weights,
        )

        assert rebalanced_wealth.iloc[-1] == pytest.approx(9900.0)

        assert buy_and_hold.iloc[-1] == pytest.approx(9800.0)

    def test_reordered_weights(self, prices, equal_weights):
        first = calculate_buy_and_hold_wealth(
            prices,
            equal_weights,
        )

        second = calculate_buy_and_hold_wealth(
            prices,
            equal_weights.iloc[::-1],
        )

        pd.testing.assert_series_equal(first, second)

    def test_single_asset(self, prices):
        result = calculate_buy_and_hold_wealth(
            prices[["A"]],
            pd.Series([1.0], index=["A"]),
        )

        np.testing.assert_allclose(
            result,
            [10000.0, 12000.0, 9600.0],
        )

    def test_zero_weight_asset(self, prices):
        result = calculate_buy_and_hold_wealth(
            prices,
            pd.Series(
                [1.0, 0.0],
                index=["A", "B"],
            ),
        )

        np.testing.assert_allclose(
            result,
            [10000.0, 12000.0, 9600.0],
        )

    def test_index_preserved(self, prices, equal_weights):
        result = calculate_buy_and_hold_wealth(
            prices,
            equal_weights,
        )

        pd.testing.assert_index_equal(
            result.index,
            prices.index,
        )

    def test_invalid_input_type(self, equal_weights):
        with pytest.raises(PortfolioValidationError):
            calculate_buy_and_hold_wealth(
                pd.Series([100.0, 110.0]),
                equal_weights,
            )

    def test_invalid_price(self, prices, equal_weights):
        prices.iloc[0, 0] = 0.0

        with pytest.raises(PortfolioValidationError):
            calculate_buy_and_hold_wealth(
                prices,
                equal_weights,
            )

    def test_insufficient_prices(self, prices, equal_weights):
        with pytest.raises(PortfolioValidationError):
            calculate_buy_and_hold_wealth(
                prices.iloc[:1],
                equal_weights,
            )

    def test_invalid_capital(self, prices, equal_weights):
        with pytest.raises(PortfolioValidationError):
            calculate_buy_and_hold_wealth(
                prices,
                equal_weights,
                initial_capital=0.0,
            )

    def test_inputs_not_modified(self, prices, equal_weights):
        original_prices = prices.copy(deep=True)
        original_weights = equal_weights.copy(deep=True)

        calculate_buy_and_hold_wealth(
            prices,
            equal_weights,
        )

        pd.testing.assert_frame_equal(
            prices,
            original_prices,
        )

        pd.testing.assert_series_equal(
            equal_weights,
            original_weights,
        )
