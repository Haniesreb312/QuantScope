"""Unit tests for forward financial volatility targets."""

import numpy as np
import pandas as pd
import pytest

from quantscope.ml.targets import (
    calculate_forward_realized_volatility,
)


@pytest.fixture
def prices():
    generator = np.random.default_rng(42)

    returns = generator.normal(
        loc=0.0005,
        scale=0.015,
        size=119,
    )

    values = np.concatenate(
        [
            [100.0],
            100.0 * np.exp(np.cumsum(returns)),
        ]
    )

    return pd.Series(
        values,
        index=pd.bdate_range(
            "2024-01-02",
            periods=120,
        ),
        name="SPY",
        dtype="float64",
    )


class TestForwardVolatility:
    @pytest.mark.parametrize(
        "horizon",
        [1, 5, 10, 21, 63, 119],
    )
    def test_target_alignment(self, prices, horizon):
        result = calculate_forward_realized_volatility(
            prices,
            horizon=horizon,
        )

        assert result.index.equals(prices.index)
        assert len(result) == len(prices)

        assert result.notna().sum() == (len(prices) - horizon)

        assert result.iloc[-horizon:].isna().all()
        assert result.iloc[:-horizon].notna().all()

        assert result.name == (f"forward_volatility_{horizon}")

    @pytest.mark.parametrize(
        "horizon",
        [1, 5, 10, 21],
    )
    def test_independent_calculation(
        self,
        prices,
        horizon,
    ):
        result = calculate_forward_realized_volatility(
            prices,
            horizon=horizon,
        )

        log_returns = np.diff(np.log(prices.to_numpy()))

        for position in range(len(prices) - horizon):
            future_returns = log_returns[position : position + horizon]

            expected = np.sqrt(252.0 * np.mean(future_returns**2))

            assert result.iloc[position] == (
                pytest.approx(
                    expected,
                    rel=1e-12,
                    abs=1e-12,
                )
            )

    def test_constant_prices(self, prices):
        constant = prices * 0.0 + 100.0

        result = calculate_forward_realized_volatility(
            constant,
            horizon=5,
        )

        assert (result.dropna() == 0.0).all()

    @pytest.mark.parametrize(
        "daily_return",
        [0.01, -0.01],
    )
    def test_constant_log_returns(
        self,
        prices,
        daily_return,
    ):
        values = 100.0 * np.exp(daily_return * np.arange(len(prices)))

        series = pd.Series(
            values,
            index=prices.index,
        )

        result = calculate_forward_realized_volatility(
            series,
            horizon=21,
        )

        expected = abs(daily_return) * np.sqrt(252)

        np.testing.assert_allclose(
            result.dropna().to_numpy(),
            expected,
            rtol=1e-12,
        )

    def test_custom_annualization(self, prices):
        standard = calculate_forward_realized_volatility(
            prices,
            horizon=5,
            periods_per_year=252,
        )

        alternative = calculate_forward_realized_volatility(
            prices,
            horizon=5,
            periods_per_year=365,
        )

        np.testing.assert_allclose(
            alternative.dropna().to_numpy(),
            standard.dropna().to_numpy() * np.sqrt(365 / 252),
        )

    def test_price_scale_invariance(self, prices):
        original = calculate_forward_realized_volatility(
            prices,
            horizon=10,
        )

        scaled = calculate_forward_realized_volatility(
            prices * 1000.0,
            horizon=10,
        )

        np.testing.assert_allclose(
            original.dropna().to_numpy(),
            scaled.dropna().to_numpy(),
            atol=1e-12,
        )

    def test_input_not_modified(self, prices):
        original = prices.copy(deep=True)

        calculate_forward_realized_volatility(prices)

        pd.testing.assert_series_equal(
            prices,
            original,
        )

    def test_default_configuration(self, prices):
        result = calculate_forward_realized_volatility(prices)

        assert result.name == "forward_volatility_21"
        assert result.notna().sum() == 99

    def test_minimum_observation_count(self):
        prices = pd.Series(
            [100.0, 110.0],
            index=pd.bdate_range(
                "2024-01-02",
                periods=2,
            ),
        )

        result = calculate_forward_realized_volatility(
            prices,
            horizon=1,
        )

        assert result.iloc[0] == pytest.approx(np.log(1.1) * np.sqrt(252))

        assert pd.isna(result.iloc[1])


class TestTargetChronology:
    def test_future_shock_outside_horizon(
        self,
        prices,
    ):
        original = calculate_forward_realized_volatility(
            prices,
            horizon=5,
        )

        changed = prices.copy()

        changed.iloc[11:] *= 2.0

        updated = calculate_forward_realized_volatility(
            changed,
            horizon=5,
        )

        assert updated.iloc[5] == pytest.approx(original.iloc[5])

        assert updated.iloc[6] != pytest.approx(original.iloc[6])

    def test_future_shock_inside_horizon(
        self,
        prices,
    ):
        original = calculate_forward_realized_volatility(
            prices,
            horizon=5,
        )

        changed = prices.copy()
        changed.iloc[7:] *= 2.0

        updated = calculate_forward_realized_volatility(
            changed,
            horizon=5,
        )

        assert updated.iloc[5] > original.iloc[5]

    def test_historical_shock_excluded(
        self,
        prices,
    ):
        original = calculate_forward_realized_volatility(
            prices,
            horizon=5,
        )

        changed = prices.copy()
        changed.iloc[:5] *= 2.0

        updated = calculate_forward_realized_volatility(
            changed,
            horizon=5,
        )

        assert updated.iloc[5] == pytest.approx(original.iloc[5])

    def test_truncated_future_data(
        self,
        prices,
    ):
        original = calculate_forward_realized_volatility(
            prices,
            horizon=10,
        )

        truncated = calculate_forward_realized_volatility(
            prices.iloc[:60],
            horizon=10,
        )

        pd.testing.assert_series_equal(
            original.iloc[:50],
            truncated.iloc[:50],
        )

        assert truncated.iloc[-10:].isna().all()


class TestTargetValidation:
    @pytest.mark.parametrize(
        "horizon",
        [0, -1, 1.5, True, None, "5"],
    )
    def test_invalid_horizon(
        self,
        prices,
        horizon,
    ):
        with pytest.raises(ValueError):
            calculate_forward_realized_volatility(
                prices,
                horizon=horizon,
            )

    @pytest.mark.parametrize(
        "periods",
        [0, -252, 1.5, False, None, "252"],
    )
    def test_invalid_annualization(
        self,
        prices,
        periods,
    ):
        with pytest.raises(ValueError):
            calculate_forward_realized_volatility(
                prices,
                periods_per_year=periods,
            )

    @pytest.mark.parametrize(
        "value",
        [0.0, -1.0, np.nan, np.inf, -np.inf],
    )
    def test_invalid_price(
        self,
        prices,
        value,
    ):
        invalid = prices.copy()
        invalid.iloc[10] = value

        with pytest.raises(ValueError):
            calculate_forward_realized_volatility(invalid)

    def test_insufficient_observations(self, prices):
        with pytest.raises(ValueError):
            calculate_forward_realized_volatility(
                prices,
                horizon=120,
            )

    def test_non_series_input(self, prices):
        with pytest.raises(ValueError):
            calculate_forward_realized_volatility(prices.to_numpy())

    def test_invalid_index(self, prices):
        invalid = prices.reset_index(drop=True)

        with pytest.raises(ValueError):
            calculate_forward_realized_volatility(invalid)

    def test_duplicate_dates(self, prices):
        invalid = prices.copy()

        dates = invalid.index.to_list()
        dates[1] = dates[0]

        invalid.index = pd.DatetimeIndex(dates)

        with pytest.raises(ValueError):
            calculate_forward_realized_volatility(invalid)

    def test_unsorted_dates(self, prices):
        with pytest.raises(ValueError):
            calculate_forward_realized_volatility(prices.iloc[::-1])

    def test_timezone_aware_dates(self, prices):
        invalid = prices.tz_localize("UTC")

        with pytest.raises(ValueError):
            calculate_forward_realized_volatility(invalid)

    def test_missing_dates(self, prices):
        invalid = prices.copy()

        dates = invalid.index.to_list()
        dates[0] = pd.NaT

        invalid.index = pd.DatetimeIndex(dates)

        with pytest.raises(ValueError):
            calculate_forward_realized_volatility(invalid)

    @pytest.mark.parametrize(
        "dtype",
        ["str", "bool", "complex128"],
    )
    def test_invalid_dtype(self, prices, dtype):
        invalid = prices.astype(dtype)

        with pytest.raises(ValueError):
            calculate_forward_realized_volatility(invalid)
