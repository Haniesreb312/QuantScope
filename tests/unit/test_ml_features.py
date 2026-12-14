"""Tests for chronological financial feature engineering."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from quantscope.ml.config import MLConfig
from quantscope.ml.features import (
    build_volatility_features,
    feature_names,
    validate_feature_prices,
)


@pytest.fixture
def prices():
    generator = np.random.default_rng(42)

    returns = generator.normal(
        loc=0.0005,
        scale=0.015,
        size=199,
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
            periods=200,
        ),
        name="SPY",
        dtype="float64",
    )


class TestFeatureStructure:
    def test_default_feature_count(self):
        names = feature_names(MLConfig())

        assert len(names) == 20
        assert len(set(names)) == 20

    def test_feature_shape(self, prices):
        result = build_volatility_features(prices)

        assert result.shape == (200, 20)

    def test_feature_index(self, prices):
        result = build_volatility_features(prices)

        assert result.index.equals(prices.index)

    def test_feature_column_order(self, prices):
        config = MLConfig()

        result = build_volatility_features(
            prices,
            config,
        )

        assert tuple(result.columns) == feature_names(config)

    def test_feature_dtypes(self, prices):
        result = build_volatility_features(prices)

        assert all(dtype == np.dtype("float64") for dtype in result.dtypes)

    def test_initial_incomplete_observations(self, prices):
        result = build_volatility_features(prices)

        assert result.iloc[:63].isna().any(axis=1).all()
        assert result.iloc[63:].notna().all().all()

        assert len(result.dropna()) == 137

    def test_custom_feature_windows(self, prices):
        config = MLConfig(
            feature_windows=(2, 5, 10),
        )

        result = build_volatility_features(
            prices,
            config,
        )

        assert result.shape == (200, 16)

        assert "realized_volatility_2" in result.columns
        assert "momentum_10" in result.columns
        assert "momentum_63" not in result.columns

        assert len(result.dropna()) == 190


class TestFeatureMathematics:
    def test_log_returns(self, prices):
        result = build_volatility_features(prices)

        expected = np.diff(np.log(prices.to_numpy()))

        np.testing.assert_allclose(
            result["log_return"].iloc[1:],
            expected,
        )

    def test_absolute_returns(self, prices):
        result = build_volatility_features(prices)

        np.testing.assert_allclose(
            result["absolute_return"].iloc[1:],
            result["log_return"].iloc[1:].abs(),
        )

    def test_squared_returns(self, prices):
        result = build_volatility_features(prices)

        np.testing.assert_allclose(
            result["squared_return"].iloc[1:],
            result["log_return"].iloc[1:] ** 2,
        )

    @pytest.mark.parametrize(
        "window",
        [5, 10, 21, 63],
    )
    def test_realized_volatility(self, prices, window):
        result = build_volatility_features(prices)

        log_returns = np.diff(np.log(prices.to_numpy()))

        position = 100

        historical = log_returns[position - window : position]

        expected = np.sqrt(252 * np.mean(historical**2))

        assert result[f"realized_volatility_{window}"].iloc[position] == pytest.approx(expected)

    @pytest.mark.parametrize(
        "window",
        [5, 10, 21, 63],
    )
    def test_downside_volatility(self, prices, window):
        result = build_volatility_features(prices)

        log_returns = np.diff(np.log(prices.to_numpy()))

        historical = log_returns[100 - window : 100]

        downside = np.minimum(historical, 0.0)

        expected = np.sqrt(252 * np.mean(downside**2))

        assert result[f"downside_volatility_{window}"].iloc[100] == pytest.approx(expected)

    @pytest.mark.parametrize(
        "window",
        [5, 10, 21, 63],
    )
    def test_rolling_mean_return(self, prices, window):
        result = build_volatility_features(prices)

        returns = np.diff(np.log(prices.to_numpy()))

        expected = returns[100 - window : 100].mean()

        assert result[f"mean_return_{window}"].iloc[100] == pytest.approx(expected)

    @pytest.mark.parametrize(
        "window",
        [5, 10, 21, 63],
    )
    def test_log_momentum(self, prices, window):
        result = build_volatility_features(prices)

        expected = np.log(prices.iloc[100] / prices.iloc[100 - window])

        assert result[f"momentum_{window}"].iloc[100] == pytest.approx(expected)

    def test_ewma_independent_calculation(self, prices):
        config = MLConfig(ewma_decay=0.94)

        result = build_volatility_features(
            prices,
            config,
        )

        returns = np.diff(np.log(prices.to_numpy()))

        variance = returns[0] ** 2

        expected = [np.sqrt(252 * variance)]

        for value in returns[1:]:
            variance = 0.94 * variance + 0.06 * value**2

            expected.append(np.sqrt(252 * variance))

        np.testing.assert_allclose(
            result["ewma_volatility"].iloc[1:],
            expected,
            atol=1e-12,
        )

    def test_constant_prices(self, prices):
        constant = prices * 0.0 + 100.0

        result = build_volatility_features(constant)

        assert (result.dropna().to_numpy() == 0.0).all()

    def test_positive_returns_have_no_downside(self, prices):
        rising = pd.Series(
            100.0 * np.exp(0.01 * np.arange(len(prices))),
            index=prices.index,
        )

        result = build_volatility_features(rising)

        downside = result.filter(like="downside_volatility")

        assert (downside.dropna().to_numpy() == 0.0).all()

    def test_annualization(self, prices):
        original = MLConfig()

        alternative = replace(
            original,
            periods_per_year=365,
        )

        first = build_volatility_features(
            prices,
            original,
        ).dropna()

        second = build_volatility_features(
            prices,
            alternative,
        ).dropna()

        for column in first.columns:
            if "volatility" in column:
                np.testing.assert_allclose(
                    second[column],
                    first[column] * np.sqrt(365 / 252),
                )
            else:
                np.testing.assert_allclose(
                    second[column],
                    first[column],
                )


class TestLeakagePrevention:
    @pytest.mark.parametrize(
        "cutoff",
        [64, 100, 150],
    )
    def test_truncated_history_equivalence(
        self,
        prices,
        cutoff,
    ):
        full = build_volatility_features(prices)

        truncated = build_volatility_features(prices.iloc[:cutoff])

        pd.testing.assert_frame_equal(
            full.iloc[:cutoff],
            truncated,
        )

    def test_future_shock_does_not_change_past_features(
        self,
        prices,
    ):
        original = build_volatility_features(prices)

        changed = prices.copy()
        changed.iloc[100:] *= 2.0

        updated = build_volatility_features(changed)

        pd.testing.assert_frame_equal(
            original.iloc[:100],
            updated.iloc[:100],
        )

        assert (
            updated["realized_volatility_5"].iloc[100] > original["realized_volatility_5"].iloc[100]
        )

    def test_price_scale_invariance(self, prices):
        first = build_volatility_features(prices)

        second = build_volatility_features(prices * 1000.0)

        np.testing.assert_allclose(
            first.to_numpy(),
            second.to_numpy(),
            atol=1e-12,
            equal_nan=True,
        )

    def test_input_not_modified(self, prices):
        original = prices.copy(deep=True)

        build_volatility_features(prices)

        pd.testing.assert_series_equal(
            prices,
            original,
        )


class TestFeatureValidation:
    @pytest.mark.parametrize(
        "value",
        [0.0, -1.0, np.nan, np.inf, -np.inf],
    )
    def test_invalid_prices(self, prices, value):
        invalid = prices.copy()
        invalid.iloc[10] = value

        with pytest.raises(ValueError):
            build_volatility_features(invalid)

    @pytest.mark.parametrize(
        "dtype",
        ["str", "bool", "complex128"],
    )
    def test_invalid_dtype(self, prices, dtype):
        with pytest.raises(ValueError):
            build_volatility_features(prices.astype(dtype))

    def test_invalid_configuration(self, prices):
        with pytest.raises(ValueError):
            build_volatility_features(
                prices,
                config={},
            )

    def test_invalid_feature_name_configuration(self):
        with pytest.raises(ValueError):
            feature_names(None)

    def test_non_series(self, prices):
        with pytest.raises(ValueError):
            build_volatility_features(prices.to_frame())

    def test_invalid_index(self, prices):
        with pytest.raises(ValueError):
            build_volatility_features(prices.reset_index(drop=True))

    def test_insufficient_observations(self, prices):
        with pytest.raises(ValueError):
            build_volatility_features(prices.iloc[:63])

    def test_minimum_observation_count(self, prices):
        result = build_volatility_features(prices.iloc[:64])

        assert len(result.dropna()) == 1

    def test_unsorted_index(self, prices):
        with pytest.raises(ValueError):
            build_volatility_features(prices.iloc[::-1])

    def test_timezone_aware_index(self, prices):
        with pytest.raises(ValueError):
            build_volatility_features(prices.tz_localize("UTC"))

    def test_duplicate_dates(self, prices):
        invalid = prices.copy()

        dates = invalid.index.to_list()
        dates[1] = dates[0]

        invalid.index = pd.DatetimeIndex(dates)

        with pytest.raises(ValueError):
            build_volatility_features(invalid)

    def test_missing_dates(self, prices):
        invalid = prices.copy()

        dates = invalid.index.to_list()
        dates[0] = pd.NaT

        invalid.index = pd.DatetimeIndex(dates)

        with pytest.raises(ValueError):
            build_volatility_features(invalid)

    def test_validated_prices_are_independent(self, prices):
        validated = validate_feature_prices(
            prices,
            MLConfig(),
        )

        validated.iloc[0] = 999.0

        assert prices.iloc[0] == 100.0
