"""Tests for the unified quantitative analytics service."""

from datetime import date
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from quantscope.analytics.exceptions import (
    AnalyticsCalculationError,
    AnalyticsValidationError,
    InsufficientDataError,
    MarketDataNotFoundError,
)
from quantscope.analytics.service import (
    AnalyticsConfig,
    AnalyticsResult,
    analyze_market,
    analyze_prices,
)


@pytest.fixture
def prices():
    return pd.DataFrame(
        {
            "AAPL": [100.0, 110.0, 99.0, 108.9, 105.0],
            "MSFT": [200.0, 190.0, 209.0, 200.0, 220.0],
        },
        index=pd.date_range("2024-01-02", periods=5),
    )


class TestAnalyticsConfig:
    def test_defaults(self):
        config = AnalyticsConfig()

        assert config.periods_per_year == 252
        assert config.annual_risk_free_rate == 0.0
        assert config.confidence_level == 0.95
        assert config.initial_investment == 10000.0
        assert config.price_field == "adjusted_close"


class TestAnalyzePrices:
    def test_result_type(self, prices):
        result = analyze_prices(prices)

        assert isinstance(result, AnalyticsResult)

    def test_asset_count(self, prices):
        result = analyze_prices(prices)

        assert result.asset_count == 2

    def test_observation_counts(self, prices):
        result = analyze_prices(prices)

        assert result.price_observations == 5
        assert result.return_observations == 4

    def test_summary_dimensions(self, prices):
        result = analyze_prices(prices)

        assert result.summary.shape == (2, 16)

    def test_summary_asset_labels(self, prices):
        result = analyze_prices(prices)

        assert result.summary.index.tolist() == [
            "AAPL",
            "MSFT",
        ]

    def test_total_returns(self, prices):
        result = analyze_prices(prices)

        np.testing.assert_allclose(
            result.summary["total_return"],
            [0.05, 0.10],
            atol=1e-12,
        )

    def test_final_wealth(self, prices):
        result = analyze_prices(prices)

        np.testing.assert_allclose(
            result.summary["final_wealth"],
            [10500.0, 11000.0],
        )

    def test_return_dimensions(self, prices):
        result = analyze_prices(prices)

        assert result.simple_returns.shape == (4, 2)
        assert result.log_returns.shape == (4, 2)
        assert result.cumulative_returns.shape == (4, 2)

    def test_price_based_dimensions(self, prices):
        result = analyze_prices(prices)

        assert result.prices.shape == (5, 2)
        assert result.wealth_index.shape == (5, 2)
        assert result.drawdowns.shape == (5, 2)

    def test_matrix_dimensions(self, prices):
        result = analyze_prices(prices)

        assert result.covariance.shape == (2, 2)
        assert result.annualized_covariance.shape == (2, 2)
        assert result.pearson_correlation.shape == (2, 2)
        assert result.spearman_correlation.shape == (2, 2)

    def test_drawdown_consistency(self, prices):
        result = analyze_prices(prices)

        np.testing.assert_allclose(
            result.summary["max_drawdown"],
            result.drawdowns.min(),
        )

    def test_compounding_consistency(self, prices):
        result = analyze_prices(prices)

        np.testing.assert_allclose(
            result.summary["total_return"],
            result.cumulative_returns.iloc[-1],
        )

    def test_covariance_consistency(self, prices):
        result = analyze_prices(prices)

        np.testing.assert_allclose(
            result.annualized_covariance,
            result.covariance * 252,
        )

    def test_volatility_consistency(self, prices):
        result = analyze_prices(prices)

        np.testing.assert_allclose(
            np.diag(result.annualized_covariance),
            result.summary["annualized_volatility"] ** 2,
        )

    def test_finite_summary(self, prices):
        result = analyze_prices(prices)

        assert np.isfinite(result.summary.to_numpy()).all()

    def test_custom_configuration(self, prices):
        config = AnalyticsConfig(
            periods_per_year=12,
            annual_risk_free_rate=0.03,
            confidence_level=0.90,
            initial_investment=1000.0,
        )

        result = analyze_prices(prices, config)

        assert result.config == config

        np.testing.assert_allclose(
            result.wealth_index.iloc[0],
            [1000.0, 1000.0],
        )

        np.testing.assert_allclose(
            result.summary["final_wealth"],
            [1050.0, 1100.0],
        )

        np.testing.assert_allclose(
            result.annualized_covariance,
            result.covariance * 12,
        )

    def test_single_asset(self, prices):
        result = analyze_prices(prices[["AAPL"]])

        assert result.asset_count == 1
        assert result.summary.shape == (1, 16)
        assert result.covariance.shape == (1, 1)

    def test_input_not_modified(self, prices):
        original = prices.copy(deep=True)

        analyze_prices(prices)

        pd.testing.assert_frame_equal(prices, original)

    def test_result_prices_independent(self, prices):
        result = analyze_prices(prices)

        result.prices.iloc[0, 0] = 999.0

        assert prices.iloc[0, 0] == 100.0

    def test_invalid_input_type(self):
        with pytest.raises(AnalyticsValidationError):
            analyze_prices(pd.Series([100.0, 110.0, 99.0]))

    def test_insufficient_observations(self, prices):
        with pytest.raises(InsufficientDataError):
            analyze_prices(prices.iloc[:2])

    def test_missing_prices(self, prices):
        prices.iloc[0, 0] = np.nan

        with pytest.raises(AnalyticsValidationError):
            analyze_prices(prices)

    def test_invalid_confidence(self, prices):
        config = AnalyticsConfig(confidence_level=1.0)

        with pytest.raises(AnalyticsValidationError):
            analyze_prices(prices, config)

    def test_invalid_frequency(self, prices):
        config = AnalyticsConfig(periods_per_year=0)

        with pytest.raises(AnalyticsValidationError):
            analyze_prices(prices, config)

    def test_invalid_initial_investment(self, prices):
        config = AnalyticsConfig(initial_investment=0.0)

        with pytest.raises(AnalyticsValidationError):
            analyze_prices(prices, config)

    def test_invalid_price_field(self, prices):
        config = AnalyticsConfig(price_field="invalid")

        with pytest.raises(AnalyticsValidationError):
            analyze_prices(prices, config)

    def test_undefined_correlation(self):
        prices = pd.DataFrame({"AAPL": [100.0, 100.0, 100.0]})

        with pytest.raises(AnalyticsCalculationError):
            analyze_prices(prices)


class TestAnalyzeMarket:
    def test_database_retrieval_delegation(self, prices):
        with patch(
            "quantscope.analytics.service.get_price_matrix",
            return_value=prices,
        ) as retrieval:
            result = analyze_market(
                symbols=["AAPL", "MSFT"],
                start=date(2024, 1, 1),
                end=date(2025, 1, 1),
            )

        retrieval.assert_called_once_with(
            symbols=["AAPL", "MSFT"],
            start=date(2024, 1, 1),
            end=date(2025, 1, 1),
            price_field="adjusted_close",
        )

        assert result.asset_count == 2

    def test_custom_price_field(self, prices):
        config = AnalyticsConfig(price_field="close")

        with patch(
            "quantscope.analytics.service.get_price_matrix",
            return_value=prices,
        ) as retrieval:
            result = analyze_market(
                symbols=["AAPL", "MSFT"],
                start=date(2024, 1, 1),
                end=date(2025, 1, 1),
                config=config,
            )

        assert retrieval.call_args.kwargs["price_field"] == "close"
        assert result.config == config

    def test_missing_market_data(self):
        with (
            patch(
                "quantscope.analytics.service.get_price_matrix",
                side_effect=MarketDataNotFoundError("No data"),
            ),
            pytest.raises(MarketDataNotFoundError),
        ):
            analyze_market(
                symbols=["AAPL"],
                start=date(2024, 1, 1),
                end=date(2025, 1, 1),
            )
