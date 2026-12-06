"""PostgreSQL integration tests for the quantitative analytics engine."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import delete

from quantscope.analytics.exceptions import (
    AnalyticsValidationError,
    MarketDataNotFoundError,
)
from quantscope.analytics.market_data import (
    get_historical_data,
    get_price_matrix,
)
from quantscope.analytics.service import (
    AnalyticsConfig,
    analyze_market,
)
from quantscope.database.models import DailyPrice
from quantscope.database.repositories import (
    get_asset_count,
    get_daily_price_count,
    upsert_assets,
    upsert_daily_prices,
)
from quantscope.database.session import session_scope

START = date(2024, 1, 2)
END = date(2024, 1, 9)

DATES = [
    date(2024, 1, 2),
    date(2024, 1, 3),
    date(2024, 1, 4),
    date(2024, 1, 5),
    date(2024, 1, 8),
]

PRICES = {
    "AAPL": [100.0, 110.0, 99.0, 108.9, 105.0],
    "MSFT": [200.0, 190.0, 209.0, 200.0, 220.0],
}


@pytest.fixture
def populated_market(database_engine):
    """Populate only the isolated PostgreSQL test database."""
    with session_scope() as session:
        asset_ids = upsert_assets(session)

        records = []

        for symbol, prices in PRICES.items():
            for trading_date, price in zip(
                DATES,
                prices,
                strict=True,
            ):
                records.append(
                    {
                        "asset_id": asset_ids[symbol],
                        "trading_date": trading_date,
                        "open": price,
                        "high": price + 2.0,
                        "low": price - 2.0,
                        "close": price,
                        "adjusted_close": price * 0.95,
                        "volume": 1000000,
                        "dividends": 0.0,
                        "stock_splits": 0.0,
                        "source": "synthetic",
                    }
                )

        upsert_daily_prices(
            session,
            records,
        )

    return asset_ids


class TestHistoricalMarketRetrieval:
    def test_retrieve_all_observations(self, populated_market):
        result = get_historical_data(
            ["AAPL", "MSFT"],
            START,
            END,
        )

        assert result.shape == (10, 12)
        assert set(result["symbol"]) == {"AAPL", "MSFT"}

    def test_single_asset(self, populated_market):
        result = get_historical_data(
            ["AAPL"],
            START,
            END,
        )

        assert len(result) == 5
        assert result["symbol"].unique().tolist() == ["AAPL"]

    def test_inclusive_start(self, populated_market):
        result = get_historical_data(
            ["AAPL"],
            date(2024, 1, 3),
            END,
        )

        assert len(result) == 4

        assert result["date"].min().date() == date(2024, 1, 3)

    def test_exclusive_end(self, populated_market):
        result = get_historical_data(
            ["AAPL"],
            START,
            date(2024, 1, 5),
        )

        assert len(result) == 3

        assert result["date"].max().date() == date(2024, 1, 4)

    def test_symbol_normalization(self, populated_market):
        result = get_historical_data(
            [" aapl ", "AAPL", "msft"],
            START,
            END,
        )

        assert len(result) == 10

    def test_missing_asset(self, populated_market):
        with pytest.raises(MarketDataNotFoundError):
            get_historical_data(
                ["AAPL", "SPY"],
                START,
                END,
            )

    def test_unknown_asset(self, populated_market):
        with pytest.raises(MarketDataNotFoundError):
            get_historical_data(
                ["UNKNOWN"],
                START,
                END,
            )

    def test_empty_date_range(self, populated_market):
        with pytest.raises(MarketDataNotFoundError):
            get_historical_data(
                ["AAPL"],
                date(2020, 1, 1),
                date(2021, 1, 1),
            )


class TestPriceMatrixIntegration:
    def test_adjusted_prices(self, populated_market):
        result = get_price_matrix(
            ["AAPL", "MSFT"],
            START,
            END,
        )

        expected = np.column_stack([PRICES["AAPL"], PRICES["MSFT"]]) * 0.95

        np.testing.assert_allclose(
            result,
            expected,
        )

    def test_unadjusted_prices(self, populated_market):
        result = get_price_matrix(
            ["AAPL", "MSFT"],
            START,
            END,
            price_field="close",
        )

        expected = np.column_stack([PRICES["AAPL"], PRICES["MSFT"]])

        np.testing.assert_allclose(
            result,
            expected,
        )

    def test_asset_order_preserved(self, populated_market):
        result = get_price_matrix(
            ["MSFT", "AAPL"],
            START,
            END,
        )

        assert result.columns.tolist() == [
            "MSFT",
            "AAPL",
        ]

    def test_date_order_preserved(self, populated_market):
        result = get_price_matrix(
            ["AAPL", "MSFT"],
            START,
            END,
        )

        assert result.index.is_monotonic_increasing

        assert result.index.date.tolist() == DATES

    def test_unaligned_trading_dates(self, populated_market):
        with session_scope() as session:
            session.execute(
                delete(DailyPrice).where(
                    DailyPrice.asset_id == populated_market["AAPL"],
                    DailyPrice.trading_date == DATES[0],
                )
            )

        with pytest.raises(AnalyticsValidationError):
            get_price_matrix(
                ["AAPL", "MSFT"],
                START,
                END,
            )


class TestAnalyticsServiceIntegration:
    def test_complete_market_analysis(self, populated_market):
        result = analyze_market(
            ["AAPL", "MSFT"],
            START,
            END,
        )

        assert result.asset_count == 2
        assert result.price_observations == 5
        assert result.return_observations == 4
        assert result.summary.shape == (2, 16)

        np.testing.assert_allclose(
            result.summary["total_return"],
            [0.05, 0.10],
            atol=1e-12,
        )

    def test_custom_analytics_configuration(self, populated_market):
        config = AnalyticsConfig(
            annual_risk_free_rate=0.03,
            confidence_level=0.99,
            initial_investment=25000.0,
            price_field="close",
        )

        result = analyze_market(
            ["AAPL", "MSFT"],
            START,
            END,
            config=config,
        )

        assert result.config == config

        np.testing.assert_allclose(
            result.summary["final_wealth"],
            [26250.0, 27500.0],
        )

    def test_analysis_is_read_only(self, populated_market):
        with session_scope() as session:
            original_assets = get_asset_count(session)
            original_prices = get_daily_price_count(session)

        analyze_market(
            ["AAPL", "MSFT"],
            START,
            END,
        )

        with session_scope() as session:
            final_assets = get_asset_count(session)
            final_prices = get_daily_price_count(session)

        assert final_assets == original_assets
        assert final_prices == original_prices == 10

    def test_repeated_analysis_consistency(self, populated_market):
        first = analyze_market(
            ["AAPL", "MSFT"],
            START,
            END,
        )

        second = analyze_market(
            ["AAPL", "MSFT"],
            START,
            END,
        )

        pd.testing.assert_frame_equal(
            first.summary,
            second.summary,
        )

        pd.testing.assert_frame_equal(
            first.annualized_covariance,
            second.annualized_covariance,
        )

    def test_single_asset_analysis(self, populated_market):
        result = analyze_market(
            ["AAPL"],
            START,
            END,
        )

        assert result.summary.shape == (1, 16)

        assert result.summary.loc["AAPL", "total_return"] == pytest.approx(0.05)
