"""Unit tests for historical analytics data retrieval and alignment."""

from datetime import date, datetime
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from sqlalchemy.exc import SQLAlchemyError

from quantscope.analytics.exceptions import (
    AnalyticsError,
    AnalyticsValidationError,
    MarketDataNotFoundError,
)
from quantscope.analytics.market_data import (
    HISTORICAL_COLUMNS,
    build_price_matrix,
    get_historical_data,
    get_price_matrix,
    normalize_symbols,
    query_historical_data,
    validate_date_range,
)

START = date(2024, 1, 1)
END = date(2024, 2, 1)


@pytest.fixture
def historical_data():
    records = []

    for symbol, prices in {
        "AAPL": [100.0, 110.0, 105.0],
        "MSFT": [200.0, 190.0, 210.0],
    }.items():
        dates = pd.date_range(
            "2024-01-02",
            periods=3,
        )

        for trading_date, price in zip(
            dates,
            prices,
            strict=True,
        ):
            records.append(
                {
                    "symbol": symbol,
                    "date": trading_date,
                    "open": price,
                    "high": price + 2.0,
                    "low": price - 2.0,
                    "close": price,
                    "adjusted_close": price * 0.95,
                    "volume": 1000000,
                    "dividends": 0.0,
                    "stock_splits": 0.0,
                    "currency": "USD",
                    "source": "synthetic",
                }
            )

    return pd.DataFrame(
        records,
        columns=HISTORICAL_COLUMNS,
    )


@pytest.fixture
def session(historical_data):
    session = MagicMock()

    records = historical_data.to_dict(orient="records")

    session.execute.return_value.mappings.return_value.all.return_value = records

    return session


class TestSymbolNormalization:
    def test_normalization(self):
        assert normalize_symbols([" aapl ", "msft", "SPY"]) == ["AAPL", "MSFT", "SPY"]

    def test_duplicate_symbols_removed(self):
        assert normalize_symbols(["AAPL", "aapl", " MSFT ", "MSFT"]) == ["AAPL", "MSFT"]

    def test_original_order_preserved(self):
        assert normalize_symbols(["SPY", "AAPL", "MSFT"]) == ["SPY", "AAPL", "MSFT"]

    def test_tuple_input(self):
        assert normalize_symbols(("AAPL", "MSFT")) == ["AAPL", "MSFT"]

    @pytest.mark.parametrize(
        "symbols",
        [[], (), "AAPL", None, [""]],
    )
    def test_invalid_symbol_sequences(self, symbols):
        with pytest.raises(AnalyticsValidationError):
            normalize_symbols(symbols)

    @pytest.mark.parametrize(
        "symbols",
        [["AAPL", 123], ["AAPL", None], ["   "]],
    )
    def test_invalid_symbol_values(self, symbols):
        with pytest.raises(AnalyticsValidationError):
            normalize_symbols(symbols)


class TestDateRangeValidation:
    def test_valid_range(self):
        validate_date_range(START, END)

    def test_same_start_and_end(self):
        with pytest.raises(AnalyticsValidationError):
            validate_date_range(START, START)

    def test_reversed_range(self):
        with pytest.raises(AnalyticsValidationError):
            validate_date_range(END, START)

    @pytest.mark.parametrize(
        "start,end",
        [
            ("2024-01-01", END),
            (START, "2024-02-01"),
            (None, END),
            (START, None),
            (datetime(2024, 1, 1), END),
        ],
    )
    def test_invalid_date_types(self, start, end):
        with pytest.raises(AnalyticsValidationError):
            validate_date_range(start, end)


class TestHistoricalQuery:
    def test_successful_query(self, session):
        result = query_historical_data(
            session,
            ["AAPL", "MSFT"],
            START,
            END,
        )

        assert result.shape == (6, 12)
        assert result.columns.tolist() == HISTORICAL_COLUMNS

        session.execute.assert_called_once()

    def test_date_dtype(self, session):
        result = query_historical_data(
            session,
            ["AAPL", "MSFT"],
            START,
            END,
        )

        assert str(result["date"].dtype) == "datetime64[ms]"

    def test_chronological_order(
        self,
        session,
        historical_data,
    ):
        records = historical_data.iloc[::-1].to_dict(orient="records")

        session.execute.return_value.mappings.return_value.all.return_value = records

        result = query_historical_data(
            session,
            ["AAPL", "MSFT"],
            START,
            END,
        )

        for _, group in result.groupby("symbol"):
            assert group["date"].is_monotonic_increasing

    def test_no_observations(self, session):
        session.execute.return_value.mappings.return_value.all.return_value = []

        with pytest.raises(MarketDataNotFoundError):
            query_historical_data(
                session,
                ["AAPL"],
                START,
                END,
            )

    def test_missing_requested_asset(self, session):
        with pytest.raises(
            MarketDataNotFoundError,
            match="SPY",
        ):
            query_historical_data(
                session,
                ["AAPL", "MSFT", "SPY"],
                START,
                END,
            )

    def test_duplicate_observations(
        self,
        session,
        historical_data,
    ):
        records = historical_data.to_dict(orient="records")

        records.append(records[0].copy())

        session.execute.return_value.mappings.return_value.all.return_value = records

        with pytest.raises(AnalyticsValidationError):
            query_historical_data(
                session,
                ["AAPL", "MSFT"],
                START,
                END,
            )

    def test_database_error(self, session):
        session.execute.side_effect = SQLAlchemyError("Internal database error")

        with pytest.raises(
            AnalyticsError,
            match="Unable to retrieve historical market data",
        ):
            query_historical_data(
                session,
                ["AAPL"],
                START,
                END,
            )


class TestPriceMatrix:
    def test_adjusted_price_matrix(self, historical_data):
        result = build_price_matrix(
            historical_data,
            ["AAPL", "MSFT"],
        )

        assert result.shape == (3, 2)

        np.testing.assert_allclose(
            result.to_numpy(),
            [
                [95.0, 190.0],
                [104.5, 180.5],
                [99.75, 199.5],
            ],
            atol=1e-12,
        )

    def test_unadjusted_price_matrix(self, historical_data):
        result = build_price_matrix(
            historical_data,
            ["AAPL", "MSFT"],
            price_field="close",
        )

        np.testing.assert_allclose(
            result.to_numpy(),
            [
                [100.0, 200.0],
                [110.0, 190.0],
                [105.0, 210.0],
            ],
        )

    def test_requested_order_preserved(self, historical_data):
        result = build_price_matrix(
            historical_data,
            ["MSFT", "AAPL"],
        )

        assert result.columns.tolist() == [
            "MSFT",
            "AAPL",
        ]

    def test_single_asset(self, historical_data):
        result = build_price_matrix(
            historical_data,
            ["AAPL"],
        )

        assert result.shape == (3, 1)

    def test_float64_output(self, historical_data):
        result = build_price_matrix(
            historical_data,
            ["AAPL", "MSFT"],
        )

        assert (result.dtypes == np.dtype("float64")).all()

    def test_sorted_dates(self, historical_data):
        result = build_price_matrix(
            historical_data.iloc[::-1],
            ["AAPL", "MSFT"],
        )

        assert result.index.is_monotonic_increasing

    def test_invalid_price_field(self, historical_data):
        with pytest.raises(AnalyticsValidationError):
            build_price_matrix(
                historical_data,
                ["AAPL"],
                price_field="invalid",
            )

    def test_empty_historical_data(self):
        with pytest.raises(MarketDataNotFoundError):
            build_price_matrix(
                pd.DataFrame(),
                ["AAPL"],
            )

    @pytest.mark.parametrize(
        "column",
        ["symbol", "date", "adjusted_close"],
    )
    def test_missing_required_column(
        self,
        historical_data,
        column,
    ):
        data = historical_data.drop(columns=column)

        with pytest.raises(AnalyticsValidationError):
            build_price_matrix(
                data,
                ["AAPL"],
            )

    def test_duplicate_observations(self, historical_data):
        data = pd.concat(
            [
                historical_data,
                historical_data.iloc[[0]],
            ],
            ignore_index=True,
        )

        with pytest.raises(AnalyticsValidationError):
            build_price_matrix(
                data,
                ["AAPL", "MSFT"],
            )

    def test_missing_asset(self, historical_data):
        with pytest.raises(MarketDataNotFoundError):
            build_price_matrix(
                historical_data,
                ["AAPL", "SPY"],
            )

    def test_unaligned_observations(self, historical_data):
        data = historical_data.iloc[1:]

        with pytest.raises(AnalyticsValidationError):
            build_price_matrix(
                data,
                ["AAPL", "MSFT"],
            )

    def test_missing_price(self, historical_data):
        historical_data.loc[0, "adjusted_close"] = np.nan

        with pytest.raises(AnalyticsValidationError):
            build_price_matrix(
                historical_data,
                ["AAPL", "MSFT"],
            )

    def test_input_not_modified(self, historical_data):
        original = historical_data.copy(deep=True)

        build_price_matrix(
            historical_data,
            ["AAPL", "MSFT"],
        )

        pd.testing.assert_frame_equal(
            historical_data,
            original,
        )


class TestManagedRetrieval:
    def test_managed_session(self, session):
        with patch("quantscope.analytics.market_data.session_scope") as scope:
            scope.return_value.__enter__.return_value = session

            result = get_historical_data(
                ["AAPL", "MSFT"],
                START,
                END,
            )

        assert result.shape == (6, 12)

        scope.assert_called_once()
        scope.return_value.__exit__.assert_called_once()

    def test_get_price_matrix(self, historical_data):
        with patch(
            "quantscope.analytics.market_data.get_historical_data",
            return_value=historical_data,
        ) as retrieval:
            result = get_price_matrix(
                ["AAPL", "MSFT"],
                START,
                END,
                price_field="close",
            )

        retrieval.assert_called_once_with(
            symbols=["AAPL", "MSFT"],
            start=START,
            end=END,
        )

        assert result.shape == (3, 2)
        assert result.loc[
            pd.Timestamp("2024-01-02"),
            "AAPL",
        ] == pytest.approx(100.0)

    def test_retrieval_error_propagates(self):
        with (
            patch(
                "quantscope.analytics.market_data.get_historical_data",
                side_effect=MarketDataNotFoundError("No data"),
            ),
            pytest.raises(MarketDataNotFoundError),
        ):
            get_price_matrix(
                ["AAPL"],
                START,
                END,
            )
