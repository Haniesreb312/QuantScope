"""Tests for financial market data integrity."""

import numpy as np
import pandas as pd
import pytest

from quantscope.ingestion.exceptions import DataValidationError
from quantscope.validation.market_data import validate_market_data


def test_valid_dataset(valid_market_data):
    validate_market_data(valid_market_data)


def test_empty_dataset(valid_market_data):
    data = valid_market_data.iloc[0:0]

    with pytest.raises(
        DataValidationError,
        match="empty",
    ):
        validate_market_data(data)


def test_missing_column(valid_market_data):
    data = valid_market_data.drop(columns=["close"])

    with pytest.raises(
        DataValidationError,
        match="Missing required columns",
    ):
        validate_market_data(data)


def test_missing_value(valid_market_data):
    valid_market_data.loc[0, "close"] = np.nan

    with pytest.raises(
        DataValidationError,
        match="Missing values",
    ):
        validate_market_data(valid_market_data)


def test_duplicate_records(valid_market_data):
    data = pd.concat(
        [
            valid_market_data,
            valid_market_data.iloc[[0]],
        ],
        ignore_index=True,
    )

    with pytest.raises(
        DataValidationError,
        match="Duplicate",
    ):
        validate_market_data(data)


@pytest.mark.parametrize(
    "column",
    [
        "open",
        "high",
        "low",
        "close",
        "adjusted_close",
    ],
)
def test_non_positive_prices(
    valid_market_data,
    column,
):
    valid_market_data.loc[0, column] = -1.0

    with pytest.raises(
        DataValidationError,
        match="Non-positive prices",
    ):
        validate_market_data(valid_market_data)


def test_zero_price(valid_market_data):
    valid_market_data.loc[0, "close"] = 0.0

    with pytest.raises(
        DataValidationError,
        match="Non-positive prices",
    ):
        validate_market_data(valid_market_data)


def test_negative_volume(valid_market_data):
    valid_market_data.loc[0, "volume"] = -100

    with pytest.raises(
        DataValidationError,
        match="Negative trading volume",
    ):
        validate_market_data(valid_market_data)


def test_fractional_volume(valid_market_data):
    valid_market_data["volume"] = valid_market_data["volume"].astype(float)

    valid_market_data.loc[0, "volume"] = 100.5

    with pytest.raises(
        DataValidationError,
        match="Non-integer trading volume",
    ):
        validate_market_data(valid_market_data)


def test_negative_dividends(valid_market_data):
    valid_market_data.loc[0, "dividends"] = -1.0

    with pytest.raises(
        DataValidationError,
        match="Negative dividends",
    ):
        validate_market_data(valid_market_data)


def test_negative_stock_splits(valid_market_data):
    valid_market_data.loc[0, "stock_splits"] = -2.0

    with pytest.raises(
        DataValidationError,
        match="Negative stock split",
    ):
        validate_market_data(valid_market_data)


def test_high_below_low(valid_market_data):
    valid_market_data.loc[0, "high"] = 95.0

    with pytest.raises(
        DataValidationError,
        match="High price is below low price",
    ):
        validate_market_data(valid_market_data)


def test_high_below_close(valid_market_data):
    valid_market_data.loc[0, "high"] = 101.0

    with pytest.raises(
        DataValidationError,
        match="High price is below opening or closing price",
    ):
        validate_market_data(valid_market_data)


def test_low_above_open(valid_market_data):
    valid_market_data.loc[0, "low"] = 101.0

    with pytest.raises(
        DataValidationError,
        match="Low price is above opening or closing price",
    ):
        validate_market_data(valid_market_data)


def test_infinite_value(valid_market_data):
    valid_market_data.loc[0, "adjusted_close"] = np.inf

    with pytest.raises(
        DataValidationError,
        match="Infinite or invalid",
    ):
        validate_market_data(valid_market_data)


def test_invalid_currency(valid_market_data):
    valid_market_data.loc[0, "currency"] = "INVALID"

    with pytest.raises(
        DataValidationError,
        match="Invalid currency",
    ):
        validate_market_data(valid_market_data)


def test_non_numeric_price(valid_market_data):
    valid_market_data["close"] = "invalid"

    with pytest.raises(
        DataValidationError,
        match="Non-numeric column",
    ):
        validate_market_data(valid_market_data)


def test_invalid_datetime_precision(valid_market_data):
    valid_market_data["date"] = valid_market_data["date"].astype("datetime64[s]")

    with pytest.raises(
        DataValidationError,
        match="datetime64",
    ):
        validate_market_data(valid_market_data)


def test_intraday_timestamp(valid_market_data):
    valid_market_data.loc[0, "date"] += pd.Timedelta(hours=5)

    with pytest.raises(
        DataValidationError,
        match="intraday timestamps",
    ):
        validate_market_data(valid_market_data)


def test_valid_corporate_actions(valid_market_data):
    valid_market_data.loc[0, "dividends"] = 0.25
    valid_market_data.loc[1, "stock_splits"] = 2.0

    validate_market_data(valid_market_data)
