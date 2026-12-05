"""Integrity checks for normalized financial market data."""

import numpy as np
import pandas as pd

from quantscope.ingestion.exceptions import DataValidationError
from quantscope.ingestion.yahoo import MARKET_DATA_COLUMNS

PRICE_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "adjusted_close",
]

NUMERIC_COLUMNS = [
    *PRICE_COLUMNS,
    "volume",
    "dividends",
    "stock_splits",
]


def validate_market_data(data: pd.DataFrame) -> None:
    """Validate normalized daily financial market data."""

    errors: list[str] = []

    if data.empty:
        raise DataValidationError("Market dataset is empty")

    missing_columns = set(MARKET_DATA_COLUMNS) - set(data.columns)

    if missing_columns:
        raise DataValidationError(f"Missing required columns: {sorted(missing_columns)}")

    if data[MARKET_DATA_COLUMNS].isna().any().any():
        errors.append("Missing values detected")

    if data.duplicated(subset=["symbol", "date"]).any():
        errors.append("Duplicate symbol/date records detected")

    # Enforce canonical trading date precision.
    if str(data["date"].dtype) != "datetime64[ms]":
        errors.append("Trading date must use datetime64[ms] precision")
    elif not data["date"].eq(data["date"].dt.normalize()).all():
        errors.append("Trading dates must not contain intraday timestamps")

    for column in NUMERIC_COLUMNS:
        if not pd.api.types.is_numeric_dtype(data[column]):
            errors.append(f"Non-numeric column: {column}")

    if errors:
        raise DataValidationError("; ".join(errors))

    numeric_values = data[NUMERIC_COLUMNS].to_numpy(dtype=float)

    if not np.isfinite(numeric_values).all():
        errors.append("Infinite or invalid numerical values detected")

    if (data[PRICE_COLUMNS] <= 0).any().any():
        errors.append("Non-positive prices detected")

    if (data["volume"] < 0).any():
        errors.append("Negative trading volume detected")

    if (data["volume"] % 1 != 0).any():
        errors.append("Non-integer trading volume detected")

    if (data["dividends"] < 0).any():
        errors.append("Negative dividends detected")

    if (data["stock_splits"] < 0).any():
        errors.append("Negative stock split ratios detected")

    if (data["high"] < data["low"]).any():
        errors.append("High price is below low price")

    if (data["high"] < data[["open", "close"]].max(axis=1)).any():
        errors.append("High price is below opening or closing price")

    if (data["low"] > data[["open", "close"]].min(axis=1)).any():
        errors.append("Low price is above opening or closing price")

    if not data["currency"].str.fullmatch(r"[A-Z]{3}").all():
        errors.append("Invalid currency codes detected")

    if errors:
        raise DataValidationError("; ".join(errors))
