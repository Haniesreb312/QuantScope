"""Historical financial market data retrieval from PostgreSQL."""

from collections.abc import Sequence
from datetime import date
from typing import Literal

import pandas as pd
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from quantscope.analytics.exceptions import (
    AnalyticsValidationError,
    MarketDataDatabaseError,
    MarketDataNotFoundError,
)
from quantscope.database.models import Asset, DailyPrice
from quantscope.database.session import session_scope

PriceField = Literal["close", "adjusted_close"]

HISTORICAL_COLUMNS = [
    "symbol",
    "date",
    "open",
    "high",
    "low",
    "close",
    "adjusted_close",
    "volume",
    "dividends",
    "stock_splits",
    "currency",
    "source",
]


def normalize_symbols(symbols: Sequence[str]) -> list[str]:
    """Normalize financial symbols while preserving their order."""
    if isinstance(symbols, str) or not symbols:
        raise AnalyticsValidationError("Provide a non-empty sequence of financial symbols.")

    normalized: list[str] = []

    for symbol in symbols:
        if not isinstance(symbol, str):
            raise AnalyticsValidationError("Financial symbols must be strings.")

        clean_symbol = symbol.strip().upper()

        if not clean_symbol:
            raise AnalyticsValidationError("Financial symbols must not be empty.")

        if clean_symbol not in normalized:
            normalized.append(clean_symbol)

    return normalized


def validate_date_range(start: date, end: date) -> None:
    """Validate an inclusive-start, exclusive-end date range."""
    if type(start) is not date or type(end) is not date:
        raise AnalyticsValidationError("Start and end must be date objects.")

    if start >= end:
        raise AnalyticsValidationError("Start date must be earlier than end date.")


def query_historical_data(
    session: Session,
    symbols: Sequence[str],
    start: date,
    end: date,
) -> pd.DataFrame:
    """Retrieve historical observations using an existing session."""
    normalized_symbols = normalize_symbols(symbols)
    validate_date_range(start, end)

    statement = (
        select(
            Asset.symbol.label("symbol"),
            DailyPrice.trading_date.label("date"),
            DailyPrice.open.label("open"),
            DailyPrice.high.label("high"),
            DailyPrice.low.label("low"),
            DailyPrice.close.label("close"),
            DailyPrice.adjusted_close.label("adjusted_close"),
            DailyPrice.volume.label("volume"),
            DailyPrice.dividends.label("dividends"),
            DailyPrice.stock_splits.label("stock_splits"),
            Asset.currency.label("currency"),
            DailyPrice.source.label("source"),
        )
        .select_from(DailyPrice)
        .join(Asset, DailyPrice.asset_id == Asset.asset_id)
        .where(
            Asset.symbol.in_(normalized_symbols),
            DailyPrice.trading_date >= start,
            DailyPrice.trading_date < end,
        )
        .order_by(Asset.symbol, DailyPrice.trading_date)
    )

    try:
        records = session.execute(statement).mappings().all()
    except SQLAlchemyError:
        raise MarketDataDatabaseError("Unable to retrieve historical market data.") from None

    if not records:
        raise MarketDataNotFoundError(
            "No historical observations exist for the requested symbols and date range."
        )

    data = pd.DataFrame(
        [dict(record) for record in records],
        columns=HISTORICAL_COLUMNS,
    )

    data["date"] = pd.to_datetime(data["date"]).astype("datetime64[ms]")

    available_symbols = set(data["symbol"])
    missing_symbols = set(normalized_symbols) - available_symbols

    if missing_symbols:
        missing = ", ".join(sorted(missing_symbols))

        raise MarketDataNotFoundError(f"No historical observations found for: {missing}.")

    if data.duplicated(subset=["symbol", "date"]).any():
        raise AnalyticsValidationError(
            "Historical data contains duplicate symbol/date observations."
        )

    return data.sort_values(["symbol", "date"]).reset_index(drop=True)


def get_historical_data(
    symbols: Sequence[str],
    start: date,
    end: date,
) -> pd.DataFrame:
    """Retrieve historical observations using a managed database session."""
    with session_scope() as session:
        return query_historical_data(
            session=session,
            symbols=symbols,
            start=start,
            end=end,
        )


def build_price_matrix(
    data: pd.DataFrame,
    symbols: Sequence[str],
    price_field: PriceField = "adjusted_close",
) -> pd.DataFrame:
    """Convert historical observations into an aligned price matrix."""
    normalized_symbols = normalize_symbols(symbols)

    if price_field not in {"close", "adjusted_close"}:
        raise AnalyticsValidationError(f"Unsupported price field: {price_field}.")

    if data.empty:
        raise MarketDataNotFoundError("Cannot build a price matrix from empty historical data.")

    required_columns = {"symbol", "date", price_field}
    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        missing = ", ".join(sorted(missing_columns))

        raise AnalyticsValidationError(f"Historical data is missing required columns: {missing}.")

    selected = data.loc[
        data["symbol"].isin(normalized_symbols),
        ["symbol", "date", price_field],
    ].copy()

    if selected.duplicated(subset=["symbol", "date"]).any():
        raise AnalyticsValidationError("Cannot align duplicate symbol/date observations.")

    missing_symbols = set(normalized_symbols) - set(selected["symbol"])

    if missing_symbols:
        missing = ", ".join(sorted(missing_symbols))

        raise MarketDataNotFoundError(f"Price data is unavailable for: {missing}.")

    matrix = selected.pivot(
        index="date",
        columns="symbol",
        values=price_field,
    )

    matrix = matrix.reindex(columns=normalized_symbols).sort_index()

    matrix.index.name = "date"
    matrix.columns.name = None

    if matrix.isna().any().any():
        raise AnalyticsValidationError(
            "Price matrix contains missing observations. "
            "Requested assets must have aligned trading dates."
        )

    return matrix.astype("float64")


def get_price_matrix(
    symbols: Sequence[str],
    start: date,
    end: date,
    price_field: PriceField = "adjusted_close",
) -> pd.DataFrame:
    """Retrieve and align historical financial price series."""
    historical_data = get_historical_data(
        symbols=symbols,
        start=start,
        end=end,
    )

    return build_price_matrix(
        data=historical_data,
        symbols=symbols,
        price_field=price_field,
    )
