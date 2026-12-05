"""Load validated historical market datasets into PostgreSQL."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from time import perf_counter
from typing import Any

import pandas as pd

from quantscope.core.config import get_settings
from quantscope.core.logging import get_logger
from quantscope.database.exceptions import DatabaseError
from quantscope.database.repositories import (
    get_asset_count,
    get_daily_price_count,
    upsert_assets,
    upsert_daily_prices,
)
from quantscope.database.session import session_scope
from quantscope.ingestion.storage import load_market_data
from quantscope.ingestion.universe import get_asset, get_symbols

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class LoadResult:
    """Summary of a completed database loading operation."""

    requested_assets: int
    processed_assets: int
    source_records: int
    affected_records: int
    unchanged_records: int
    database_assets: int
    database_records: int
    elapsed_seconds: float


def discover_market_files(
    symbols: list[str],
    start: date,
    end: date,
) -> dict[str, Path]:
    """Find exact historical datasets for the requested period."""

    if start >= end:
        raise ValueError("Start date must be before end date")

    if not symbols:
        raise ValueError("At least one asset is required")

    settings = get_settings()

    root = settings.processed_data_dir / "market" / "daily"

    filename = f"{start.isoformat()}_{end.isoformat()}.parquet"

    files: dict[str, Path] = {}

    for requested_symbol in symbols:
        asset = get_asset(requested_symbol)
        symbol = asset.symbol

        if symbol in files:
            raise ValueError(f"Duplicate requested asset: {symbol}")

        path = root / symbol / filename

        if not path.is_file():
            raise FileNotFoundError(f"Missing historical dataset: {symbol}/{filename}")

        files[symbol] = path

    return files


def prepare_price_records(
    data: pd.DataFrame,
    symbol: str,
    asset_id: int,
    start: date,
    end: date,
) -> list[dict[str, Any]]:
    """Convert validated market observations into database records."""

    asset = get_asset(symbol)

    if not data["symbol"].eq(asset.symbol).all():
        raise DatabaseError(f"Unexpected symbol in dataset for {asset.symbol}")

    if not data["currency"].eq(asset.currency).all():
        raise DatabaseError(f"Currency mismatch for {asset.symbol}")

    dates = data["date"]

    if dates.lt(pd.Timestamp(start)).any() or dates.ge(pd.Timestamp(end)).any():
        raise DatabaseError(f"Out-of-range dates for {asset.symbol}")

    records: list[dict[str, Any]] = []

    for row in data.itertuples(index=False):
        records.append(
            {
                "asset_id": asset_id,
                "trading_date": row.date.date(),
                "open": float(row.open),
                "high": float(row.high),
                "low": float(row.low),
                "close": float(row.close),
                "adjusted_close": float(row.adjusted_close),
                "volume": int(row.volume),
                "dividends": float(row.dividends),
                "stock_splits": float(row.stock_splits),
                "source": str(row.source),
            }
        )

    return records


def load_historical_market_data(
    start: date,
    end: date,
    symbols: list[str] | None = None,
    batch_size: int = 1000,
) -> LoadResult:
    """Load historical datasets within one database transaction."""

    if batch_size <= 0:
        raise ValueError("Batch size must be positive")

    started = perf_counter()

    requested_symbols = get_symbols() if symbols is None else symbols

    files = discover_market_files(
        requested_symbols,
        start,
        end,
    )

    logger.info(
        "Discovered %d historical datasets",
        len(files),
    )

    source_records = 0
    affected_records = 0
    processed_assets = 0

    with session_scope() as session:
        asset_ids = upsert_assets(session)

        logger.info(
            "Asset registry contains %d supported assets",
            len(asset_ids),
        )

        for index, (symbol, path) in enumerate(
            files.items(),
            start=1,
        ):
            logger.info(
                "Processing dataset %d/%d: %s",
                index,
                len(files),
                symbol,
            )

            data = load_market_data(path)

            records = prepare_price_records(
                data=data,
                symbol=symbol,
                asset_id=asset_ids[symbol],
                start=start,
                end=end,
            )

            affected = upsert_daily_prices(
                session=session,
                records=records,
                batch_size=batch_size,
            )

            count = len(records)

            source_records += count
            affected_records += affected
            processed_assets += 1

            logger.info(
                "%s: %d processed, %d changed, %d unchanged",
                symbol,
                count,
                affected,
                count - affected,
            )

        database_assets = get_asset_count(session)
        database_records = get_daily_price_count(session)

    return LoadResult(
        requested_assets=len(files),
        processed_assets=processed_assets,
        source_records=source_records,
        affected_records=affected_records,
        unchanged_records=source_records - affected_records,
        database_assets=database_assets,
        database_records=database_records,
        elapsed_seconds=perf_counter() - started,
    )
