"""Database repository operations for financial market data."""

from typing import Any

from sqlalchemy import func, or_, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from quantscope.database.models import Asset, DailyPrice
from quantscope.ingestion.universe import ASSETS


def upsert_assets(session: Session) -> dict[str, int]:
    """Register supported financial assets and return their IDs."""

    records = [
        {
            "symbol": asset.symbol,
            "name": asset.name,
            "asset_type": asset.asset_type,
            "sector": asset.sector,
            "currency": asset.currency,
        }
        for asset in ASSETS
    ]

    statement = insert(Asset).values(records)

    excluded = statement.excluded

    statement = statement.on_conflict_do_update(
        index_elements=[Asset.symbol],
        set_={
            "name": excluded.name,
            "asset_type": excluded.asset_type,
            "sector": excluded.sector,
            "currency": excluded.currency,
            "updated_at": func.now(),
        },
        where=or_(
            Asset.name.is_distinct_from(excluded.name),
            Asset.asset_type.is_distinct_from(excluded.asset_type),
            Asset.sector.is_distinct_from(excluded.sector),
            Asset.currency.is_distinct_from(excluded.currency),
        ),
    )

    session.execute(statement)

    rows = session.execute(
        select(Asset.symbol, Asset.asset_id).where(
            Asset.symbol.in_([asset.symbol for asset in ASSETS])
        )
    ).all()

    return {symbol: asset_id for symbol, asset_id in rows}


def upsert_daily_prices(
    session: Session,
    records: list[dict[str, Any]],
    batch_size: int = 1000,
) -> int:
    """Insert new observations and update changed observations."""

    if batch_size <= 0:
        raise ValueError("Batch size must be positive")

    if not records:
        return 0

    affected_rows = 0

    for offset in range(0, len(records), batch_size):
        batch = records[offset : offset + batch_size]

        statement = insert(DailyPrice).values(batch)

        excluded = statement.excluded

        statement = statement.on_conflict_do_update(
            index_elements=[
                DailyPrice.asset_id,
                DailyPrice.trading_date,
            ],
            set_={
                "open": excluded.open,
                "high": excluded.high,
                "low": excluded.low,
                "close": excluded.close,
                "adjusted_close": excluded.adjusted_close,
                "volume": excluded.volume,
                "dividends": excluded.dividends,
                "stock_splits": excluded.stock_splits,
                "source": excluded.source,
                "ingested_at": func.now(),
            },
            where=or_(
                DailyPrice.open.is_distinct_from(excluded.open),
                DailyPrice.high.is_distinct_from(excluded.high),
                DailyPrice.low.is_distinct_from(excluded.low),
                DailyPrice.close.is_distinct_from(excluded.close),
                DailyPrice.adjusted_close.is_distinct_from(excluded.adjusted_close),
                DailyPrice.volume.is_distinct_from(excluded.volume),
                DailyPrice.dividends.is_distinct_from(excluded.dividends),
                DailyPrice.stock_splits.is_distinct_from(excluded.stock_splits),
                DailyPrice.source.is_distinct_from(excluded.source),
            ),
        )

        statement = statement.returning(DailyPrice.asset_id)

        affected_rows += len(session.execute(statement).all())

    return affected_rows


def get_asset_count(session: Session) -> int:
    """Return the number of registered financial assets."""

    return session.execute(select(func.count()).select_from(Asset)).scalar_one()


def get_daily_price_count(session: Session) -> int:
    """Return the total number of daily market observations."""

    return session.execute(select(func.count()).select_from(DailyPrice)).scalar_one()
