"""Application-facing market data retrieval."""

from sqlalchemy import func, select

from quantscope.api.schemas.market import AssetResponse
from quantscope.database.models import Asset, DailyPrice
from quantscope.database.session import session_scope


def list_assets(
    symbol: str | None = None,
) -> list[AssetResponse]:
    """Retrieve financial metadata and historical data coverage."""
    statement = (
        select(
            Asset.symbol,
            Asset.name,
            Asset.asset_type,
            Asset.sector,
            Asset.currency,
            func.count(DailyPrice.trading_date).label("observation_count"),
            func.min(DailyPrice.trading_date).label("first_date"),
            func.max(DailyPrice.trading_date).label("last_date"),
        )
        .select_from(Asset)
        .outerjoin(
            DailyPrice,
            Asset.asset_id == DailyPrice.asset_id,
        )
        .group_by(
            Asset.asset_id,
            Asset.symbol,
            Asset.name,
            Asset.asset_type,
            Asset.sector,
            Asset.currency,
        )
        .order_by(Asset.symbol)
    )

    if symbol is not None:
        statement = statement.where(Asset.symbol == symbol)

    with session_scope() as session:
        rows = session.execute(statement).mappings().all()

        return [AssetResponse.model_validate(dict(row)) for row in rows]
