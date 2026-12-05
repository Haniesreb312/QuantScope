"""Local Parquet persistence for financial market data."""

from datetime import date
from pathlib import Path
from uuid import uuid4

import pandas as pd

from quantscope.core.config import get_settings
from quantscope.core.logging import get_logger
from quantscope.ingestion.exceptions import StorageError
from quantscope.ingestion.universe import get_asset
from quantscope.validation.market_data import validate_market_data

logger = get_logger(__name__)


def save_market_data(
    data: pd.DataFrame,
    symbol: str,
    start: date,
    end: date,
) -> Path:
    """Validate and atomically persist normalized market data."""

    asset = get_asset(symbol)

    validate_market_data(data)

    if not data["symbol"].eq(asset.symbol).all():
        raise StorageError("Dataset contains unexpected symbols")

    if ((data["date"] < pd.Timestamp(start)) | (data["date"] >= pd.Timestamp(end))).any():
        raise StorageError("Dataset contains unexpected trading dates")

    directory = get_settings().processed_data_dir / "market" / "daily" / asset.symbol

    destination = directory / (f"{start.isoformat()}_{end.isoformat()}.parquet")

    temporary_path = directory / f".{uuid4().hex}.tmp"

    try:
        directory.mkdir(parents=True, exist_ok=True)

        data.to_parquet(
            temporary_path,
            engine="pyarrow",
            compression="snappy",
            index=False,
        )

        temporary_path.replace(destination)

    except Exception as exc:
        temporary_path.unlink(missing_ok=True)

        raise StorageError(f"Failed to save {asset.symbol}: {exc}") from exc

    logger.info(
        "Saved %s records to %s",
        len(data),
        destination.name,
    )

    return destination


def load_market_data(path: Path) -> pd.DataFrame:
    """Load and validate a stored financial dataset."""

    try:
        data = pd.read_parquet(path, engine="pyarrow")

    except Exception as exc:
        raise StorageError(f"Failed to load {path}: {exc}") from exc

    validate_market_data(data)

    return data
