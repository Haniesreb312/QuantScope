"""Generate reproducible fictitious price series only in a fresh demo database."""

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.orm import Session

from quantscope.database.connection import get_engine
from quantscope.database.repositories import upsert_assets, upsert_daily_prices


def main() -> None:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2020-01-02", "2024-12-31")
    market = rng.normal(0.0003, 0.008, len(dates))
    with Session(get_engine()) as session, session.begin():
        session.execute(text("LOCK TABLE market.assets, market.daily_prices IN EXCLUSIVE MODE"))
        for table in ("assets", "daily_prices"):
            if session.scalar(text(f"SELECT EXISTS (SELECT FROM market.{table})")):
                raise RuntimeError("Demo requires an empty database.")
        for _symbol, asset_id in sorted(upsert_assets(session).items()):
            returns = rng.uniform(0.2, 1.3) * market + rng.normal(0.00015, 0.009, len(dates))
            prices = 100 * np.exp(returns.cumsum())
            rows = []
            for date, price in zip(dates, prices, strict=True):
                value = float(price)
                rows.append(
                    dict(
                        asset_id=asset_id,
                        trading_date=date.date(),
                        open=value,
                        high=value,
                        low=value,
                        close=value,
                        adjusted_close=value,
                        volume=100000,
                        dividends=0.0,
                        stock_splits=0.0,
                        source="synthetic_demo",
                    )
                )
            upsert_daily_prices(session, rows)


if __name__ == "__main__":
    main()
