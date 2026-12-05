"""SQLAlchemy models for financial market data."""

from datetime import date, datetime

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Date,
    DateTime,
    Double,
    ForeignKey,
    Identity,
    Index,
    Integer,
    String,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from quantscope.database.base import Base


class Asset(Base):
    """Financial instrument metadata."""

    __tablename__ = "assets"

    __table_args__ = (
        CheckConstraint(
            "length(trim(symbol)) > 0",
            name="symbol_not_empty",
        ),
        CheckConstraint(
            "currency ~ '^[A-Z]{3}$'",
            name="valid_currency",
        ),
        {"schema": "market"},
    )

    asset_id: Mapped[int] = mapped_column(
        Integer,
        Identity(),
        primary_key=True,
    )

    symbol: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        unique=True,
    )

    name: Mapped[str] = mapped_column(
        String(200),
        nullable=False,
    )

    asset_type: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )

    sector: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    currency: Mapped[str] = mapped_column(
        String(3),
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    daily_prices: Mapped[list["DailyPrice"]] = relationship(
        back_populates="asset",
        passive_deletes="all",
    )

    def __repr__(self) -> str:
        return f"Asset(asset_id={self.asset_id!r}, symbol={self.symbol!r})"


class DailyPrice(Base):
    """Daily financial market observation."""

    __tablename__ = "daily_prices"

    __table_args__ = (
        CheckConstraint(
            "open > 0 AND open < 'Infinity'::double precision",
            name="valid_open",
        ),
        CheckConstraint(
            "high > 0 AND high < 'Infinity'::double precision",
            name="valid_high",
        ),
        CheckConstraint(
            "low > 0 AND low < 'Infinity'::double precision",
            name="valid_low",
        ),
        CheckConstraint(
            "close > 0 AND close < 'Infinity'::double precision",
            name="valid_close",
        ),
        CheckConstraint(
            "adjusted_close > 0 AND adjusted_close < 'Infinity'::double precision",
            name="valid_adjusted_close",
        ),
        CheckConstraint(
            "volume >= 0",
            name="non_negative_volume",
        ),
        CheckConstraint(
            "dividends >= 0 AND dividends < 'Infinity'::double precision",
            name="valid_dividends",
        ),
        CheckConstraint(
            "stock_splits >= 0 AND stock_splits < 'Infinity'::double precision",
            name="valid_stock_splits",
        ),
        CheckConstraint(
            "high >= low",
            name="high_gte_low",
        ),
        CheckConstraint(
            "high >= open AND high >= close",
            name="high_gte_open_close",
        ),
        CheckConstraint(
            "low <= open AND low <= close",
            name="low_lte_open_close",
        ),
        CheckConstraint(
            "length(trim(source)) > 0",
            name="source_not_empty",
        ),
        Index(
            "ix_daily_prices_trading_date",
            "trading_date",
        ),
        {"schema": "market"},
    )

    asset_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey(
            "market.assets.asset_id",
            ondelete="RESTRICT",
        ),
        primary_key=True,
    )

    trading_date: Mapped[date] = mapped_column(
        Date,
        primary_key=True,
    )

    open: Mapped[float] = mapped_column(
        Double,
        nullable=False,
    )

    high: Mapped[float] = mapped_column(
        Double,
        nullable=False,
    )

    low: Mapped[float] = mapped_column(
        Double,
        nullable=False,
    )

    close: Mapped[float] = mapped_column(
        Double,
        nullable=False,
    )

    adjusted_close: Mapped[float] = mapped_column(
        Double,
        nullable=False,
    )

    volume: Mapped[int] = mapped_column(
        BigInteger,
        nullable=False,
    )

    dividends: Mapped[float] = mapped_column(
        Double,
        nullable=False,
        server_default="0",
    )

    stock_splits: Mapped[float] = mapped_column(
        Double,
        nullable=False,
        server_default="0",
    )

    source: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )

    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    asset: Mapped["Asset"] = relationship(
        back_populates="daily_prices",
    )

    def __repr__(self) -> str:
        return f"DailyPrice(asset_id={self.asset_id!r}, trading_date={self.trading_date!r})"
