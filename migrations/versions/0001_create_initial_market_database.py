"""Create initial market database.

Revision ID: 0001
Revises:
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create QuantScope schemas and market tables."""

    op.execute(sa.schema.CreateSchema("market"))
    op.execute(sa.schema.CreateSchema("portfolio"))
    op.execute(sa.schema.CreateSchema("analytics"))

    op.create_table(
        "assets",
        sa.Column(
            "asset_id",
            sa.Integer(),
            sa.Identity(),
            nullable=False,
        ),
        sa.Column(
            "symbol",
            sa.String(length=20),
            nullable=False,
        ),
        sa.Column(
            "name",
            sa.String(length=200),
            nullable=False,
        ),
        sa.Column(
            "asset_type",
            sa.String(length=50),
            nullable=False,
        ),
        sa.Column(
            "sector",
            sa.String(length=100),
            nullable=False,
        ),
        sa.Column(
            "currency",
            sa.String(length=3),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "length(trim(symbol)) > 0",
            name=op.f("ck_assets_symbol_not_empty"),
        ),
        sa.CheckConstraint(
            "currency ~ '^[A-Z]{3}$'",
            name=op.f("ck_assets_valid_currency"),
        ),
        sa.PrimaryKeyConstraint(
            "asset_id",
            name=op.f("pk_assets"),
        ),
        sa.UniqueConstraint(
            "symbol",
            name=op.f("uq_assets_symbol"),
        ),
        schema="market",
    )

    op.create_table(
        "daily_prices",
        sa.Column(
            "asset_id",
            sa.Integer(),
            nullable=False,
        ),
        sa.Column(
            "trading_date",
            sa.Date(),
            nullable=False,
        ),
        sa.Column(
            "open",
            sa.Double(),
            nullable=False,
        ),
        sa.Column(
            "high",
            sa.Double(),
            nullable=False,
        ),
        sa.Column(
            "low",
            sa.Double(),
            nullable=False,
        ),
        sa.Column(
            "close",
            sa.Double(),
            nullable=False,
        ),
        sa.Column(
            "adjusted_close",
            sa.Double(),
            nullable=False,
        ),
        sa.Column(
            "volume",
            sa.BigInteger(),
            nullable=False,
        ),
        sa.Column(
            "dividends",
            sa.Double(),
            server_default="0",
            nullable=False,
        ),
        sa.Column(
            "stock_splits",
            sa.Double(),
            server_default="0",
            nullable=False,
        ),
        sa.Column(
            "source",
            sa.String(length=50),
            nullable=False,
        ),
        sa.Column(
            "ingested_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "open > 0 AND open < 'Infinity'::double precision",
            name=op.f("ck_daily_prices_valid_open"),
        ),
        sa.CheckConstraint(
            "high > 0 AND high < 'Infinity'::double precision",
            name=op.f("ck_daily_prices_valid_high"),
        ),
        sa.CheckConstraint(
            "low > 0 AND low < 'Infinity'::double precision",
            name=op.f("ck_daily_prices_valid_low"),
        ),
        sa.CheckConstraint(
            "close > 0 AND close < 'Infinity'::double precision",
            name=op.f("ck_daily_prices_valid_close"),
        ),
        sa.CheckConstraint(
            "adjusted_close > 0 AND adjusted_close < 'Infinity'::double precision",
            name=op.f("ck_daily_prices_valid_adjusted_close"),
        ),
        sa.CheckConstraint(
            "volume >= 0",
            name=op.f("ck_daily_prices_non_negative_volume"),
        ),
        sa.CheckConstraint(
            "dividends >= 0 AND dividends < 'Infinity'::double precision",
            name=op.f("ck_daily_prices_valid_dividends"),
        ),
        sa.CheckConstraint(
            "stock_splits >= 0 AND stock_splits < 'Infinity'::double precision",
            name=op.f("ck_daily_prices_valid_stock_splits"),
        ),
        sa.CheckConstraint(
            "high >= low",
            name=op.f("ck_daily_prices_high_gte_low"),
        ),
        sa.CheckConstraint(
            "high >= open AND high >= close",
            name=op.f("ck_daily_prices_high_gte_open_close"),
        ),
        sa.CheckConstraint(
            "low <= open AND low <= close",
            name=op.f("ck_daily_prices_low_lte_open_close"),
        ),
        sa.CheckConstraint(
            "length(trim(source)) > 0",
            name=op.f("ck_daily_prices_source_not_empty"),
        ),
        sa.ForeignKeyConstraint(
            ["asset_id"],
            ["market.assets.asset_id"],
            name=op.f("fk_daily_prices_asset_id_assets"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint(
            "asset_id",
            "trading_date",
            name=op.f("pk_daily_prices"),
        ),
        schema="market",
    )

    op.create_index(
        "ix_daily_prices_trading_date",
        "daily_prices",
        ["trading_date"],
        unique=False,
        schema="market",
    )


def downgrade() -> None:
    """Remove initial QuantScope market tables and schemas."""

    op.drop_index(
        "ix_daily_prices_trading_date",
        table_name="daily_prices",
        schema="market",
    )

    op.drop_table(
        "daily_prices",
        schema="market",
    )

    op.drop_table(
        "assets",
        schema="market",
    )

    op.execute(sa.schema.DropSchema("analytics"))
    op.execute(sa.schema.DropSchema("portfolio"))
    op.execute(sa.schema.DropSchema("market"))
