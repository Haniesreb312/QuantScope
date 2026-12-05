"""Unit tests for financial database model definitions."""

from datetime import date

from sqlalchemy import BigInteger, CheckConstraint, Date
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import configure_mappers
from sqlalchemy.schema import CreateTable

from quantscope.database.base import Base
from quantscope.database.models import Asset, DailyPrice


def test_models_are_registered():
    assert "market.assets" in Base.metadata.tables
    assert "market.daily_prices" in Base.metadata.tables


def test_asset_table_name():
    assert Asset.__table__.fullname == "market.assets"


def test_daily_price_table_name():
    assert DailyPrice.__table__.fullname == "market.daily_prices"


def test_asset_primary_key():
    columns = Asset.__table__.primary_key.columns.keys()

    assert list(columns) == ["asset_id"]


def test_daily_price_composite_primary_key():
    columns = DailyPrice.__table__.primary_key.columns.keys()

    assert list(columns) == ["asset_id", "trading_date"]


def test_unique_asset_symbol():
    assert Asset.__table__.c.symbol.unique is True


def test_daily_price_foreign_key():
    foreign_keys = list(DailyPrice.__table__.foreign_keys)

    assert len(foreign_keys) == 1
    assert foreign_keys[0].target_fullname == "market.assets.asset_id"
    assert foreign_keys[0].ondelete == "RESTRICT"


def test_trading_date_type():
    assert isinstance(
        DailyPrice.__table__.c.trading_date.type,
        Date,
    )


def test_volume_type():
    assert isinstance(
        DailyPrice.__table__.c.volume.type,
        BigInteger,
    )


def test_daily_price_index():
    indexes = {index.name: list(index.columns.keys()) for index in DailyPrice.__table__.indexes}

    assert indexes["ix_daily_prices_trading_date"] == ["trading_date"]


def test_asset_check_constraints():
    constraints = {
        constraint.name
        for constraint in Asset.__table__.constraints
        if isinstance(constraint, CheckConstraint)
    }

    assert constraints == {
        "ck_assets_symbol_not_empty",
        "ck_assets_valid_currency",
    }


def test_daily_price_check_constraints():
    constraints = {
        constraint.name
        for constraint in DailyPrice.__table__.constraints
        if isinstance(constraint, CheckConstraint)
    }

    assert len(constraints) == 12

    assert "ck_daily_prices_valid_open" in constraints
    assert "ck_daily_prices_valid_adjusted_close" in constraints
    assert "ck_daily_prices_non_negative_volume" in constraints
    assert "ck_daily_prices_high_gte_low" in constraints
    assert "ck_daily_prices_low_lte_open_close" in constraints


def test_postgresql_ddl_compilation():
    dialect = postgresql.dialect()

    asset_sql = str(CreateTable(Asset.__table__).compile(dialect=dialect))

    price_sql = str(CreateTable(DailyPrice.__table__).compile(dialect=dialect))

    assert "CREATE TABLE market.assets" in asset_sql
    assert "CREATE TABLE market.daily_prices" in price_sql
    assert "DOUBLE PRECISION" in price_sql
    assert "ON DELETE RESTRICT" in price_sql


def test_model_relationships():
    configure_mappers()

    assert Asset.daily_prices.property.back_populates == "asset"
    assert DailyPrice.asset.property.back_populates == "daily_prices"


def test_asset_representation():
    asset = Asset(
        asset_id=1,
        symbol="TEST",
    )

    assert repr(asset) == "Asset(asset_id=1, symbol='TEST')"


def test_daily_price_representation():
    price = DailyPrice(
        asset_id=1,
        trading_date=date(2024, 1, 2),
    )

    assert repr(price) == ("DailyPrice(asset_id=1, trading_date=datetime.date(2024, 1, 2))")
