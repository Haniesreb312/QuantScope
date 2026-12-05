"""Integration tests against an isolated PostgreSQL database."""

from datetime import date

import pytest
from sqlalchemy import insert, select, text
from sqlalchemy.exc import IntegrityError

from quantscope.database.models import Asset, DailyPrice
from quantscope.database.repositories import (
    get_asset_count,
    get_daily_price_count,
    upsert_assets,
    upsert_daily_prices,
)
from quantscope.database.session import session_scope


@pytest.fixture
def registered_assets(database_engine):
    """Register supported assets in the test database."""

    with session_scope() as session:
        return upsert_assets(session)


@pytest.fixture
def price_record(registered_assets):
    """Create one valid synthetic financial observation."""

    return {
        "asset_id": registered_assets["AAPL"],
        "trading_date": date(2024, 1, 2),
        "open": 100.0,
        "high": 105.0,
        "low": 98.0,
        "close": 103.0,
        "adjusted_close": 102.5,
        "volume": 1000000,
        "dividends": 0.0,
        "stock_splits": 0.0,
        "source": "synthetic",
    }


def test_database_identity(database_engine):
    with session_scope() as session:
        result = session.execute(text("SELECT current_database()")).scalar_one()

        assert result == "quantscope_test"


def test_migration_revision(database_engine):
    with session_scope() as session:
        revision = session.execute(
            text("SELECT version_num FROM public.alembic_version")
        ).scalar_one()

        assert revision == "0001"


def test_required_schemas_exist(database_engine):
    with session_scope() as session:
        schemas = set(
            session.execute(text("SELECT schema_name FROM information_schema.schemata")).scalars()
        )

        assert {
            "market",
            "portfolio",
            "analytics",
        }.issubset(schemas)


def test_empty_database(database_engine):
    with session_scope() as session:
        assert get_asset_count(session) == 0
        assert get_daily_price_count(session) == 0


def test_asset_registration(database_engine):
    with session_scope() as session:
        assets = upsert_assets(session)

        assert len(assets) == 15
        assert get_asset_count(session) == 15

        assert "AAPL" in assets
        assert "SPY" in assets


def test_asset_registration_is_idempotent(database_engine):
    with session_scope() as session:
        first = upsert_assets(session)

    with session_scope() as session:
        second = upsert_assets(session)

        assert first == second
        assert get_asset_count(session) == 15


def test_asset_metadata_update(registered_assets):
    asset_id = registered_assets["AAPL"]

    with session_scope() as session:
        asset = session.get(Asset, asset_id)
        original_name = asset.name
        asset.name = "Modified synthetic name"

    with session_scope() as session:
        upsert_assets(session)

    with session_scope() as session:
        asset = session.get(Asset, asset_id)

        assert asset.name == original_name


def test_insert_daily_observation(price_record):
    with session_scope() as session:
        affected = upsert_daily_prices(
            session,
            [price_record],
        )

        assert affected == 1

    with session_scope() as session:
        assert get_daily_price_count(session) == 1

        price = session.get(
            DailyPrice,
            (
                price_record["asset_id"],
                price_record["trading_date"],
            ),
        )

        assert price.close == 103.0
        assert price.adjusted_close == 102.5
        assert price.volume == 1000000


def test_identical_observation_is_skipped(price_record):
    with session_scope() as session:
        assert upsert_daily_prices(session, [price_record]) == 1

    with session_scope() as session:
        assert upsert_daily_prices(session, [price_record]) == 0

        assert get_daily_price_count(session) == 1


def test_revised_observation_is_updated(price_record):
    with session_scope() as session:
        upsert_daily_prices(
            session,
            [price_record],
        )

    revised = {
        **price_record,
        "close": 104.0,
        "adjusted_close": 103.5,
        "volume": 1500000,
    }

    with session_scope() as session:
        assert upsert_daily_prices(session, [revised]) == 1

    with session_scope() as session:
        price = session.get(
            DailyPrice,
            (
                price_record["asset_id"],
                price_record["trading_date"],
            ),
        )

        assert price.close == 104.0
        assert price.adjusted_close == 103.5
        assert price.volume == 1500000
        assert get_daily_price_count(session) == 1


def test_unchanged_ingestion_timestamp(price_record):
    with session_scope() as session:
        upsert_daily_prices(
            session,
            [price_record],
        )

        first_timestamp = session.execute(select(DailyPrice.ingested_at)).scalar_one()

    with session_scope() as session:
        assert upsert_daily_prices(session, [price_record]) == 0

        second_timestamp = session.execute(select(DailyPrice.ingested_at)).scalar_one()

    assert first_timestamp == second_timestamp


def test_duplicate_primary_key_rejected(price_record):
    with session_scope() as session:
        session.execute(insert(DailyPrice).values(price_record))

    with pytest.raises(IntegrityError), session_scope() as session:
        session.execute(insert(DailyPrice).values(price_record))

    with session_scope() as session:
        assert get_daily_price_count(session) == 1


def test_invalid_foreign_key_rejected(price_record):
    invalid_record = {
        **price_record,
        "asset_id": 999999,
    }

    with pytest.raises(IntegrityError) as error, session_scope() as session:
        session.execute(insert(DailyPrice).values(invalid_record))

    assert error.value.orig.sqlstate == "23503"


@pytest.mark.parametrize(
    ("column", "value", "constraints"),
    [
        ("open", 0.0, ("valid_open", "low_lte_open_close")),
        ("close", -1.0, ("valid_close", "low_lte_open_close")),
        ("adjusted_close", 0.0, ("valid_adjusted_close",)),
        ("high", 97.0, ("high_gte_low", "high_gte_open_close")),
        ("volume", -100, ("non_negative_volume",)),
        ("dividends", -0.5, ("valid_dividends",)),
        ("stock_splits", -2.0, ("valid_stock_splits",)),
        ("source", "", ("source_not_empty",)),
        ("adjusted_close", float("nan"), ("valid_adjusted_close",)),
        ("adjusted_close", float("inf"), ("valid_adjusted_close",)),
        ("adjusted_close", float("-inf"), ("valid_adjusted_close",)),
    ],
)
def test_invalid_observations_rejected(
    price_record,
    column,
    value,
    constraints,
):
    invalid_record = {
        **price_record,
        column: value,
    }

    with pytest.raises(IntegrityError) as error, session_scope() as session:
        session.execute(insert(DailyPrice).values(invalid_record))

    assert error.value.orig.sqlstate == "23514"

    expected_constraints = {f"ck_daily_prices_{constraint}" for constraint in constraints}

    actual_constraint = error.value.orig.diag.constraint_name

    assert actual_constraint in expected_constraints, (
        f"Unexpected constraint violation: {actual_constraint}. "
        f"Expected one of: {expected_constraints}"
    )

    with session_scope() as session:
        assert get_daily_price_count(session) == 0


def test_transaction_rollback(price_record):
    with pytest.raises(RuntimeError, match="Forced failure"), session_scope() as session:
        upsert_daily_prices(
            session,
            [price_record],
        )

        assert get_daily_price_count(session) == 1

        raise RuntimeError("Forced failure")

    with session_scope() as session:
        assert get_daily_price_count(session) == 0


def test_failed_batch_rolls_back_previous_insert(price_record):
    invalid_record = {
        **price_record,
        "trading_date": date(2024, 1, 3),
        "volume": -1,
    }

    with pytest.raises(IntegrityError), session_scope() as session:
        upsert_daily_prices(
            session,
            [price_record, invalid_record],
            batch_size=1,
        )

    with session_scope() as session:
        assert get_daily_price_count(session) == 0


def test_referenced_asset_cannot_be_deleted(price_record):
    with session_scope() as session:
        upsert_daily_prices(
            session,
            [price_record],
        )

    with pytest.raises(IntegrityError) as error, session_scope() as session:
        asset = session.get(
            Asset,
            price_record["asset_id"],
        )

        session.delete(asset)

    assert error.value.orig.sqlstate == "23503"


def test_duplicate_asset_symbol_rejected(registered_assets):
    with pytest.raises(IntegrityError) as error, session_scope() as session:
        session.execute(
            insert(Asset).values(
                symbol="AAPL",
                name="Duplicate asset",
                asset_type="equity",
                sector="Technology",
                currency="USD",
            )
        )

    assert error.value.orig.sqlstate == "23505"
