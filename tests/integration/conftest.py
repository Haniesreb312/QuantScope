"""Isolated PostgreSQL fixtures for database integration tests."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from quantscope.core.config import get_settings
from quantscope.database.connection import (
    dispose_engine,
    get_engine,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def integration_database_url():
    """Require an explicitly configured, isolated test database."""

    database_url = os.environ.get("QUANTSCOPE_TEST_DATABASE_URL")

    if not database_url:
        pytest.skip("QUANTSCOPE_TEST_DATABASE_URL is not configured")

    url = make_url(database_url)

    if (
        url.drivername != "postgresql+psycopg"
        or url.database != "quantscope_test"
        or url.username != "quantscope_test_user"
        or url.host not in {"localhost", "127.0.0.1"}
        or url.port != 5435
        or url.query
    ):
        pytest.fail(
            "Unsafe integration database configuration. Refusing to execute database tests."
        )

    return database_url


@pytest.fixture(scope="session")
def migrated_test_database(integration_database_url):
    """Apply version-controlled migrations to the test database."""

    engine = create_engine(
        integration_database_url,
        hide_parameters=True,
    )

    try:
        with engine.connect() as connection:
            identity = connection.execute(text("SELECT current_database(), current_user")).one()

            assert tuple(identity) == (
                "quantscope_test",
                "quantscope_test_user",
            )

    finally:
        engine.dispose()

    environment = os.environ.copy()

    environment["QUANTSCOPE_DATABASE_URL"] = integration_database_url

    subprocess.run(
        [
            sys.executable,
            "-m",
            "alembic",
            "upgrade",
            "head",
        ],
        cwd=PROJECT_ROOT,
        env=environment,
        check=True,
    )

    return integration_database_url


@pytest.fixture
def database_engine(migrated_test_database, monkeypatch):
    """Provide a clean test database for each test."""

    dispose_engine()
    get_settings.cache_clear()

    monkeypatch.setenv(
        "QUANTSCOPE_DATABASE_URL",
        migrated_test_database,
    )

    try:
        engine = get_engine()

        with engine.begin() as connection:
            identity = connection.execute(text("SELECT current_database(), current_user")).one()

            assert tuple(identity) == (
                "quantscope_test",
                "quantscope_test_user",
            )

            connection.execute(
                text("TRUNCATE TABLE market.daily_prices, market.assets RESTART IDENTITY")
            )

        yield engine

        with engine.begin() as connection:
            connection.execute(
                text("TRUNCATE TABLE market.daily_prices, market.assets RESTART IDENTITY")
            )

    finally:
        dispose_engine()
        get_settings.cache_clear()
