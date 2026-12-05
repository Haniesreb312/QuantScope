"""SQLAlchemy engine and database connectivity management."""

from functools import lru_cache

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError, SQLAlchemyError

from quantscope.core.config import get_settings
from quantscope.core.logging import get_logger
from quantscope.database.exceptions import (
    DatabaseConfigurationError,
    DatabaseConnectionError,
)

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Return the shared SQLAlchemy database engine."""

    settings = get_settings()
    database_url = settings.database_url.get_secret_value()

    if not database_url.strip():
        raise DatabaseConfigurationError("QUANTSCOPE_DATABASE_URL is not configured")

    try:
        url = make_url(database_url)
    except ArgumentError:
        raise DatabaseConfigurationError("Invalid database connection URL") from None

    if url.drivername != "postgresql+psycopg":
        raise DatabaseConfigurationError("Expected PostgreSQL with the Psycopg driver")

    engine = create_engine(
        url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
        pool_timeout=30,
        pool_recycle=1800,
        echo=False,
        hide_parameters=True,
        connect_args={
            "connect_timeout": 10,
            "application_name": "QuantScope",
        },
    )

    logger.info("Database engine initialized")

    return engine


def check_database_connection() -> bool:
    """Verify that the database accepts application queries."""

    engine = get_engine()

    try:
        with engine.connect() as connection:
            result = connection.execute(text("SELECT 1")).scalar_one()

    except SQLAlchemyError:
        raise DatabaseConnectionError("Unable to connect to the QuantScope database") from None

    if result != 1:
        raise DatabaseConnectionError("Unexpected database health check result")

    logger.info("Database connectivity check passed")

    return True


def dispose_engine() -> None:
    """Release cached database connection resources."""

    if get_engine.cache_info().currsize:
        get_engine().dispose()
        get_engine.cache_clear()

        logger.info("Database engine disposed")
