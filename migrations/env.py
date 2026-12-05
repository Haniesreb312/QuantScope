"""Alembic migration environment for QuantScope."""

from logging.config import fileConfig

from alembic import context
from sqlalchemy.engine import make_url

from quantscope.core.config import get_settings
from quantscope.database.base import Base
from quantscope.database.connection import dispose_engine, get_engine
from quantscope.database.exceptions import DatabaseConfigurationError
from quantscope.database.models import Asset, DailyPrice

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Explicitly register all database models.
REGISTERED_MODELS = (Asset, DailyPrice)

target_metadata = Base.metadata

MANAGED_SCHEMAS = {
    "market",
    "portfolio",
    "analytics",
}


def include_name(name, type_, parent_names):
    """Restrict migration inspection to QuantScope schemas."""

    if type_ == "schema":
        return name in MANAGED_SCHEMAS

    return True


def run_migrations_offline() -> None:
    """Generate migration SQL without a database connection."""

    settings = get_settings()
    database_url = settings.database_url.get_secret_value()

    if not database_url.strip():
        raise DatabaseConfigurationError("QUANTSCOPE_DATABASE_URL is not configured")

    context.configure(
        url=make_url(database_url),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        include_schemas=True,
        include_name=include_name,
        compare_type=True,
        compare_server_default=True,
        version_table="alembic_version",
        version_table_schema="public",
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Apply migrations using the QuantScope database engine."""

    engine = get_engine()

    try:
        with engine.connect() as connection:
            context.configure(
                connection=connection,
                target_metadata=target_metadata,
                include_schemas=True,
                include_name=include_name,
                compare_type=True,
                compare_server_default=True,
                version_table="alembic_version",
                version_table_schema="public",
                transaction_per_migration=True,
            )

            with context.begin_transaction():
                context.run_migrations()

    finally:
        dispose_engine()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
