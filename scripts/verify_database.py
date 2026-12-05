"""Verify QuantScope database connectivity and infrastructure."""

import sys

from sqlalchemy import text

from quantscope.core.logging import configure_logging, get_logger
from quantscope.database.connection import (
    check_database_connection,
    dispose_engine,
    get_engine,
)
from quantscope.database.session import session_scope

logger = get_logger(__name__)


def main() -> int:
    """Execute database infrastructure verification."""

    configure_logging()

    print("\n" + "=" * 70)
    print("QUANTSCOPE - DATABASE VERIFICATION")
    print("=" * 70)

    try:
        check_database_connection()

        engine = get_engine()

        print("\nConnection configuration:")
        print("-" * 70)

        print(f"Database dialect:  {engine.dialect.name}")
        print(f"Database driver:   {engine.dialect.driver}")
        print(f"Database host:     {engine.url.host}")
        print(f"Database port:     {engine.url.port}")
        print(f"Database name:     {engine.url.database}")
        print(f"Database user:     {engine.url.username}")

        with session_scope() as session:
            information = (
                session.execute(
                    text(
                        """
                    SELECT
                        current_database() AS database_name,
                        current_user AS database_user,
                        current_setting('server_version') AS server_version,
                        current_setting('TimeZone') AS timezone,
                        current_setting('server_encoding') AS encoding
                    """
                    )
                )
                .mappings()
                .one()
            )

            schemas = (
                session.execute(
                    text(
                        """
                    SELECT schema_name
                    FROM information_schema.schemata
                    WHERE schema_name NOT IN (
                        'information_schema',
                        'pg_catalog'
                    )
                    AND schema_name NOT LIKE 'pg_%'
                    ORDER BY schema_name
                    """
                    )
                )
                .scalars()
                .all()
            )

        print("\nDatabase information:")
        print("-" * 70)

        for key, value in information.items():
            label = key.replace("_", " ").title()
            print(f"{label:<24} {value}")

        print("\nAvailable database schemas:")

        for schema in schemas:
            print(f"  - {schema}")

        print("\nConnection pool:")
        print(f"  {engine.pool.status()}")

        print("\n" + "-" * 70)
        print("[OK] SQLAlchemy engine initialization")
        print("[OK] Psycopg database connectivity")
        print("[OK] PostgreSQL authentication")
        print("[OK] SQL query execution")
        print("[OK] Database session management")
        print("[OK] Transaction completion")
        print("-" * 70)

        logger.info("Database infrastructure verification completed")

        print("\nDatabase verification completed successfully.")
        print("=" * 70)

        return 0

    except Exception as exc:
        logger.error(
            "Database verification failed: %s",
            type(exc).__name__,
        )

        print("\n[FAILED] Database verification")
        print("Check database configuration, container health, and application connectivity.")

        return 1

    finally:
        dispose_engine()


if __name__ == "__main__":
    sys.exit(main())
