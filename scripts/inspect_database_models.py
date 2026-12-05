"""Inspect SQLAlchemy model definitions without creating tables."""

from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import configure_mappers
from sqlalchemy.schema import CreateIndex, CreateTable

from quantscope.database.models import Asset, DailyPrice


def main() -> int:
    """Display database model metadata and generated PostgreSQL DDL."""

    configure_mappers()

    print("\n" + "=" * 70)
    print("QUANTSCOPE - DATABASE MODEL INSPECTION")
    print("=" * 70)

    models = (Asset, DailyPrice)
    dialect = postgresql.dialect()

    for model in models:
        table = model.__table__

        print(f"\nTable: {table.fullname}")
        print("-" * 70)

        print("\nColumns:")

        for column in table.columns:
            print(f"  {column.name:<22}{str(column.type):<22}nullable={column.nullable}")

        print("\nPrimary key:")

        for column in table.primary_key.columns:
            print(f"  - {column.name}")

        print("\nForeign keys:")

        for foreign_key in table.foreign_keys:
            print(f"  {foreign_key.parent.name} -> {foreign_key.target_fullname}")

        print("\nConstraints:")

        for constraint in sorted(
            table.constraints,
            key=lambda item: str(item.name),
        ):
            print(f"  - {constraint.name}")

        print("\nIndexes:")

        for index in sorted(
            table.indexes,
            key=lambda item: str(item.name),
        ):
            print(f"  - {index.name}")

        print("\nGenerated PostgreSQL DDL:")

        print(
            CreateTable(table).compile(
                dialect=dialect,
            )
        )

        for index in table.indexes:
            print(
                CreateIndex(index).compile(
                    dialect=dialect,
                )
            )

    print("\n" + "=" * 70)
    print(f"Models inspected: {len(models)}")
    print("[OK] SQLAlchemy model configuration")
    print("[OK] PostgreSQL DDL compilation")
    print("No database tables were created.")
    print("=" * 70)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
