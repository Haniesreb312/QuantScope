"""Verify the QuantScope development environment."""

import sys
from importlib.metadata import version

from quantscope import __version__
from quantscope.core.config import get_settings
from quantscope.core.logging import configure_logging, get_logger


def main() -> None:
    """Display application and dependency information."""

    configure_logging()
    logger = get_logger(__name__)
    settings = get_settings()

    logger.info("Starting QuantScope environment verification")

    print("\n" + "=" * 60)
    print("QUANTSCOPE - ENVIRONMENT VERIFICATION")
    print("=" * 60)

    print(f"\nApplication:       {settings.app_name}")
    print(f"Version:           {__version__}")
    print(f"Environment:       {settings.environment}")
    print(f"Python:            {sys.version.split()[0]}")
    print(f"Project root:      {settings.project_root}")
    print(f"Market provider:   {settings.market_data_provider}")
    print(f"Base currency:     {settings.base_currency}")
    print(f"Trading days:      {settings.trading_days_per_year}")
    print(f"Risk-free rate:    {settings.default_risk_free_rate:.2%}")

    dependencies = [
        "numpy",
        "pandas",
        "pyarrow",
        "scipy",
        "statsmodels",
        "requests",
        "httpx",
        "pydantic",
        "pydantic-settings",
        "tenacity",
        "yfinance",
        "pytest",
        "ruff",
        "mypy",
    ]

    print("\nInstalled dependencies:")
    print("-" * 60)

    for dependency in dependencies:
        print(f"{dependency:<25} {version(dependency)}")

    print("-" * 60)

    assert settings.raw_data_dir.is_dir(), "Raw data directory missing"
    assert settings.processed_data_dir.is_dir(), "Processed data directory missing"

    print("\nRaw data directory:        OK")
    print("Processed data directory:  OK")
    print("\nEnvironment verification completed successfully.")
    print("=" * 60)

    logger.info("All environment checks passed")


if __name__ == "__main__":
    main()
