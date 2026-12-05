"""Centralized application configuration for QuantScope."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_prefix="QUANTSCOPE_",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "QuantScope"
    environment: Literal["development", "testing", "production"] = "development"
    debug: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    # Market data
    market_data_provider: str = "yfinance"
    request_timeout: int = Field(default=30, gt=0)
    max_retries: int = Field(default=3, ge=0)

    # External services
    fred_api_key: SecretStr = SecretStr("")
    database_url: SecretStr = SecretStr("")

    # Financial analytics
    trading_days_per_year: int = Field(default=252, gt=0)
    default_risk_free_rate: float = Field(default=0.0, gt=-1.0)
    base_currency: str = Field(
        default="USD",
        pattern=r"^[A-Z]{3}$",
    )

    @property
    def project_root(self) -> Path:
        """Return the project root directory."""
        return PROJECT_ROOT

    @property
    def raw_data_dir(self) -> Path:
        """Return the raw financial data directory."""
        return self.project_root / "data" / "raw"

    @property
    def processed_data_dir(self) -> Path:
        """Return the processed financial data directory."""
        return self.project_root / "data" / "processed"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached application settings instance."""
    return Settings()
