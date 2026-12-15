"""HTTP API configuration for QuantScope."""

from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from quantscope.core.config import PROJECT_ROOT


class APISettings(BaseSettings):
    """Configuration specific to the HTTP application."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_prefix="QUANTSCOPE_API_",
        case_sensitive=False,
        extra="ignore",
    )

    title: str = "QuantScope API"
    version: str = "0.1.0"

    description: str = (
        "Quantitative financial analytics, portfolio intelligence, "
        "simulation, backtesting and volatility forecasting."
    )

    docs_enabled: bool = True

    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ]
    )

    max_assets: int = Field(
        default=15,
        ge=1,
        le=100,
    )

    max_history_days: int = Field(
        default=3660,
        ge=30,
        le=20_000,
    )

    max_simulation_paths: int = Field(
        default=10_000,
        ge=100,
        le=100_000,
    )

    max_simulation_horizon: int = Field(
        default=252,
        ge=1,
        le=2520,
    )

    max_concurrent_calculations: int = Field(
        default=1,
        ge=1,
        le=8,
    )

    @field_validator("cors_origins")
    @classmethod
    def validate_cors_origins(
        cls,
        values: list[str],
    ) -> list[str]:
        """Require explicit HTTP origins without wildcard access."""
        from urllib.parse import urlsplit

        normalized = []

        for value in values:
            origin = value.strip().rstrip("/")

            parsed = urlsplit(origin)

            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.username is not None
                or parsed.password is not None
                or parsed.path
                or parsed.query
                or parsed.fragment
                or "*" in origin
            ):
                raise ValueError("CORS origins must be explicit HTTP or HTTPS origins.")

            # Accessing port also validates malformed port numbers.
            _ = parsed.port

            if origin not in normalized:
                normalized.append(origin)

        return normalized


@lru_cache(maxsize=1)
def get_api_settings() -> APISettings:
    """Return cached HTTP API configuration."""
    return APISettings()
