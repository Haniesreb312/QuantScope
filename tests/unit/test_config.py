"""Tests for centralized application configuration."""

import pytest
from pydantic import ValidationError

from quantscope.core.config import Settings


def test_default_settings():
    settings = Settings(_env_file=None)

    assert settings.app_name == "QuantScope"
    assert settings.trading_days_per_year == 252
    assert settings.base_currency == "USD"
    assert settings.request_timeout == 30


def test_custom_settings():
    settings = Settings(
        _env_file=None,
        environment="testing",
        trading_days_per_year=250,
        base_currency="EUR",
        request_timeout=60,
    )

    assert settings.environment == "testing"
    assert settings.trading_days_per_year == 250
    assert settings.base_currency == "EUR"
    assert settings.request_timeout == 60


def test_invalid_timeout():
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            request_timeout=0,
        )


def test_invalid_trading_days():
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            trading_days_per_year=-1,
        )


def test_invalid_currency():
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            base_currency="INVALID",
        )


def test_invalid_environment():
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            environment="unknown",
        )


def test_secret_is_not_exposed():
    settings = Settings(
        _env_file=None,
        fred_api_key="test-secret-key",
    )

    assert "test-secret-key" not in repr(settings)

    assert settings.fred_api_key.get_secret_value() == "test-secret-key"


def test_project_directory_properties():
    settings = Settings(_env_file=None)

    assert settings.project_root.is_dir()

    assert settings.raw_data_dir == (settings.project_root / "data" / "raw")

    assert settings.processed_data_dir == (settings.project_root / "data" / "processed")


def test_cached_settings():
    from quantscope.core.config import get_settings

    first = get_settings()
    second = get_settings()

    assert first is second
