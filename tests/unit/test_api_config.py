"""Tests for QuantScope HTTP API settings."""

import pytest
from pydantic import ValidationError

from quantscope.api.config import APISettings, get_api_settings


def test_default_configuration():
    settings = APISettings(_env_file=None)

    assert settings.title == "QuantScope API"
    assert settings.version == "0.1.0"
    assert settings.docs_enabled is True

    assert settings.max_assets == 15
    assert settings.max_history_days == 3660
    assert settings.max_simulation_paths == 10_000
    assert settings.max_simulation_horizon == 252


def test_default_cors_origins():
    settings = APISettings(_env_file=None)

    assert settings.cors_origins == [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]


def test_explicit_cors_origins():
    settings = APISettings(
        _env_file=None,
        cors_origins=[
            "https://example.com",
            "http://localhost:3000",
        ],
    )

    assert settings.cors_origins == [
        "https://example.com",
        "http://localhost:3000",
    ]


def test_cors_normalization():
    settings = APISettings(
        _env_file=None,
        cors_origins=[
            " https://example.com/ ",
            "https://example.com",
            "http://localhost:5173/",
        ],
    )

    assert settings.cors_origins == [
        "https://example.com",
        "http://localhost:5173",
    ]


def test_empty_cors_configuration():
    settings = APISettings(
        _env_file=None,
        cors_origins=[],
    )

    assert settings.cors_origins == []


@pytest.mark.parametrize(
    "origin",
    [
        "*",
        "",
        "localhost:5173",
        "ftp://example.com",
        "https://",
        "https://*.example.com",
        "https://example.com/path",
        "https://example.com?query=1",
        "https://example.com#fragment",
        "https://user@example.com",
        "https://user:password@example.com",
        "https://example.com:invalid",
        "https://example.com:99999",
    ],
)
def test_invalid_cors_origins(origin):
    with pytest.raises(ValidationError):
        APISettings(
            _env_file=None,
            cors_origins=[origin],
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_assets", 0),
        ("max_assets", 101),
        ("max_history_days", 29),
        ("max_history_days", 20_001),
        ("max_simulation_paths", 99),
        ("max_simulation_paths", 100_001),
        ("max_simulation_horizon", 0),
        ("max_simulation_horizon", 2521),
    ],
)
def test_invalid_workload_limits(field, value):
    with pytest.raises(ValidationError):
        APISettings(
            _env_file=None,
            **{field: value},
        )


def test_custom_workload_limits():
    settings = APISettings(
        _env_file=None,
        max_assets=5,
        max_history_days=1825,
        max_simulation_paths=5000,
        max_simulation_horizon=126,
    )

    assert settings.max_assets == 5
    assert settings.max_history_days == 1825
    assert settings.max_simulation_paths == 5000
    assert settings.max_simulation_horizon == 126


def test_environment_configuration(monkeypatch):
    monkeypatch.setenv(
        "QUANTSCOPE_API_MAX_ASSETS",
        "8",
    )

    monkeypatch.setenv(
        "QUANTSCOPE_API_DOCS_ENABLED",
        "false",
    )

    settings = APISettings(_env_file=None)

    assert settings.max_assets == 8
    assert settings.docs_enabled is False


def test_environment_cors_configuration(monkeypatch):
    monkeypatch.setenv(
        "QUANTSCOPE_API_CORS_ORIGINS",
        '["https://example.com"]',
    )

    settings = APISettings(_env_file=None)

    assert settings.cors_origins == ["https://example.com"]


def test_settings_are_cached():
    get_api_settings.cache_clear()

    try:
        first = get_api_settings()
        second = get_api_settings()

        assert first is second

    finally:
        get_api_settings.cache_clear()


def test_settings_cache_refresh(monkeypatch):
    get_api_settings.cache_clear()

    try:
        monkeypatch.setenv(
            "QUANTSCOPE_API_MAX_ASSETS",
            "5",
        )

        first = get_api_settings()

        monkeypatch.setenv(
            "QUANTSCOPE_API_MAX_ASSETS",
            "10",
        )

        assert get_api_settings() is first
        assert first.max_assets == 5

        get_api_settings.cache_clear()

        second = get_api_settings()

        assert second.max_assets == 10
        assert second is not first

    finally:
        get_api_settings.cache_clear()
