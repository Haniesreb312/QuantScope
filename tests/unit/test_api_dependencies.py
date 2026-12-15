"""Tests for shared financial API validation."""

from datetime import date, datetime, timedelta

import pytest

from quantscope.api.config import APISettings
from quantscope.api.dependencies import (
    validate_history_range,
    validate_market_request,
    validate_market_symbols,
    validate_symbol,
)
from quantscope.api.errors import APIError


@pytest.fixture
def settings():
    return APISettings(_env_file=None)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("SPY", "SPY"),
        ("spy", "SPY"),
        (" spy ", "SPY"),
        ("aapl", "AAPL"),
        ("BRK.B", "BRK.B"),
        ("BRK-B", "BRK-B"),
        ("EURUSD=X", "EURUSD=X"),
        ("A1", "A1"),
        ("A" * 20, "A" * 20),
    ],
)
def test_valid_symbols(value, expected):
    assert validate_symbol(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "",
        " ",
        "A B",
        "A/B",
        "../SPY",
        "SPY;",
        "SPY*",
        "SPY?",
        "SPY\nAAPL",
        "A" * 21,
        "-SPY",
        None,
        123,
        True,
        ["SPY"],
    ],
)
def test_invalid_symbols(value):
    with pytest.raises(APIError) as error:
        validate_symbol(value)

    assert error.value.status_code == 422
    assert error.value.code == "validation_error"


def test_market_symbols_preserve_order(settings):
    result = validate_market_symbols(
        ["spy", "AAPL", "MSFT"],
        settings,
    )

    assert result == [
        "SPY",
        "AAPL",
        "MSFT",
    ]


def test_market_symbols_remove_duplicates(settings):
    result = validate_market_symbols(
        ["spy", "SPY", "aapl", "AAPL"],
        settings,
    )

    assert result == ["SPY", "AAPL"]


def test_empty_market_symbols(settings):
    with pytest.raises(APIError) as error:
        validate_market_symbols([], settings)

    assert error.value.code == "validation_error"


def test_maximum_asset_limit(settings):
    symbols = [f"A{index}" for index in range(settings.max_assets)]

    assert (
        validate_market_symbols(
            symbols,
            settings,
        )
        == symbols
    )


def test_excessive_asset_count(settings):
    symbols = [f"A{index}" for index in range(settings.max_assets + 1)]

    with pytest.raises(APIError) as error:
        validate_market_symbols(symbols, settings)

    assert error.value.code == "workload_limit_exceeded"


def test_duplicate_assets_count_toward_request_limit(settings):
    symbols = ["SPY"] * (settings.max_assets + 1)

    with pytest.raises(APIError) as error:
        validate_market_symbols(symbols, settings)

    assert error.value.code == "workload_limit_exceeded"


def test_custom_asset_limit():
    settings = APISettings(
        _env_file=None,
        max_assets=2,
    )

    with pytest.raises(APIError):
        validate_market_symbols(
            ["SPY", "AAPL", "MSFT"],
            settings,
        )


def test_valid_historical_range(settings):
    validate_history_range(
        date(2020, 1, 1),
        date(2025, 1, 1),
        settings,
    )


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (
            date(2025, 1, 1),
            date(2020, 1, 1),
        ),
        (
            date(2024, 1, 1),
            date(2024, 1, 1),
        ),
        (
            "2024-01-01",
            date(2025, 1, 1),
        ),
        (
            datetime(2024, 1, 1),
            date(2025, 1, 1),
        ),
        (
            None,
            date(2025, 1, 1),
        ),
        (
            date(2024, 1, 1),
            None,
        ),
    ],
)
def test_invalid_historical_range(start, end, settings):
    with pytest.raises(APIError) as error:
        validate_history_range(
            start,
            end,
            settings,
        )

    assert error.value.status_code == 422
    assert error.value.code == "validation_error"


def test_maximum_history_range(settings):
    start = date(2020, 1, 1)

    end = start + timedelta(days=settings.max_history_days)

    validate_history_range(
        start,
        end,
        settings,
    )


def test_excessive_history_range(settings):
    start = date(2020, 1, 1)

    end = start + timedelta(days=settings.max_history_days + 1)

    with pytest.raises(APIError) as error:
        validate_history_range(
            start,
            end,
            settings,
        )

    assert error.value.code == "workload_limit_exceeded"


def test_complete_market_request(settings):
    result = validate_market_request(
        [" spy ", "aapl", "SPY"],
        date(2020, 1, 1),
        date(2025, 1, 1),
        settings,
    )

    assert result == ["SPY", "AAPL"]


def test_invalid_market_request(settings):
    with pytest.raises(APIError):
        validate_market_request(
            ["SPY"],
            date(2025, 1, 1),
            date(2020, 1, 1),
            settings,
        )
