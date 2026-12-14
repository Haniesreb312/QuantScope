"""Shared financial API input validation."""

import re
from datetime import date

from fastapi import Request

from quantscope.analytics.market_data import normalize_symbols
from quantscope.api.concurrency import CalculationLimiter
from quantscope.api.config import APISettings
from quantscope.api.errors import APIError

SYMBOL_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9.^=\-]{0,19}$")


def get_calculation_limiter(
    request: Request,
) -> CalculationLimiter:
    """Retrieve the application-scoped calculation limiter."""

    return request.app.state.calculation_limiter


def validate_symbol(symbol: str) -> str:
    """Normalize and validate a financial asset symbol."""

    if not isinstance(symbol, str):
        raise APIError(
            422,
            "validation_error",
            "Asset symbols must be strings.",
        )

    normalized = symbol.strip().upper()

    if not SYMBOL_PATTERN.fullmatch(normalized):
        raise APIError(
            422,
            "validation_error",
            "Invalid asset symbol.",
        )

    return normalized


def validate_market_symbols(
    symbols: list[str],
    settings: APISettings,
) -> list[str]:
    """Validate asset symbols and enforce request limits."""

    if not symbols:
        raise APIError(
            422,
            "validation_error",
            "Provide at least one asset symbol.",
        )

    if len(symbols) > settings.max_assets:
        raise APIError(
            422,
            "workload_limit_exceeded",
            "Too many requested financial assets.",
        )

    validated = [validate_symbol(symbol) for symbol in symbols]

    return normalize_symbols(validated)


def validate_history_range(
    start: date,
    end: date,
    settings: APISettings,
) -> None:
    """Validate inclusive-start, exclusive-end date boundaries."""

    if type(start) is not date or type(end) is not date:
        raise APIError(
            422,
            "validation_error",
            "Start and end must be calendar dates.",
        )

    if start >= end:
        raise APIError(
            422,
            "validation_error",
            "Start date must be earlier than end date.",
        )

    if (end - start).days > settings.max_history_days:
        raise APIError(
            422,
            "workload_limit_exceeded",
            "Requested historical period exceeds supported limits.",
        )


def validate_market_request(
    symbols: list[str],
    start: date,
    end: date,
    settings: APISettings,
) -> list[str]:
    """Validate a complete historical financial request."""

    normalized = validate_market_symbols(
        symbols,
        settings,
    )

    validate_history_range(
        start,
        end,
        settings,
    )

    return normalized
