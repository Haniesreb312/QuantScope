"""Centralized HTTP exception handling."""

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError
from starlette.exceptions import HTTPException

from quantscope.analytics.exceptions import (
    AnalyticsCalculationError,
    AnalyticsError,
    AnalyticsValidationError,
    InsufficientDataError,
    MarketDataDatabaseError,
    MarketDataNotFoundError,
)
from quantscope.api.schemas.common import (
    ErrorDetail,
    ErrorInfo,
    ErrorResponse,
)
from quantscope.backtesting.exceptions import (
    BacktestCalculationError,
    BacktestError,
    BacktestExecutionError,
    BacktestResourceError,
    BacktestStrategyError,
    BacktestValidationError,
)
from quantscope.core.logging import get_logger
from quantscope.database.exceptions import DatabaseError
from quantscope.portfolio.exceptions import (
    PortfolioCalculationError,
    PortfolioError,
    PortfolioOptimizationError,
    PortfolioValidationError,
)
from quantscope.simulation.exceptions import (
    SimulationCalculationError,
    SimulationCalibrationError,
    SimulationError,
    SimulationResourceError,
    SimulationValidationError,
)

logger = get_logger(__name__)


class APIError(Exception):
    """Explicit application-facing HTTP error."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
    ) -> None:
        super().__init__(message)

        self.status_code = status_code
        self.code = code
        self.message = message


def error_response(
    status_code: int,
    code: str,
    message: str,
    *,
    details: list[ErrorDetail] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """Construct a standardized JSON error response."""
    payload = ErrorResponse(
        error=ErrorInfo(
            code=code,
            message=message,
            details=details or [],
        )
    )

    return JSONResponse(
        status_code=status_code,
        content=payload.model_dump(mode="json"),
        headers=headers,
    )


async def api_error_handler(
    request: Request,
    exception: APIError,
) -> JSONResponse:
    """Handle explicitly raised API errors."""
    return error_response(
        exception.status_code,
        exception.code,
        exception.message,
    )


async def validation_error_handler(
    request: Request,
    exception: RequestValidationError,
) -> JSONResponse:
    """Handle malformed or invalid HTTP requests."""
    details = [
        ErrorDetail(
            location=[str(part) for part in error["loc"]],
            message=error["msg"],
        )
        for error in exception.errors()
    ]

    return error_response(
        422,
        "validation_error",
        "Request validation failed.",
        details=details,
    )


async def http_error_handler(
    request: Request,
    exception: HTTPException,
) -> JSONResponse:
    """Handle framework-generated HTTP errors."""
    messages = {
        400: ("bad_request", "Invalid HTTP request."),
        401: ("unauthorized", "Authentication is required."),
        403: ("forbidden", "Access is forbidden."),
        404: ("not_found", "Requested resource was not found."),
        405: ("method_not_allowed", "HTTP method is not allowed."),
        429: ("too_many_requests", "Too many requests."),
        503: ("service_unavailable", "Service is unavailable."),
    }

    code, message = messages.get(
        exception.status_code,
        ("http_error", "The HTTP request could not be completed."),
    )

    return error_response(
        exception.status_code,
        code,
        message,
        headers=exception.headers,
    )


async def domain_error_handler(
    request: Request,
    exception: Exception,
) -> JSONResponse:
    """Translate financial exceptions into safe HTTP errors."""

    if isinstance(exception, MarketDataNotFoundError):
        return error_response(
            404,
            "market_data_not_found",
            "Requested historical market data is unavailable.",
        )

    if isinstance(exception, InsufficientDataError):
        return error_response(
            422,
            "insufficient_data",
            "Insufficient historical observations.",
        )

    if isinstance(
        exception,
        (SimulationResourceError, BacktestResourceError),
    ):
        return error_response(
            422,
            "workload_limit_exceeded",
            "Requested calculation exceeds supported limits.",
        )

    if isinstance(
        exception,
        (
            AnalyticsValidationError,
            PortfolioValidationError,
            SimulationValidationError,
            BacktestValidationError,
        ),
    ):
        return error_response(
            422,
            "validation_error",
            "Invalid financial analysis parameters.",
        )

    if isinstance(
        exception,
        (
            AnalyticsCalculationError,
            PortfolioOptimizationError,
            PortfolioCalculationError,
            SimulationCalculationError,
            SimulationCalibrationError,
            BacktestStrategyError,
            BacktestExecutionError,
            BacktestCalculationError,
        ),
    ):
        return error_response(
            422,
            "calculation_failed",
            "The requested financial calculation could not be completed.",
        )

    return await unexpected_error_handler(
        request,
        exception,
    )


async def database_error_handler(
    request: Request,
    exception: Exception,
) -> JSONResponse:
    """Handle database errors without exposing connection details."""
    logger.warning(
        "API database operation failed: %s",
        type(exception).__name__,
    )

    return error_response(
        503,
        "database_unavailable",
        "The financial database is temporarily unavailable.",
    )


async def unexpected_error_handler(
    request: Request,
    exception: Exception,
) -> JSONResponse:
    """Return sanitized unexpected error responses."""
    logger.error(
        "Unexpected API error: %s",
        type(exception).__name__,
    )

    return error_response(
        500,
        "internal_error",
        "An unexpected internal error occurred.",
    )


def register_exception_handlers(
    application: FastAPI,
) -> None:
    """Register QuantScope's centralized HTTP error handlers."""
    application.add_exception_handler(
        APIError,
        api_error_handler,
    )

    application.add_exception_handler(
        RequestValidationError,
        validation_error_handler,
    )

    application.add_exception_handler(
        HTTPException,
        http_error_handler,
    )

    for exception_type in (
        AnalyticsError,
        PortfolioError,
        SimulationError,
        BacktestError,
    ):
        application.add_exception_handler(
            exception_type,
            domain_error_handler,
        )

    for exception_type in (
        DatabaseError,
        SQLAlchemyError,
    ):
        application.add_exception_handler(
            exception_type,
            database_error_handler,
        )

    application.add_exception_handler(
        Exception,
        unexpected_error_handler,
    )


def register_market_database_handler(application):
    """Register specialized historical database failures."""
    handler = application.exception_handlers[SQLAlchemyError]

    application.add_exception_handler(
        MarketDataDatabaseError,
        handler,
    )
