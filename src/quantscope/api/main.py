"""QuantScope FastAPI application entry point."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
from starlette.middleware.gzip import GZipMiddleware

from quantscope.api.concurrency import CalculationLimiter
from quantscope.api.config import get_api_settings
from quantscope.api.errors import (
    register_exception_handlers,
    register_market_database_handler,
)
from quantscope.api.routes.health import router as health_router
from quantscope.api.v1.router import router as api_v1_router
from quantscope.core.logging import get_logger
from quantscope.database.connection import dispose_engine

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(
    application: FastAPI,
) -> AsyncIterator[None]:
    """Manage application startup and shutdown resources."""

    logger.info("QuantScope API starting")

    try:
        yield

    finally:
        await run_in_threadpool(dispose_engine)

        logger.info("QuantScope API stopped")


def create_app() -> FastAPI:
    """Construct a configured QuantScope HTTP application."""

    settings = get_api_settings()

    application = FastAPI(
        title=settings.title,
        description=settings.description,
        version=settings.version,
        lifespan=lifespan,
        debug=False,
        docs_url="/docs" if settings.docs_enabled else None,
        redoc_url="/redoc" if settings.docs_enabled else None,
        openapi_url=("/openapi.json" if settings.docs_enabled else None),
    )

    application.state.calculation_limiter = CalculationLimiter(
        settings.max_concurrent_calculations,
    )

    application.add_middleware(
        GZipMiddleware,
        minimum_size=1000,
        compresslevel=5,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=[
            "Accept",
            "Content-Type",
        ],
    )

    register_exception_handlers(application)
    register_market_database_handler(application)

    application.include_router(health_router)
    application.include_router(api_v1_router)

    return application


app = create_app()
