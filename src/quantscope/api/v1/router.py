"""Version 1 of the QuantScope REST API."""

from fastapi import APIRouter

from quantscope.api.routes.assets import router as assets_router
from quantscope.api.routes.market import router as market_router

router = APIRouter(prefix="/api/v1")

router.include_router(assets_router)
router.include_router(market_router)
