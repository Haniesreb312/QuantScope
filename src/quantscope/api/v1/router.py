"""Version 1 of the QuantScope REST API."""

from fastapi import APIRouter

from quantscope.api.routes.analytics import router as analytics_router
from quantscope.api.routes.assets import router as assets_router
from quantscope.api.routes.backtesting import router as backtesting_router
from quantscope.api.routes.market import router as market_router
from quantscope.api.routes.ml import router as ml_router
from quantscope.api.routes.portfolio import router as portfolio_router
from quantscope.api.routes.simulation import router as simulation_router

router = APIRouter(prefix="/api/v1")

router.include_router(assets_router)
router.include_router(market_router)
router.include_router(analytics_router)
router.include_router(portfolio_router)
router.include_router(simulation_router)
router.include_router(backtesting_router)
router.include_router(ml_router)
