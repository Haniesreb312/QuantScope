"""Health and readiness response schemas."""

from typing import Literal

from pydantic import BaseModel, ConfigDict


class HealthResponse(BaseModel):
    """Application liveness response."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"
    service: str
    version: str


class ReadinessResponse(BaseModel):
    """Application readiness response."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ready", "unavailable"]
    database: Literal["connected", "unavailable"]
