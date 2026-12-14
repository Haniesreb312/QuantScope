"""Shared request and response schemas."""

from pydantic import BaseModel, ConfigDict, Field


class APIModel(BaseModel):
    """Base model for validated API contracts."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )


class ErrorDetail(APIModel):
    """Individual request validation issue."""

    location: list[str]
    message: str


class ErrorInfo(APIModel):
    """Machine-readable API error."""

    code: str
    message: str
    details: list[ErrorDetail] = Field(default_factory=list)


class ErrorResponse(APIModel):
    """Standard HTTP error response envelope."""

    error: ErrorInfo
