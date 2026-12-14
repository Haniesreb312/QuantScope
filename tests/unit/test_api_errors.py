"""Tests for standardized HTTP exception handling."""

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel
from sqlalchemy.exc import SQLAlchemyError

from quantscope.analytics.exceptions import (
    AnalyticsCalculationError,
    AnalyticsError,
    AnalyticsValidationError,
    InsufficientDataError,
    MarketDataNotFoundError,
)
from quantscope.api.errors import (
    APIError,
    register_exception_handlers,
)
from quantscope.backtesting.exceptions import (
    BacktestCalculationError,
    BacktestError,
    BacktestExecutionError,
    BacktestResourceError,
    BacktestStrategyError,
    BacktestValidationError,
)
from quantscope.database.exceptions import (
    DatabaseConfigurationError,
    DatabaseConnectionError,
    DatabaseError,
)
from quantscope.portfolio.exceptions import (
    PortfolioCalculationError,
    PortfolioConstraintError,
    PortfolioError,
    PortfolioOptimizationError,
    PortfolioValidationError,
)
from quantscope.simulation.exceptions import (
    SimulationCalculationError,
    SimulationCalibrationError,
    SimulationConfigurationError,
    SimulationError,
    SimulationResourceError,
    SimulationValidationError,
)


def make_error_application(exception):
    app = FastAPI(debug=False)

    register_exception_handlers(app)

    @app.get("/failure")
    def failure():
        raise exception

    return app


@pytest.mark.parametrize(
    ("exception_type", "status_code", "code"),
    [
        (
            MarketDataNotFoundError,
            404,
            "market_data_not_found",
        ),
        (
            InsufficientDataError,
            422,
            "insufficient_data",
        ),
        (
            AnalyticsValidationError,
            422,
            "validation_error",
        ),
        (
            PortfolioValidationError,
            422,
            "validation_error",
        ),
        (
            PortfolioConstraintError,
            422,
            "validation_error",
        ),
        (
            SimulationValidationError,
            422,
            "validation_error",
        ),
        (
            SimulationConfigurationError,
            422,
            "validation_error",
        ),
        (
            BacktestValidationError,
            422,
            "validation_error",
        ),
        (
            SimulationResourceError,
            422,
            "workload_limit_exceeded",
        ),
        (
            BacktestResourceError,
            422,
            "workload_limit_exceeded",
        ),
        (
            AnalyticsCalculationError,
            422,
            "calculation_failed",
        ),
        (
            PortfolioOptimizationError,
            422,
            "calculation_failed",
        ),
        (
            PortfolioCalculationError,
            422,
            "calculation_failed",
        ),
        (
            SimulationCalculationError,
            422,
            "calculation_failed",
        ),
        (
            SimulationCalibrationError,
            422,
            "calculation_failed",
        ),
        (
            BacktestStrategyError,
            422,
            "calculation_failed",
        ),
        (
            BacktestExecutionError,
            422,
            "calculation_failed",
        ),
        (
            BacktestCalculationError,
            422,
            "calculation_failed",
        ),
        (
            DatabaseError,
            503,
            "database_unavailable",
        ),
        (
            DatabaseConfigurationError,
            503,
            "database_unavailable",
        ),
        (
            DatabaseConnectionError,
            503,
            "database_unavailable",
        ),
        (
            SQLAlchemyError,
            503,
            "database_unavailable",
        ),
        (
            AnalyticsError,
            500,
            "internal_error",
        ),
        (
            PortfolioError,
            500,
            "internal_error",
        ),
        (
            SimulationError,
            500,
            "internal_error",
        ),
        (
            BacktestError,
            500,
            "internal_error",
        ),
        (
            RuntimeError,
            500,
            "internal_error",
        ),
        (
            ValueError,
            500,
            "internal_error",
        ),
        (
            TypeError,
            500,
            "internal_error",
        ),
    ],
)
def test_domain_and_unexpected_errors(
    exception_type,
    status_code,
    code,
):
    app = make_error_application(exception_type("private_internal_information"))

    with TestClient(
        app,
        raise_server_exceptions=False,
    ) as client:
        response = client.get("/failure")

    assert response.status_code == status_code

    payload = response.json()

    assert payload["error"]["code"] == code
    assert payload["error"]["message"]
    assert payload["error"]["details"] == []

    assert "private_internal_information" not in response.text


@pytest.mark.parametrize(
    ("status_code", "code"),
    [
        (400, "bad_request"),
        (401, "unauthorized"),
        (403, "forbidden"),
        (404, "not_found"),
        (405, "method_not_allowed"),
        (429, "too_many_requests"),
        (503, "service_unavailable"),
        (418, "http_error"),
    ],
)
def test_http_exception_mapping(status_code, code):
    app = make_error_application(
        HTTPException(
            status_code=status_code,
            detail="private_internal_information",
        )
    )

    with TestClient(app) as client:
        response = client.get("/failure")

    assert response.status_code == status_code
    assert response.json()["error"]["code"] == code

    assert "private_internal_information" not in response.text


def test_explicit_api_error():
    app = make_error_application(
        APIError(
            422,
            "workload_limit_exceeded",
            "Requested workload is too large.",
        )
    )

    with TestClient(app) as client:
        response = client.get("/failure")

    assert response.status_code == 422

    assert response.json() == {
        "error": {
            "code": "workload_limit_exceeded",
            "message": "Requested workload is too large.",
            "details": [],
        }
    }


def test_http_exception_headers_are_preserved():
    app = make_error_application(
        HTTPException(
            status_code=429,
            headers={"Retry-After": "30"},
        )
    )

    with TestClient(app) as client:
        response = client.get("/failure")

    assert response.status_code == 429
    assert response.headers["retry-after"] == "30"


def test_unknown_route():
    app = FastAPI()

    register_exception_handlers(app)

    with TestClient(app) as client:
        response = client.get("/unknown")

    assert response.status_code == 404

    assert response.json()["error"]["code"] == ("not_found")


def test_request_validation_error():
    app = FastAPI()

    register_exception_handlers(app)

    @app.get("/validate")
    def validate(quantity: int):
        return {"quantity": quantity}

    with TestClient(app) as client:
        response = client.get(
            "/validate",
            params={"quantity": "private_invalid_value"},
        )

    assert response.status_code == 422

    error = response.json()["error"]

    assert error["code"] == "validation_error"

    assert error["details"][0]["location"] == [
        "query",
        "quantity",
    ]

    assert "private_invalid_value" not in response.text


def test_missing_required_query_parameter():
    app = FastAPI()

    register_exception_handlers(app)

    @app.get("/validate")
    def validate(quantity: int):
        return {"quantity": quantity}

    with TestClient(app) as client:
        response = client.get("/validate")

    assert response.status_code == 422

    details = response.json()["error"]["details"]

    assert details[0]["location"] == [
        "query",
        "quantity",
    ]


def test_invalid_request_body():
    app = FastAPI()

    register_exception_handlers(app)

    class Payload(BaseModel):
        amount: float

    @app.post("/validate")
    def validate(payload: Payload):
        return payload

    with TestClient(app) as client:
        response = client.post(
            "/validate",
            json={"amount": "invalid"},
        )

    assert response.status_code == 422

    assert response.json()["error"]["code"] == ("validation_error")
