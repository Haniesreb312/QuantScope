"""Tests for QuantScope application lifecycle and health endpoints."""

from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError

from quantscope.api.config import APISettings, get_api_settings
from quantscope.api.main import create_app
from quantscope.database.exceptions import (
    DatabaseConfigurationError,
    DatabaseConnectionError,
)


@pytest.fixture
def application(monkeypatch):
    get_api_settings.cache_clear()

    monkeypatch.setattr(
        "quantscope.api.main.dispose_engine",
        Mock(),
    )

    monkeypatch.setattr(
        "quantscope.api.routes.health.check_database_connection",
        Mock(return_value=True),
    )

    app = create_app()

    yield app

    get_api_settings.cache_clear()


@pytest.fixture
def client(application):
    with TestClient(application) as test_client:
        yield test_client


def test_application_metadata(application):
    assert application.title == "QuantScope API"
    assert application.version == "0.1.0"
    assert application.debug is False

    assert "financial analytics" in application.description


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200

    assert response.json() == {
        "status": "ok",
        "service": "QuantScope API",
        "version": "0.1.0",
    }


def test_health_does_not_require_database(
    client,
    monkeypatch,
):
    database = Mock(side_effect=DatabaseConnectionError("Database unavailable"))

    monkeypatch.setattr(
        "quantscope.api.routes.health.check_database_connection",
        database,
    )

    response = client.get("/health")

    assert response.status_code == 200

    database.assert_not_called()


def test_readiness_endpoint(client):
    response = client.get("/ready")

    assert response.status_code == 200

    assert response.json() == {
        "status": "ready",
        "database": "connected",
    }


def test_database_readiness_is_checked(
    client,
    monkeypatch,
):
    database = Mock(return_value=True)

    monkeypatch.setattr(
        "quantscope.api.routes.health.check_database_connection",
        database,
    )

    assert client.get("/ready").status_code == 200

    database.assert_called_once_with()


def test_false_database_readiness(
    client,
    monkeypatch,
):
    monkeypatch.setattr(
        "quantscope.api.routes.health.check_database_connection",
        Mock(return_value=False),
    )

    response = client.get("/ready")

    assert response.status_code == 503

    assert response.json() == {
        "status": "unavailable",
        "database": "unavailable",
    }


@pytest.mark.parametrize(
    "exception",
    [
        DatabaseConfigurationError("Private configuration"),
        DatabaseConnectionError("Private connection details"),
        SQLAlchemyError("Private SQL details"),
    ],
)
def test_database_exception_handling(
    client,
    monkeypatch,
    exception,
):
    monkeypatch.setattr(
        "quantscope.api.routes.health.check_database_connection",
        Mock(side_effect=exception),
    )

    response = client.get("/ready")

    assert response.status_code == 503

    assert response.json() == {
        "status": "unavailable",
        "database": "unavailable",
    }

    assert "Private" not in response.text


def test_health_remains_available_during_database_failure(
    client,
    monkeypatch,
):
    monkeypatch.setattr(
        "quantscope.api.routes.health.check_database_connection",
        Mock(side_effect=DatabaseConnectionError("Database unavailable")),
    )

    assert client.get("/ready").status_code == 503
    assert client.get("/health").status_code == 200


def test_swagger_documentation(client):
    response = client.get("/docs")

    assert response.status_code == 200
    assert "swagger" in response.text.lower()


def test_redoc_documentation(client):
    response = client.get("/redoc")

    assert response.status_code == 200
    assert "redoc" in response.text.lower()


def test_openapi_schema(client):
    response = client.get("/openapi.json")

    assert response.status_code == 200

    schema = response.json()

    assert schema["info"]["title"] == "QuantScope API"
    assert schema["info"]["version"] == "0.1.0"

    assert "/health" in schema["paths"]
    assert "/ready" in schema["paths"]


def test_readiness_documents_unavailable_response(client):
    schema = client.get("/openapi.json").json()

    responses = schema["paths"]["/ready"]["get"]["responses"]

    assert "200" in responses
    assert "503" in responses


def test_unknown_endpoint(client):
    response = client.get("/unknown-endpoint")

    assert response.status_code == 404


def test_unsupported_http_method(client):
    response = client.post("/health")

    assert response.status_code == 405


def test_allowed_cors_origin(client):
    response = client.get(
        "/health",
        headers={
            "Origin": "http://localhost:5173",
        },
    )

    assert response.status_code == 200

    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_disallowed_cors_origin(client):
    response = client.get(
        "/health",
        headers={
            "Origin": "https://untrusted.example",
        },
    )

    assert response.status_code == 200

    assert "access-control-allow-origin" not in response.headers


def test_cors_preflight(client):
    response = client.options(
        "/health",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )

    assert response.status_code == 200

    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_disallowed_cors_preflight(client):
    response = client.options(
        "/health",
        headers={
            "Origin": "https://untrusted.example",
            "Access-Control-Request-Method": "GET",
        },
    )

    assert response.status_code == 400


def test_cors_credentials_disabled(client):
    response = client.get(
        "/health",
        headers={
            "Origin": "http://localhost:5173",
        },
    )

    assert "access-control-allow-credentials" not in response.headers


def test_documentation_can_be_disabled(monkeypatch):
    settings = APISettings(
        _env_file=None,
        docs_enabled=False,
    )

    monkeypatch.setattr(
        "quantscope.api.main.get_api_settings",
        lambda: settings,
    )

    monkeypatch.setattr(
        "quantscope.api.main.dispose_engine",
        Mock(),
    )

    with TestClient(create_app()) as client:
        assert client.get("/docs").status_code == 404
        assert client.get("/redoc").status_code == 404
        assert client.get("/openapi.json").status_code == 404

        assert client.get("/health").status_code == 200


def test_application_shutdown_disposes_database_engine(
    application,
    monkeypatch,
):
    dispose = Mock()

    monkeypatch.setattr(
        "quantscope.api.main.dispose_engine",
        dispose,
    )

    with TestClient(application) as client:
        assert client.get("/health").status_code == 200

        dispose.assert_not_called()

    dispose.assert_called_once_with()


def test_application_startup_does_not_require_database(
    application,
    monkeypatch,
):
    database = Mock(side_effect=DatabaseConnectionError("Database unavailable"))

    monkeypatch.setattr(
        "quantscope.api.routes.health.check_database_connection",
        database,
    )

    with TestClient(application) as client:
        assert client.get("/health").status_code == 200

    database.assert_not_called()
