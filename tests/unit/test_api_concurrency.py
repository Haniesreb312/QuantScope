"""Tests for computational concurrency protection."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from quantscope.api.concurrency import CalculationLimiter
from quantscope.api.config import (
    APISettings,
    get_api_settings,
)
from quantscope.api.errors import APIError
from quantscope.api.main import create_app


@pytest.mark.parametrize(
    "capacity",
    [0, -1, True, 1.5, "2", None],
)
def test_invalid_capacity(capacity):
    with pytest.raises(ValueError):
        CalculationLimiter(capacity)


def test_successful_operation():
    limiter = CalculationLimiter(1)

    result = limiter.run(
        lambda value: value * 2,
        21,
    )

    assert result == 42


def test_keyword_arguments():
    limiter = CalculationLimiter(1)

    def operation(*, value):
        return value

    assert limiter.run(operation, value=42) == 42


def test_capacity_is_reusable():
    limiter = CalculationLimiter(1)

    for _ in range(10):
        assert limiter.run(lambda: True) is True


def test_busy_calculation():
    limiter = CalculationLimiter(1)

    with limiter.acquire(), pytest.raises(APIError) as error:
        limiter.run(lambda: None)

    assert error.value.status_code == 429
    assert error.value.code == "too_many_requests"


def test_multiple_available_slots():
    limiter = CalculationLimiter(2)

    with limiter.acquire(), limiter.acquire(), pytest.raises(APIError), limiter.acquire():
        pass

    assert limiter.run(lambda: 42) == 42


def test_exception_releases_capacity():
    limiter = CalculationLimiter(1)

    def fail():
        raise RuntimeError("Calculation failed.")

    with pytest.raises(RuntimeError):
        limiter.run(fail)

    assert limiter.run(lambda: 42) == 42


def test_concurrent_operations():
    limiter = CalculationLimiter(1)

    started = Event()
    release = Event()

    def slow_operation():
        started.set()

        if not release.wait(timeout=10):
            raise TimeoutError("Test operation timed out.")

        return "completed"

    with ThreadPoolExecutor(max_workers=2) as pool:
        future = pool.submit(
            limiter.run,
            slow_operation,
        )

        try:
            assert started.wait(timeout=10)

            with pytest.raises(APIError) as error:
                limiter.run(lambda: "unexpected")

            assert error.value.status_code == 429

        finally:
            release.set()

        assert future.result(timeout=10) == "completed"

    assert limiter.run(lambda: "available") == "available"


def test_default_concurrency_setting():
    settings = APISettings(_env_file=None)

    assert settings.max_concurrent_calculations == 1


@pytest.mark.parametrize("capacity", [0, -1, 9])
def test_invalid_concurrency_setting(capacity):
    with pytest.raises(ValidationError):
        APISettings(
            _env_file=None,
            max_concurrent_calculations=capacity,
        )


def test_environment_concurrency_setting(monkeypatch):
    monkeypatch.setenv(
        "QUANTSCOPE_API_MAX_CONCURRENT_CALCULATIONS",
        "2",
    )

    settings = APISettings(_env_file=None)

    assert settings.max_concurrent_calculations == 2


@pytest.fixture
def application(monkeypatch):
    get_api_settings.cache_clear()

    monkeypatch.setattr(
        "quantscope.api.main.dispose_engine",
        Mock(),
    )

    app = create_app()

    yield app

    get_api_settings.cache_clear()


@pytest.fixture
def client(application):
    with TestClient(
        application,
        raise_server_exceptions=False,
    ) as test_client:
        yield test_client


MARKET_REQUEST = {
    "symbols": ["SPY", "AAPL"],
    "start": "2020-01-01",
    "end": "2025-01-01",
}

ML_REQUEST = {
    "symbol": "SPY",
    "start": "2020-01-01",
    "end": "2025-01-01",
}


@pytest.mark.parametrize(
    ("url", "payload"),
    [
        ("/api/v1/analytics", MARKET_REQUEST),
        ("/api/v1/portfolio/optimize", MARKET_REQUEST),
        ("/api/v1/simulation", MARKET_REQUEST),
        ("/api/v1/backtesting", MARKET_REQUEST),
        ("/api/v1/ml/forecast", ML_REQUEST),
        ("/api/v1/ml/research", ML_REQUEST),
        ("/api/v1/ml/importance", ML_REQUEST),
    ],
)
def test_protected_endpoint_busy(
    application,
    client,
    url,
    payload,
):
    limiter = application.state.calculation_limiter

    with limiter.acquire():
        response = client.post(
            url,
            json=payload,
        )

    assert response.status_code == 429

    assert response.json()["error"]["code"] == ("too_many_requests")


def test_health_remains_available(application, client):
    limiter = application.state.calculation_limiter

    with limiter.acquire():
        response = client.get("/health")

    assert response.status_code == 200


def test_readiness_remains_available(
    application,
    client,
    monkeypatch,
):
    monkeypatch.setattr(
        "quantscope.api.routes.health.check_database_connection",
        Mock(return_value=True),
    )

    limiter = application.state.calculation_limiter

    with limiter.acquire():
        response = client.get("/ready")

    assert response.status_code == 200


def test_asset_metadata_remains_available(
    application,
    client,
    monkeypatch,
):
    monkeypatch.setattr(
        "quantscope.api.routes.assets.list_assets",
        Mock(return_value=[]),
    )

    limiter = application.state.calculation_limiter

    with limiter.acquire():
        response = client.get("/api/v1/assets")

    assert response.status_code == 200


def test_application_limiters_are_independent():
    first = create_app()
    second = create_app()

    assert first.state.calculation_limiter is not second.state.calculation_limiter

    with first.state.calculation_limiter.acquire(), second.state.calculation_limiter.acquire():
        pass


def test_openapi_documents_busy_responses(client):
    paths = client.get("/openapi.json").json()["paths"]

    protected = [
        "/api/v1/analytics",
        "/api/v1/portfolio/optimize",
        "/api/v1/simulation",
        "/api/v1/backtesting",
        "/api/v1/ml/forecast",
        "/api/v1/ml/research",
        "/api/v1/ml/importance",
    ]

    for path in protected:
        assert "429" in paths[path]["post"]["responses"]
