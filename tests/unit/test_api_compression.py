"""Tests for HTTP response compression."""

import gzip
import json
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from quantscope.api.config import get_api_settings
from quantscope.api.main import create_app


@pytest.fixture
def client(monkeypatch):
    get_api_settings.cache_clear()

    monkeypatch.setattr(
        "quantscope.api.main.dispose_engine",
        Mock(),
    )

    app = create_app()

    @app.get("/compression-test")
    def compression_test():
        return {
            "values": [100.0] * 2000,
        }

    with TestClient(app) as test_client:
        yield test_client

    get_api_settings.cache_clear()


def test_large_response_compression(client):
    with client.stream(
        "GET",
        "/compression-test",
        headers={"Accept-Encoding": "gzip"},
    ) as response:
        assert response.status_code == 200

        assert response.headers["content-encoding"] == "gzip"

        compressed = b"".join(response.iter_raw())

    restored = gzip.decompress(compressed)

    assert json.loads(restored) == {
        "values": [100.0] * 2000,
    }

    assert len(compressed) < len(restored)


def test_compression_disabled_by_client(client):
    response = client.get(
        "/compression-test",
        headers={"Accept-Encoding": "identity"},
    )

    assert response.status_code == 200

    assert response.headers.get("content-encoding") is None


def test_small_response_not_compressed(client):
    response = client.get(
        "/health",
        headers={"Accept-Encoding": "gzip"},
    )

    assert response.status_code == 200

    assert response.headers.get("content-encoding") is None


def test_compression_preserves_cors(client):
    response = client.get(
        "/compression-test",
        headers={
            "Accept-Encoding": "gzip",
            "Origin": "http://localhost:5173",
        },
    )

    assert response.status_code == 200

    assert response.headers["content-encoding"] == "gzip"

    assert response.headers["access-control-allow-origin"] == ("http://localhost:5173")
