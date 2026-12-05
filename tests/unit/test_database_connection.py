"""Unit tests for database engine and connection management."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from pydantic import SecretStr
from sqlalchemy.exc import OperationalError

from quantscope.database.connection import (
    check_database_connection,
    dispose_engine,
    get_engine,
)
from quantscope.database.exceptions import (
    DatabaseConfigurationError,
    DatabaseConnectionError,
)

TEST_URL = "postgresql+psycopg://test_user:test_password@localhost:5434/test_database"


@pytest.fixture(autouse=True)
def reset_engine_cache():
    """Isolate cached engines between tests."""

    get_engine.cache_clear()

    yield

    get_engine.cache_clear()


def make_settings(url: str):
    """Create isolated database settings."""

    return SimpleNamespace(
        database_url=SecretStr(url),
    )


def test_missing_database_url():
    with (
        patch(
            "quantscope.database.connection.get_settings",
            return_value=make_settings(""),
        ),
        pytest.raises(DatabaseConfigurationError),
    ):
        get_engine()


def test_whitespace_database_url():
    with (
        patch(
            "quantscope.database.connection.get_settings",
            return_value=make_settings("   "),
        ),
        pytest.raises(DatabaseConfigurationError),
    ):
        get_engine()


def test_invalid_database_url():
    with (
        patch(
            "quantscope.database.connection.get_settings",
            return_value=make_settings("not-a-valid-url"),
        ),
        pytest.raises(DatabaseConfigurationError),
    ):
        get_engine()


def test_unsupported_database_driver():
    with (
        patch(
            "quantscope.database.connection.get_settings",
            return_value=make_settings("sqlite:///test.db"),
        ),
        pytest.raises(DatabaseConfigurationError),
    ):
        get_engine()


def test_engine_initialization():
    with (
        patch(
            "quantscope.database.connection.get_settings",
            return_value=make_settings(TEST_URL),
        ),
        patch("quantscope.database.connection.create_engine") as create_engine,
    ):
        engine = get_engine()

        assert engine is create_engine.return_value

        args, kwargs = create_engine.call_args

        assert args[0].drivername == "postgresql+psycopg"
        assert kwargs["pool_pre_ping"] is True
        assert kwargs["pool_size"] == 5
        assert kwargs["max_overflow"] == 10
        assert kwargs["pool_timeout"] == 30
        assert kwargs["pool_recycle"] == 1800
        assert kwargs["hide_parameters"] is True
        assert kwargs["echo"] is False
        assert kwargs["connect_args"]["connect_timeout"] == 10


def test_engine_is_cached():
    with (
        patch(
            "quantscope.database.connection.get_settings",
            return_value=make_settings(TEST_URL),
        ),
        patch("quantscope.database.connection.create_engine") as create_engine,
    ):
        first = get_engine()
        second = get_engine()

        assert first is second
        create_engine.assert_called_once()


def test_successful_database_connection():
    engine = MagicMock()

    connection = engine.connect.return_value.__enter__.return_value
    connection.execute.return_value.scalar_one.return_value = 1

    with patch(
        "quantscope.database.connection.get_engine",
        return_value=engine,
    ):
        assert check_database_connection() is True

    connection.execute.assert_called_once()


def test_failed_database_connection():
    engine = MagicMock()

    engine.connect.side_effect = OperationalError(
        None,
        None,
        Exception("Connection refused"),
    )

    with (
        patch(
            "quantscope.database.connection.get_engine",
            return_value=engine,
        ),
        pytest.raises(DatabaseConnectionError),
    ):
        check_database_connection()


def test_unexpected_health_check_result():
    engine = MagicMock()

    connection = engine.connect.return_value.__enter__.return_value
    connection.execute.return_value.scalar_one.return_value = 0

    with (
        patch(
            "quantscope.database.connection.get_engine",
            return_value=engine,
        ),
        pytest.raises(DatabaseConnectionError),
    ):
        check_database_connection()


def test_dispose_cached_engine():
    with (
        patch(
            "quantscope.database.connection.get_settings",
            return_value=make_settings(TEST_URL),
        ),
        patch("quantscope.database.connection.create_engine") as create_engine,
    ):
        engine = get_engine()

        dispose_engine()

        engine.dispose.assert_called_once()
        assert get_engine.cache_info().currsize == 0

        create_engine.assert_called_once()


def test_dispose_without_cached_engine():
    with patch("quantscope.database.connection.create_engine") as create_engine:
        dispose_engine()

        create_engine.assert_not_called()


def test_configuration_error_does_not_expose_password():
    with patch(
        "quantscope.database.connection.get_settings",
        return_value=make_settings("mysql://user:private_password@localhost/database"),
    ):
        with pytest.raises(DatabaseConfigurationError) as error:
            get_engine()

        assert "private_password" not in str(error.value)
