"""Unit tests for transactional database session management."""

from unittest.mock import MagicMock, patch

import pytest

from quantscope.database.session import (
    get_session_factory,
    session_scope,
)


def test_session_factory_configuration():
    engine = MagicMock()

    with (
        patch(
            "quantscope.database.session.get_engine",
            return_value=engine,
        ),
        patch("quantscope.database.session.sessionmaker") as sessionmaker,
    ):
        factory = get_session_factory()

        assert factory is sessionmaker.return_value

        sessionmaker.assert_called_once_with(
            bind=engine,
            autoflush=False,
            expire_on_commit=False,
        )


def test_successful_transaction_commits():
    session = MagicMock()
    factory = MagicMock(return_value=session)

    with patch(
        "quantscope.database.session.get_session_factory",
        return_value=factory,
    ):
        with session_scope() as active_session:
            assert active_session is session

        session.commit.assert_called_once()
        session.rollback.assert_not_called()
        session.close.assert_called_once()


def test_failed_transaction_rolls_back():
    session = MagicMock()
    factory = MagicMock(return_value=session)

    with patch(
        "quantscope.database.session.get_session_factory",
        return_value=factory,
    ):
        with pytest.raises(ValueError, match="Operation failed"), session_scope():
            raise ValueError("Operation failed")

        session.commit.assert_not_called()
        session.rollback.assert_called_once()
        session.close.assert_called_once()


def test_commit_failure_rolls_back():
    session = MagicMock()
    session.commit.side_effect = RuntimeError("Commit failed")

    factory = MagicMock(return_value=session)

    with patch(
        "quantscope.database.session.get_session_factory",
        return_value=factory,
    ):
        with pytest.raises(RuntimeError, match="Commit failed"), session_scope():
            pass

        session.commit.assert_called_once()
        session.rollback.assert_called_once()
        session.close.assert_called_once()


def test_keyboard_interrupt_rolls_back():
    session = MagicMock()
    factory = MagicMock(return_value=session)

    with patch(
        "quantscope.database.session.get_session_factory",
        return_value=factory,
    ):
        with pytest.raises(KeyboardInterrupt), session_scope():
            raise KeyboardInterrupt

        session.commit.assert_not_called()
        session.rollback.assert_called_once()
        session.close.assert_called_once()


def test_session_closes_when_rollback_fails():
    session = MagicMock()
    session.rollback.side_effect = RuntimeError("Rollback failed")

    factory = MagicMock(return_value=session)

    with patch(
        "quantscope.database.session.get_session_factory",
        return_value=factory,
    ):
        with pytest.raises(RuntimeError, match="Rollback failed"), session_scope():
            raise ValueError("Operation failed")

        session.close.assert_called_once()
