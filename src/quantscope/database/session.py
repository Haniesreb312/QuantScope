"""Database session and transaction management."""

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy.orm import Session, sessionmaker

from quantscope.database.connection import get_engine


def get_session_factory() -> sessionmaker[Session]:
    """Create a session factory bound to the shared engine."""

    return sessionmaker(
        bind=get_engine(),
        autoflush=False,
        expire_on_commit=False,
    )


@contextmanager
def session_scope() -> Iterator[Session]:
    """Provide a transactional database session."""

    factory = get_session_factory()
    session = factory()

    try:
        yield session
        session.commit()

    except BaseException:
        session.rollback()
        raise

    finally:
        session.close()
