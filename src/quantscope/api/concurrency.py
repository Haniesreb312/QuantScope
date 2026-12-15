"""Concurrency protection for expensive financial API operations."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from threading import BoundedSemaphore
from typing import TypeVar

from quantscope.api.errors import APIError

ResultType = TypeVar("ResultType")


class CalculationLimiter:
    """Bound simultaneous expensive operations within one process."""

    def __init__(self, capacity: int) -> None:
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Calculation capacity must be a positive integer.")

        self.capacity = capacity
        self._semaphore = BoundedSemaphore(capacity)

    @contextmanager
    def acquire(self) -> Iterator[None]:
        """Acquire capacity immediately or reject the operation."""

        acquired = self._semaphore.acquire(
            blocking=False,
        )

        if not acquired:
            raise APIError(
                429,
                "too_many_requests",
                "The calculation service is busy. Please retry shortly.",
            )

        try:
            yield

        finally:
            self._semaphore.release()

    def run(
        self,
        operation: Callable[..., ResultType],
        *args,
        **kwargs,
    ) -> ResultType:
        """Execute an operation while holding a calculation slot."""

        with self.acquire():
            return operation(*args, **kwargs)
