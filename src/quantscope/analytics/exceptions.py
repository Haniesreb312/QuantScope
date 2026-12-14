"""Custom exceptions for the QuantScope analytics engine."""


class AnalyticsError(Exception):
    """Base exception for quantitative analytics errors."""


class AnalyticsValidationError(AnalyticsError):
    """Raised when financial analytics inputs are invalid."""


class MarketDataNotFoundError(AnalyticsError):
    """Raised when requested historical market data is unavailable."""


class InsufficientDataError(AnalyticsError):
    """Raised when there are insufficient observations for a calculation."""


class AnalyticsCalculationError(AnalyticsError):
    """Raised when a financial calculation cannot be completed."""


class MarketDataDatabaseError(AnalyticsError):
    """Raised when historical market data retrieval fails at the database layer."""
