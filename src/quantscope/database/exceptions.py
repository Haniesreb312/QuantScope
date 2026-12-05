"""Custom exceptions for database operations."""


class DatabaseError(Exception):
    """Base exception for QuantScope database failures."""


class DatabaseConfigurationError(DatabaseError):
    """Raised when database configuration is missing or invalid."""


class DatabaseConnectionError(DatabaseError):
    """Raised when a database connection cannot be established."""
