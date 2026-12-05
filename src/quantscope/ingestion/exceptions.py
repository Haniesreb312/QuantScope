"""Custom exceptions for financial data ingestion."""


class IngestionError(Exception):
    """Base exception for financial data ingestion failures."""


class ProviderError(IngestionError):
    """Raised when an external data provider fails."""


class EmptyDataError(IngestionError):
    """Raised when a provider returns no financial records."""


class DataValidationError(IngestionError):
    """Raised when financial data fails integrity checks."""


class StorageError(IngestionError):
    """Raised when financial data cannot be stored."""
