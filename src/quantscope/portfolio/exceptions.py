"""Domain-specific portfolio exceptions."""


class PortfolioError(Exception):
    """Base exception for portfolio operations."""


class PortfolioValidationError(PortfolioError):
    """Raised when portfolio inputs are invalid."""


class PortfolioConstraintError(PortfolioValidationError):
    """Raised when portfolio allocation constraints are violated."""


class PortfolioOptimizationError(PortfolioError):
    """Raised when numerical portfolio optimization fails."""


class PortfolioCalculationError(PortfolioError):
    """Raised when a portfolio calculation cannot be completed."""
