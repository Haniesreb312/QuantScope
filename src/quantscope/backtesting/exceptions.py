"""Domain-specific exceptions for historical strategy backtesting."""


class BacktestError(Exception):
    """Base exception for all backtesting errors."""


class BacktestValidationError(BacktestError):
    """Raised when backtesting inputs are invalid."""


class BacktestConfigurationError(BacktestValidationError):
    """Raised when a backtesting configuration is invalid."""


class BacktestDataError(BacktestValidationError):
    """Raised when historical market data is unsuitable."""


class BacktestWindowError(BacktestValidationError):
    """Raised when a chronological estimation window is invalid."""


class BacktestStrategyError(BacktestError):
    """Raised when an investment strategy cannot produce valid allocations."""


class BacktestExecutionError(BacktestError):
    """Raised when historical portfolio execution fails."""


class BacktestCalculationError(BacktestError):
    """Raised when a backtesting financial calculation fails."""


class BacktestResourceError(BacktestConfigurationError):
    """Raised when a backtesting workload exceeds supported limits."""
