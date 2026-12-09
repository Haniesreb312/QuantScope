"""Domain-specific exceptions for stochastic financial simulations."""


class SimulationError(Exception):
    """Base exception for simulation-related failures."""


class SimulationValidationError(SimulationError):
    """Raised when simulation inputs are invalid."""


class SimulationConfigurationError(SimulationValidationError):
    """Raised when simulation configuration is invalid."""


class SimulationResourceError(SimulationConfigurationError):
    """Raised when a simulation exceeds computational resource limits."""


class SimulationCalculationError(SimulationError):
    """Raised when a simulation produces invalid numerical results."""


class SimulationCalibrationError(SimulationError):
    """Raised when simulation model parameters cannot be estimated."""
