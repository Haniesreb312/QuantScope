"""Scenario transformations for stochastic financial simulations."""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import pandas as pd

from quantscope.simulation.bootstrap import (
    HistoricalBootstrapModel,
    prepare_bootstrap_model,
)
from quantscope.simulation.config import SimulationConfig
from quantscope.simulation.exceptions import (
    SimulationCalculationError,
    SimulationValidationError,
)
from quantscope.simulation.gbm import GBMCalibration
from quantscope.simulation.multivariate import (
    CorrelatedReturnModel,
    prepare_correlated_model,
    prepare_gbm_model,
)
from quantscope.simulation.validation import (
    validate_simulation_assets,
    validate_simulation_config,
)

MIN_DRIFT_ADJUSTMENT = -2.0
MAX_DRIFT_ADJUSTMENT = 2.0

MIN_VOLATILITY_MULTIPLIER = 0.0
MAX_VOLATILITY_MULTIPLIER = 5.0


def _validate_scenario_number(
    value: float,
    name: str,
    minimum: float,
    maximum: float,
) -> float:
    """Validate a bounded numerical scenario parameter."""
    if isinstance(value, (bool, np.bool_)):
        raise SimulationValidationError(f"{name} must be a real number.")

    if not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):
        raise SimulationValidationError(f"{name} must be a real number.")

    try:
        validated = float(value)
    except (OverflowError, ValueError) as exc:
        raise SimulationValidationError(f"{name} cannot be represented as a float.") from exc

    if not np.isfinite(validated):
        raise SimulationValidationError(f"{name} must be finite.")

    if not minimum <= validated <= maximum:
        raise SimulationValidationError(f"{name} must be between {minimum} and {maximum}.")

    return validated


@dataclass(frozen=True, slots=True)
class SimulationScenario:
    """Hypothetical adjustments to a calibrated return distribution.

    The annual drift adjustment applies to the log-return mean.

    The volatility multiplier scales deviations around that mean.
    """

    name: str

    annual_log_drift_adjustment: float = 0.0
    volatility_multiplier: float = 1.0

    description: str = ""

    def __post_init__(self) -> None:
        """Validate scenario parameters."""
        if not isinstance(self.name, str):
            raise SimulationValidationError("Scenario name must be a string.")

        name = self.name.strip()

        if not name or len(name) > 100:
            raise SimulationValidationError("Scenario name must contain 1 to 100 characters.")

        if not isinstance(self.description, str):
            raise SimulationValidationError("Scenario description must be a string.")

        if len(self.description) > 1000:
            raise SimulationValidationError("Scenario description cannot exceed 1000 characters.")

        drift = _validate_scenario_number(
            self.annual_log_drift_adjustment,
            "annual_log_drift_adjustment",
            MIN_DRIFT_ADJUSTMENT,
            MAX_DRIFT_ADJUSTMENT,
        )

        volatility = _validate_scenario_number(
            self.volatility_multiplier,
            "volatility_multiplier",
            MIN_VOLATILITY_MULTIPLIER,
            MAX_VOLATILITY_MULTIPLIER,
        )

        object.__setattr__(self, "name", name)

        object.__setattr__(
            self,
            "annual_log_drift_adjustment",
            drift,
        )

        object.__setattr__(
            self,
            "volatility_multiplier",
            volatility,
        )

    @property
    def is_baseline(self) -> bool:
        """Return whether the scenario leaves parameters unchanged."""
        return self.annual_log_drift_adjustment == 0.0 and self.volatility_multiplier == 1.0


BASELINE_SCENARIO = SimulationScenario(
    name="baseline",
    description="Unchanged historical calibration.",
)

PREDEFINED_SCENARIOS = MappingProxyType(
    {
        "baseline": BASELINE_SCENARIO,
        "bull_market": SimulationScenario(
            name="bull_market",
            annual_log_drift_adjustment=0.10,
            volatility_multiplier=0.9,
            description="Higher log drift and lower volatility.",
        ),
        "bear_market": SimulationScenario(
            name="bear_market",
            annual_log_drift_adjustment=-0.20,
            volatility_multiplier=1.3,
            description="Lower log drift and elevated volatility.",
        ),
        "high_volatility": SimulationScenario(
            name="high_volatility",
            volatility_multiplier=1.5,
            description="Unchanged log drift with elevated volatility.",
        ),
        "severe_stress": SimulationScenario(
            name="severe_stress",
            annual_log_drift_adjustment=-0.35,
            volatility_multiplier=2.0,
            description="Substantially lower log drift and higher volatility.",
        ),
    }
)


def validate_scenario(
    scenario: SimulationScenario,
) -> SimulationScenario:
    """Validate an existing scenario instance."""
    if not isinstance(scenario, SimulationScenario):
        raise SimulationValidationError("Expected a SimulationScenario instance.")

    return scenario


def get_predefined_scenario(
    name: str,
) -> SimulationScenario:
    """Retrieve a predefined hypothetical scenario."""
    if not isinstance(name, str):
        raise SimulationValidationError("Scenario name must be a string.")

    normalized = name.strip().lower()

    if normalized not in PREDEFINED_SCENARIOS:
        raise SimulationValidationError(f"Unknown predefined scenario: {name!r}.")

    return PREDEFINED_SCENARIOS[normalized]


def apply_gbm_scenario(
    calibration: GBMCalibration,
    config: SimulationConfig,
    scenario: SimulationScenario,
) -> CorrelatedReturnModel:
    """Prepare a GBM return model under hypothetical assumptions."""
    config = validate_simulation_config(config)
    scenario = validate_scenario(scenario)

    baseline = prepare_gbm_model(
        calibration,
        config,
    )

    if scenario.is_baseline:
        return baseline

    periodic_adjustment = scenario.annual_log_drift_adjustment / config.periods_per_year

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            under="ignore",
        ):
            adjusted_mean = calibration.periodic_log_mean + periodic_adjustment

            adjusted_covariance = (
                calibration.periodic_log_covariance * scenario.volatility_multiplier**2
            )

    except FloatingPointError as exc:
        raise SimulationCalculationError("GBM scenario transformation failed.") from exc

    if (
        not np.isfinite(adjusted_mean.to_numpy()).all()
        or not np.isfinite(adjusted_covariance.to_numpy()).all()
    ):
        raise SimulationCalculationError("GBM scenario produced nonfinite parameters.")

    return prepare_correlated_model(
        adjusted_mean,
        adjusted_covariance,
    )


def apply_bootstrap_scenario(
    model: HistoricalBootstrapModel,
    config: SimulationConfig,
    scenario: SimulationScenario,
) -> HistoricalBootstrapModel:
    """Transform empirical returns under hypothetical assumptions.

    Log returns are centered, scaled, and shifted.

    Complete transformed historical rows remain the sampling unit.
    Nonbaseline scenarios are hypothetical transformed observations,
    rather than unmodified historical returns.
    """
    config = validate_simulation_config(config)
    scenario = validate_scenario(scenario)

    if not isinstance(model, HistoricalBootstrapModel):
        raise SimulationValidationError("Expected a HistoricalBootstrapModel instance.")

    assets = validate_simulation_assets(list(model.assets))

    config.validate_asset_count(len(assets))

    gross = model.historical_gross_returns

    if (
        not isinstance(gross, np.ndarray)
        or gross.dtype != np.float64
        or gross.ndim != 2
        or gross.shape[0] < 2
        or gross.shape[1] != len(assets)
    ):
        raise SimulationValidationError("Historical bootstrap model dimensions are invalid.")

    if not np.isfinite(gross).all() or (gross <= 0.0).any():
        raise SimulationValidationError("Historical gross returns must be finite and positive.")

    if scenario.is_baseline:
        return model

    periodic_adjustment = scenario.annual_log_drift_adjustment / config.periods_per_year

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            divide="raise",
            under="ignore",
        ):
            logs = np.log(gross)

            mean = logs.mean(axis=0)

            transformed = (
                mean + scenario.volatility_multiplier * (logs - mean) + periodic_adjustment
            )

            adjusted_gross = np.exp(transformed)

    except FloatingPointError as exc:
        raise SimulationCalculationError("Bootstrap scenario transformation failed.") from exc

    if not np.isfinite(adjusted_gross).all() or (adjusted_gross <= 0.0).any():
        raise SimulationCalculationError("Scenario gross returns must be finite and positive.")

    adjusted_gross.setflags(write=False)

    return HistoricalBootstrapModel(
        assets=tuple(assets),
        historical_gross_returns=adjusted_gross,
    )


def prepare_bootstrap_scenario(
    returns: pd.DataFrame,
    config: SimulationConfig,
    scenario: SimulationScenario,
) -> HistoricalBootstrapModel:
    """Prepare a scenario directly from historical simple returns."""
    model = prepare_bootstrap_model(
        returns,
        config,
    )

    return apply_bootstrap_scenario(
        model,
        config,
        scenario,
    )
