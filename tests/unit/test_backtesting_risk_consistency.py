"""Cross-module consistency tests for empirical financial tail risk."""

import numpy as np
import pandas as pd
import pytest

from quantscope.analytics.tail_risk import (
    calculate_expected_shortfall,
    calculate_historical_var,
)
from quantscope.backtesting.performance import (
    _calculate_historical_tail_risk,
)
from quantscope.simulation.risk import (
    calculate_simulated_expected_shortfall,
    calculate_simulated_var,
)


@pytest.mark.parametrize(
    "values",
    [
        [-0.20, -0.10, 0.0, 0.10],
        [-0.05, -0.02, -0.01, -0.005],
        [0.01, 0.02, 0.03, 0.04],
        [0.0, 0.0, 0.0, 0.0],
        [-0.10, -0.10, 0.05, 0.05],
        [-0.40, 0.01, 0.02, 0.30, 0.50],
    ],
)
@pytest.mark.parametrize(
    "confidence",
    [0.50, 0.625, 0.80, 0.95, 0.99],
)
def test_empirical_risk_consistency(values, confidence):
    returns = np.asarray(values, dtype=np.float64)

    series = pd.Series(
        returns,
        index=pd.bdate_range(
            "2024-01-02",
            periods=len(returns),
        ),
    )

    analytics_var = calculate_historical_var(
        series,
        confidence,
    )

    analytics_es = calculate_expected_shortfall(
        series,
        confidence,
    )

    simulation_var = calculate_simulated_var(
        returns,
        confidence,
    )

    simulation_es = calculate_simulated_expected_shortfall(
        returns,
        confidence,
    )

    backtest_var, backtest_es, tail_count = _calculate_historical_tail_risk(
        returns,
        confidence,
    )

    assert simulation_var == pytest.approx(
        analytics_var,
        abs=1e-12,
    )

    assert backtest_var == pytest.approx(
        analytics_var,
        abs=1e-12,
    )

    assert simulation_es == pytest.approx(
        analytics_es,
        abs=1e-12,
    )

    assert backtest_es == pytest.approx(
        analytics_es,
        abs=1e-12,
    )

    assert tail_count == pytest.approx(len(returns) * (1.0 - confidence))

    assert backtest_es >= backtest_var - 1e-12


@pytest.mark.parametrize("seed", [42, 123, 2026])
def test_random_return_distribution(seed):
    generator = np.random.default_rng(seed)

    returns = generator.normal(
        loc=0.001,
        scale=0.025,
        size=1001,
    ).astype(np.float64)

    series = pd.Series(
        returns,
        index=pd.bdate_range(
            "2020-01-02",
            periods=len(returns),
        ),
    )

    confidence = 0.975

    var, es, _ = _calculate_historical_tail_risk(
        returns,
        confidence,
    )

    assert var == pytest.approx(calculate_historical_var(series, confidence))

    assert var == pytest.approx(calculate_simulated_var(returns, confidence))

    assert es == pytest.approx(calculate_expected_shortfall(series, confidence))

    assert es == pytest.approx(
        calculate_simulated_expected_shortfall(
            returns,
            confidence,
        )
    )


@pytest.mark.parametrize(
    "value",
    [-0.25, 0.0, 0.25],
)
def test_single_observation_consistency(value):
    returns = np.array(
        [value],
        dtype=np.float64,
    )

    var, es, tail_count = _calculate_historical_tail_risk(
        returns,
        0.95,
    )

    assert var == pytest.approx(-value)
    assert es == pytest.approx(-value)

    assert var == pytest.approx(calculate_simulated_var(returns, 0.95))

    assert es == pytest.approx(
        calculate_simulated_expected_shortfall(
            returns,
            0.95,
        )
    )

    assert tail_count == pytest.approx(0.05)


def test_fractional_tail_independent_calculation():
    returns = np.array(
        [-0.30, -0.15, -0.05, 0.10],
        dtype=np.float64,
    )

    confidence = 0.625

    # Worst 1.5 observations:
    # Entire 30% loss and half of the 15% loss.
    expected_es = (0.30 + 0.5 * 0.15) / 1.5

    var, es, tail_count = _calculate_historical_tail_risk(
        returns,
        confidence,
    )

    assert tail_count == pytest.approx(1.5)
    assert var == pytest.approx(0.15)
    assert es == pytest.approx(expected_es)

    assert calculate_simulated_expected_shortfall(
        returns,
        confidence,
    ) == pytest.approx(expected_es)


def test_input_arrays_are_not_modified():
    returns = np.array(
        [0.03, -0.10, 0.01, -0.04],
        dtype=np.float64,
    )

    original = returns.copy()

    calculate_simulated_var(returns)
    calculate_simulated_expected_shortfall(returns)
    _calculate_historical_tail_risk(returns, 0.95)

    np.testing.assert_array_equal(
        returns,
        original,
    )
