"""Foundation tests for historical strategy backtesting."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from quantscope.backtesting.config import (
    MAX_ASSETS,
    MAX_EXECUTION_DELAY,
    MAX_HISTORICAL_OBSERVATIONS,
    MAX_LOOKBACK,
    MAX_REBALANCE_EVENTS,
    BacktestConfig,
)
from quantscope.backtesting.exceptions import (
    BacktestCalculationError,
    BacktestConfigurationError,
    BacktestDataError,
    BacktestError,
    BacktestExecutionError,
    BacktestResourceError,
    BacktestStrategyError,
    BacktestValidationError,
    BacktestWindowError,
)
from quantscope.portfolio.constraints import PortfolioConstraints


class TestBacktestExceptions:
    @pytest.mark.parametrize(
        "error",
        [
            BacktestValidationError,
            BacktestConfigurationError,
            BacktestDataError,
            BacktestWindowError,
            BacktestStrategyError,
            BacktestExecutionError,
            BacktestCalculationError,
            BacktestResourceError,
        ],
    )
    def test_domain_exception_hierarchy(self, error):
        assert issubclass(error, BacktestError)

        with pytest.raises(BacktestError):
            raise error("Synthetic backtest error.")

    @pytest.mark.parametrize(
        "error",
        [
            BacktestConfigurationError,
            BacktestDataError,
            BacktestWindowError,
            BacktestResourceError,
        ],
    )
    def test_validation_exception_hierarchy(self, error):
        assert issubclass(
            error,
            BacktestValidationError,
        )

    def test_resource_error_hierarchy(self):
        assert issubclass(
            BacktestResourceError,
            BacktestConfigurationError,
        )


class TestDefaultBacktestConfig:
    def test_default_values(self):
        config = BacktestConfig()

        assert config.method == "equal_weight"
        assert config.initial_capital == 100_000.0
        assert config.window_type == "rolling"
        assert config.lookback == 252
        assert config.min_training_observations == 60
        assert config.rebalance_frequency == "monthly"
        assert config.transaction_cost_bps == 10.0
        assert config.charge_initial_allocation is True
        assert config.execution_delay == 1
        assert config.periods_per_year == 252
        assert config.annual_risk_free_rate == 0.0
        assert config.confidence_level == 0.95
        assert config.expected_return_method == "historical_mean"
        assert config.exponential_span == 60
        assert config.target_return is None
        assert config.price_field == "adjusted_close"

    def test_default_constraints(self):
        config = BacktestConfig()

        assert isinstance(
            config.constraints,
            PortfolioConstraints,
        )

        assert config.constraints.min_weight == 0.0
        assert config.constraints.max_weight == 1.0

    def test_default_transaction_cost_rate(self):
        assert BacktestConfig().transaction_cost_rate == (pytest.approx(0.001))

    def test_default_workload_requirements(self):
        config = BacktestConfig()

        assert config.minimum_price_observations == 63
        assert not config.requires_optimization
        assert not config.is_buy_and_hold

    def test_configuration_is_frozen(self):
        config = BacktestConfig()

        with pytest.raises(FrozenInstanceError):
            config.initial_capital = 50_000.0

    def test_configuration_replacement(self):
        original = BacktestConfig()

        modified = replace(
            original,
            initial_capital=25_000.0,
        )

        assert original.initial_capital == 100_000.0
        assert modified.initial_capital == 25_000.0

    def test_independent_constraint_instances(self):
        first = BacktestConfig()
        second = BacktestConfig()

        assert first.constraints is not second.constraints


class TestSupportedConfiguration:
    @pytest.mark.parametrize(
        "method",
        [
            "equal_weight",
            "custom_weight",
            "minimum_variance",
            "maximum_sharpe",
        ],
    )
    def test_supported_methods(self, method):
        config = BacktestConfig(method=method)

        assert config.method == method

    @pytest.mark.parametrize(
        "target",
        [-0.20, 0.0, 0.20, 1.50],
    )
    def test_target_return_method(self, target):
        config = BacktestConfig(
            method="target_return",
            target_return=target,
        )

        assert config.target_return == target
        assert config.requires_optimization

    @pytest.mark.parametrize(
        "method",
        [
            "minimum_variance",
            "maximum_sharpe",
        ],
    )
    def test_optimization_property(self, method):
        assert BacktestConfig(method=method).requires_optimization

    @pytest.mark.parametrize(
        "method",
        [
            "equal_weight",
            "custom_weight",
        ],
    )
    def test_nonoptimized_methods(self, method):
        assert not BacktestConfig(method=method).requires_optimization

    @pytest.mark.parametrize(
        "window",
        ["rolling", "expanding"],
    )
    def test_window_types(self, window):
        assert BacktestConfig(window_type=window).window_type == window

    @pytest.mark.parametrize(
        "frequency",
        [
            "daily",
            "weekly",
            "monthly",
            "quarterly",
            "yearly",
            "never",
        ],
    )
    def test_rebalance_frequencies(self, frequency):
        config = BacktestConfig(
            rebalance_frequency=frequency,
        )

        assert config.rebalance_frequency == frequency

        assert config.is_buy_and_hold == (frequency == "never")

    @pytest.mark.parametrize(
        "method",
        ["historical_mean", "exponential"],
    )
    def test_expected_return_methods(self, method):
        assert (
            BacktestConfig(
                expected_return_method=method,
            ).expected_return_method
            == method
        )

    @pytest.mark.parametrize(
        "field",
        ["close", "adjusted_close"],
    )
    def test_price_fields(self, field):
        assert BacktestConfig(price_field=field).price_field == field

    @pytest.mark.parametrize(
        ("bps", "expected"),
        [
            (0.0, 0.0),
            (1.0, 0.0001),
            (5.0, 0.0005),
            (10.0, 0.001),
            (25.0, 0.0025),
            (100.0, 0.01),
        ],
    )
    def test_transaction_cost_conversion(
        self,
        bps,
        expected,
    ):
        config = BacktestConfig(
            transaction_cost_bps=bps,
        )

        assert config.transaction_cost_rate == (pytest.approx(expected))

    def test_initial_allocation_cost_disabled(self):
        config = BacktestConfig(
            charge_initial_allocation=False,
        )

        assert config.charge_initial_allocation is False

    def test_custom_constraints(self):
        constraints = PortfolioConstraints(
            min_weight=0.05,
            max_weight=0.40,
        )

        config = BacktestConfig(
            constraints=constraints,
        )

        assert config.constraints == constraints

    def test_numpy_scalar_normalization(self):
        config = BacktestConfig(
            initial_capital=np.float64(50_000.0),
            lookback=np.int64(100),
            min_training_observations=np.int64(30),
            execution_delay=np.int64(2),
            transaction_cost_bps=np.float64(5.0),
            charge_initial_allocation=np.bool_(True),
        )

        assert type(config.initial_capital) is float
        assert type(config.lookback) is int
        assert type(config.min_training_observations) is int
        assert type(config.execution_delay) is int
        assert type(config.transaction_cost_bps) is float
        assert type(config.charge_initial_allocation) is bool


class TestInvalidConfiguration:
    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("method", "unknown"),
            ("method", None),
            ("method", 1),
            ("window_type", "unknown"),
            ("window_type", None),
            ("rebalance_frequency", "hourly"),
            ("rebalance_frequency", False),
            ("expected_return_method", "unknown"),
            ("price_field", "open"),
            ("price_field", []),
            ("initial_capital", 0.0),
            ("initial_capital", -1.0),
            ("initial_capital", np.nan),
            ("initial_capital", np.inf),
            ("initial_capital", -np.inf),
            ("initial_capital", True),
            ("initial_capital", np.bool_(False)),
            ("initial_capital", "1000"),
            ("initial_capital", None),
            ("initial_capital", 1 + 2j),
            ("initial_capital", 10**400),
            ("lookback", 0),
            ("lookback", 1),
            ("lookback", MAX_LOOKBACK + 1),
            ("lookback", 100.5),
            ("lookback", 252.0),
            ("lookback", True),
            ("lookback", np.bool_(True)),
            ("lookback", "252"),
            ("min_training_observations", 0),
            ("min_training_observations", 1),
            ("min_training_observations", 253),
            ("min_training_observations", True),
            ("min_training_observations", 60.5),
            ("execution_delay", 0),
            ("execution_delay", -1),
            ("execution_delay", MAX_EXECUTION_DELAY + 1),
            ("execution_delay", True),
            ("execution_delay", 1.0),
            ("periods_per_year", 0),
            ("periods_per_year", -1),
            ("periods_per_year", 1_000_001),
            ("periods_per_year", True),
            ("transaction_cost_bps", -1.0),
            ("transaction_cost_bps", 10_000.0),
            ("transaction_cost_bps", np.nan),
            ("transaction_cost_bps", np.inf),
            ("transaction_cost_bps", True),
            ("transaction_cost_bps", "10"),
            ("annual_risk_free_rate", -1.0),
            ("annual_risk_free_rate", -2.0),
            ("annual_risk_free_rate", np.nan),
            ("annual_risk_free_rate", np.inf),
            ("annual_risk_free_rate", True),
            ("confidence_level", 0.0),
            ("confidence_level", 1.0),
            ("confidence_level", -0.1),
            ("confidence_level", 1.1),
            ("confidence_level", np.nan),
            ("confidence_level", np.inf),
            ("confidence_level", True),
            ("exponential_span", 1),
            ("exponential_span", 0),
            ("exponential_span", MAX_LOOKBACK + 1),
            ("exponential_span", 20.5),
            ("exponential_span", True),
            ("constraints", None),
            ("constraints", {}),
            ("constraints", "default"),
            ("charge_initial_allocation", 1),
            ("charge_initial_allocation", "true"),
            ("charge_initial_allocation", None),
            ("target_return", 0.20),
        ],
    )
    def test_invalid_configuration_values(
        self,
        field,
        value,
    ):
        with pytest.raises(BacktestConfigurationError):
            BacktestConfig(**{field: value})

    def test_missing_optimization_target(self):
        with pytest.raises(
            BacktestConfigurationError,
            match="target_return is required",
        ):
            BacktestConfig(method="target_return")

    @pytest.mark.parametrize(
        "target",
        [np.nan, np.inf, -np.inf, True, "0.20"],
    )
    def test_invalid_optimization_target(
        self,
        target,
    ):
        with pytest.raises(BacktestConfigurationError):
            BacktestConfig(
                method="target_return",
                target_return=target,
            )

    def test_minimum_training_exceeds_lookback(self):
        with pytest.raises(
            BacktestConfigurationError,
            match="cannot exceed lookback",
        ):
            BacktestConfig(
                lookback=20,
                min_training_observations=30,
            )


class TestConfigurationBoundaries:
    def test_minimum_valid_window(self):
        config = BacktestConfig(
            lookback=2,
            min_training_observations=2,
        )

        assert config.minimum_price_observations == 5

    def test_maximum_valid_lookback(self):
        config = BacktestConfig(
            lookback=MAX_LOOKBACK,
            min_training_observations=MAX_LOOKBACK,
        )

        assert config.lookback == MAX_LOOKBACK

    def test_maximum_execution_delay(self):
        config = BacktestConfig(
            execution_delay=MAX_EXECUTION_DELAY,
        )

        assert config.minimum_price_observations == (60 + MAX_EXECUTION_DELAY + 2)

    def test_high_confidence_boundary(self):
        value = np.nextafter(1.0, 0.0)

        config = BacktestConfig(
            confidence_level=value,
        )

        assert config.confidence_level < 1.0

    def test_low_confidence_boundary(self):
        value = np.nextafter(0.0, 1.0)

        config = BacktestConfig(
            confidence_level=value,
        )

        assert config.confidence_level > 0.0

    def test_negative_risk_free_rate(self):
        config = BacktestConfig(
            annual_risk_free_rate=-0.05,
        )

        assert config.annual_risk_free_rate == -0.05

    def test_zero_transaction_costs(self):
        config = BacktestConfig(
            transaction_cost_bps=0.0,
        )

        assert config.transaction_cost_rate == 0.0


class TestHistoricalWorkloads:
    def test_default_market_workload(self):
        config = BacktestConfig()

        assert (
            config.validate_workload(
                15,
                1258,
            )
            == 18_870
        )

    def test_minimum_valid_workload(self):
        config = BacktestConfig()

        assert (
            config.validate_workload(
                1,
                config.minimum_price_observations,
            )
            == 63
        )

    def test_maximum_valid_workload(self):
        config = BacktestConfig()

        assert (
            config.validate_workload(
                MAX_ASSETS,
                MAX_HISTORICAL_OBSERVATIONS,
            )
            == 5_000_000
        )

    @pytest.mark.parametrize(
        ("assets", "observations"),
        [
            (0, 1258),
            (-1, 1258),
            (MAX_ASSETS + 1, 1258),
            (True, 1258),
            (1.0, 1258),
            ("15", 1258),
            (15, 0),
            (15, -1),
            (15, 62),
            (15, True),
            (15, 1258.0),
            (15, MAX_HISTORICAL_OBSERVATIONS + 1),
        ],
    )
    def test_invalid_historical_workload(
        self,
        assets,
        observations,
    ):
        with pytest.raises(BacktestConfigurationError):
            BacktestConfig().validate_workload(
                assets,
                observations,
            )

    def test_aggregate_workload_limit(
        self,
        monkeypatch,
    ):
        monkeypatch.setattr(
            "quantscope.backtesting.config.MAX_ASSET_OBSERVATIONS",
            1000,
        )

        with pytest.raises(BacktestResourceError):
            BacktestConfig().validate_workload(
                15,
                1258,
            )

    @pytest.mark.parametrize(
        "count",
        [1, 12, 252, MAX_REBALANCE_EVENTS],
    )
    def test_valid_rebalance_count(self, count):
        assert BacktestConfig().validate_rebalance_count(count) == count

    @pytest.mark.parametrize(
        "count",
        [0, -1, True, 1.0, MAX_REBALANCE_EVENTS + 1],
    )
    def test_invalid_rebalance_count(self, count):
        with pytest.raises(BacktestConfigurationError):
            BacktestConfig().validate_rebalance_count(count)

    def test_buy_and_hold_allocation_count(self):
        config = BacktestConfig(
            rebalance_frequency="never",
        )

        assert config.validate_rebalance_count(1) == 1

        with pytest.raises(BacktestConfigurationError):
            config.validate_rebalance_count(2)

    def test_optimization_workload(self):
        config = BacktestConfig(
            method="minimum_variance",
        )

        actual = config.validate_optimization_workload(
            asset_count=15,
            rebalance_count=36,
            maximum_training_observations=252,
        )

        assert actual == 2_041_200

    def test_optimization_workload_limit(self):
        config = BacktestConfig(
            method="maximum_sharpe",
        )

        with pytest.raises(
            BacktestResourceError,
            match="optimization workload",
        ):
            config.validate_optimization_workload(
                asset_count=100,
                rebalance_count=1000,
                maximum_training_observations=252,
            )

    def test_nonoptimized_workload(self):
        config = BacktestConfig()

        assert (
            config.validate_optimization_workload(
                asset_count=100,
                rebalance_count=1000,
                maximum_training_observations=252,
            )
            == 0
        )

    def test_invalid_optimization_training_size(self):
        config = BacktestConfig(
            method="minimum_variance",
        )

        with pytest.raises(BacktestConfigurationError):
            config.validate_optimization_workload(
                asset_count=15,
                rebalance_count=12,
                maximum_training_observations=59,
            )
