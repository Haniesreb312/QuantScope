"""Unit tests for simulation configuration and random generation."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from quantscope.simulation.config import (
    MAX_ASSET_SIMULATION_VALUES,
    MAX_BATCH_ASSET_VALUES,
    MAX_RANDOM_SEED,
    MAX_WEALTH_VALUES,
    SimulationConfig,
)
from quantscope.simulation.exceptions import (
    SimulationCalculationError,
    SimulationCalibrationError,
    SimulationConfigurationError,
    SimulationError,
    SimulationResourceError,
    SimulationValidationError,
)
from quantscope.simulation.random import (
    create_random_generator,
    spawn_random_generators,
    validate_random_generator,
    validate_seed,
)


class TestSimulationExceptions:
    @pytest.mark.parametrize(
        "exception_type",
        [
            SimulationValidationError,
            SimulationConfigurationError,
            SimulationResourceError,
            SimulationCalculationError,
            SimulationCalibrationError,
        ],
    )
    def test_base_exception(self, exception_type):
        assert issubclass(exception_type, SimulationError)

    def test_configuration_hierarchy(self):
        assert issubclass(
            SimulationConfigurationError,
            SimulationValidationError,
        )

    def test_resource_hierarchy(self):
        assert issubclass(
            SimulationResourceError,
            SimulationConfigurationError,
        )

    def test_exception_message(self):
        error = SimulationCalculationError("Invalid simulation result.")

        assert str(error) == "Invalid simulation result."


class TestSimulationConfig:
    def test_default_configuration(self):
        config = SimulationConfig()

        assert config.method == "gbm"
        assert config.strategy == "constant_weight"
        assert config.num_simulations == 10_000
        assert config.horizon == 252
        assert config.periods_per_year == 252
        assert config.initial_capital == 100_000.0
        assert config.confidence_level == 0.95
        assert config.target_return == 0.0
        assert config.seed == 42
        assert config.batch_size == 1_000
        assert config.price_field == "adjusted_close"

    def test_custom_configuration(self):
        config = SimulationConfig(
            method="historical_bootstrap",
            strategy="buy_and_hold",
            num_simulations=2_000,
            horizon=126,
            periods_per_year=252,
            initial_capital=25_000,
            confidence_level=0.99,
            target_return=0.10,
            seed=123,
            batch_size=500,
            price_field="close",
        )

        assert config.method == "historical_bootstrap"
        assert config.strategy == "buy_and_hold"
        assert config.num_simulations == 2_000
        assert config.horizon == 126
        assert config.horizon_years == pytest.approx(0.5)
        assert config.initial_capital == 25_000.0
        assert config.target_return == pytest.approx(0.10)
        assert config.confidence_level == 0.99
        assert config.seed == 123
        assert config.batch_size == 500
        assert config.price_field == "close"

    def test_immutable_configuration(self):
        config = SimulationConfig()

        with pytest.raises(FrozenInstanceError):
            config.horizon = 126

    def test_configuration_replace(self):
        original = SimulationConfig()

        updated = replace(
            original,
            horizon=126,
            seed=123,
        )

        assert original.horizon == 252
        assert original.seed == 42
        assert updated.horizon == 126
        assert updated.seed == 123

    def test_numpy_scalar_configuration(self):
        config = SimulationConfig(
            num_simulations=np.int64(100),
            horizon=np.int32(20),
            initial_capital=np.float64(5000.0),
            confidence_level=np.float64(0.95),
            seed=np.int64(7),
        )

        assert type(config.num_simulations) is int
        assert type(config.horizon) is int
        assert type(config.initial_capital) is float
        assert type(config.confidence_level) is float
        assert type(config.seed) is int

    def test_unseeded_configuration(self):
        config = SimulationConfig(seed=None)

        assert config.seed is None

    def test_zero_seed(self):
        config = SimulationConfig(seed=0)

        assert config.seed == 0

    def test_maximum_seed(self):
        config = SimulationConfig(seed=MAX_RANDOM_SEED)

        assert config.seed == MAX_RANDOM_SEED

    def test_negative_target_return(self):
        config = SimulationConfig(target_return=-0.25)

        assert config.target_return == -0.25

    def test_total_loss_target(self):
        config = SimulationConfig(target_return=-1.0)

        assert config.target_return == -1.0

    def test_horizon_years(self):
        config = SimulationConfig(
            num_simulations=100,
            horizon=504,
        )

        assert config.horizon_years == pytest.approx(2.0)

    def test_wealth_shape(self):
        config = SimulationConfig()

        assert config.wealth_shape == (10_000, 253)

    def test_wealth_value_count(self):
        config = SimulationConfig()

        assert config.wealth_value_count == 2_530_000

    def test_wealth_memory(self):
        config = SimulationConfig()

        assert config.wealth_memory_bytes == 20_240_000

    @pytest.mark.parametrize(
        "parameters",
        [
            {"method": "unknown"},
            {"method": None},
            {"method": ["gbm"]},
            {"strategy": "unknown"},
            {"strategy": None},
            {"price_field": "open"},
            {"price_field": None},
            {"num_simulations": 0},
            {"num_simulations": -1},
            {"num_simulations": 100_001},
            {"num_simulations": 10.5},
            {"num_simulations": True},
            {"num_simulations": np.bool_(True)},
            {"num_simulations": "1000"},
            {"horizon": 0},
            {"horizon": -1},
            {"horizon": 2_521},
            {"horizon": 252.0},
            {"horizon": False},
            {"periods_per_year": 0},
            {"periods_per_year": -1},
            {"periods_per_year": 1.5},
            {"periods_per_year": 1_000_001},
            {"batch_size": 0},
            {"batch_size": -1},
            {"batch_size": 10_001},
            {"batch_size": 10.5},
            {"batch_size": True},
            {"initial_capital": 0.0},
            {"initial_capital": -1.0},
            {"initial_capital": float("nan")},
            {"initial_capital": float("inf")},
            {"initial_capital": float("-inf")},
            {"initial_capital": True},
            {"initial_capital": np.bool_(True)},
            {"initial_capital": "10000"},
            {"initial_capital": complex(1, 2)},
            {"initial_capital": 10**400},
            {"confidence_level": 0.0},
            {"confidence_level": 1.0},
            {"confidence_level": -0.1},
            {"confidence_level": 1.1},
            {"confidence_level": float("nan")},
            {"confidence_level": float("inf")},
            {"confidence_level": True},
            {"target_return": -1.01},
            {"target_return": float("nan")},
            {"target_return": float("inf")},
            {"target_return": "0.10"},
            {"target_return": False},
            {"seed": -1},
            {"seed": MAX_RANDOM_SEED + 1},
            {"seed": 42.0},
            {"seed": True},
            {"seed": "42"},
        ],
    )
    def test_invalid_configuration(self, parameters):
        with pytest.raises(SimulationConfigurationError):
            SimulationConfig(**parameters)


class TestSimulationResources:
    def test_wealth_storage_limit(self):
        with pytest.raises(SimulationResourceError):
            SimulationConfig(
                num_simulations=100_000,
                horizon=252,
            )

    def test_exact_wealth_storage_limit(self):
        config = SimulationConfig(
            num_simulations=100_000,
            horizon=49,
        )

        assert config.wealth_value_count == MAX_WEALTH_VALUES

    def test_default_asset_count(self):
        config = SimulationConfig()

        assert config.validate_asset_count(15) == 15

    def test_numpy_asset_count(self):
        config = SimulationConfig()

        assert config.validate_asset_count(np.int64(15)) == 15

    @pytest.mark.parametrize(
        "asset_count",
        [
            0,
            -1,
            101,
            1.5,
            15.0,
            True,
            np.bool_(False),
            "15",
            None,
        ],
    )
    def test_invalid_asset_count(self, asset_count):
        config = SimulationConfig()

        with pytest.raises(SimulationConfigurationError):
            config.validate_asset_count(asset_count)

    def test_asset_workload_limit(self):
        config = SimulationConfig()

        assert config.num_simulations * config.horizon * 100 > MAX_ASSET_SIMULATION_VALUES

        with pytest.raises(SimulationResourceError):
            config.validate_asset_count(100)

    def test_exact_asset_workload_limit(self):
        config = SimulationConfig(
            num_simulations=10_000,
            horizon=100,
        )

        assert config.num_simulations * config.horizon * 100 == MAX_ASSET_SIMULATION_VALUES

        assert config.validate_asset_count(100) == 100

    def test_single_asset_batch_size(self):
        config = SimulationConfig()

        assert config.effective_batch_size(1) == 1_000

    def test_multi_asset_batch_reduction(self):
        config = SimulationConfig()

        batch_size = config.effective_batch_size(15)

        assert batch_size == 529
        assert batch_size * config.horizon * 15 <= MAX_BATCH_ASSET_VALUES

    def test_batch_capped_by_simulation_count(self):
        config = SimulationConfig(
            num_simulations=20,
            batch_size=1_000,
        )

        assert config.effective_batch_size(1) == 20

    def test_small_requested_batch(self):
        config = SimulationConfig(batch_size=10)

        assert config.effective_batch_size(15) == 10

    def test_batch_memory_estimation(self):
        config = SimulationConfig()

        expected = 529 * 252 * 15 * 8

        assert config.estimate_batch_memory_bytes(15) == expected

    def test_batch_workload_rejected(self):
        config = SimulationConfig()

        with pytest.raises(SimulationResourceError):
            config.effective_batch_size(100)

    def test_single_path_configuration(self):
        config = SimulationConfig(
            num_simulations=1,
            horizon=1,
            batch_size=1,
        )

        assert config.wealth_shape == (1, 2)
        assert config.effective_batch_size(1) == 1
        assert config.wealth_memory_bytes == 16


class TestSeedValidation:
    @pytest.mark.parametrize(
        "seed",
        [0, 1, 42, MAX_RANDOM_SEED],
    )
    def test_valid_seed(self, seed):
        assert validate_seed(seed) == seed

    def test_none_seed(self):
        assert validate_seed(None) is None

    def test_numpy_integer_seed(self):
        result = validate_seed(np.int64(42))

        assert result == 42
        assert type(result) is int

    @pytest.mark.parametrize(
        "seed",
        [
            -1,
            MAX_RANDOM_SEED + 1,
            42.0,
            1.5,
            True,
            np.bool_(False),
            "42",
            float("nan"),
            float("inf"),
        ],
    )
    def test_invalid_seed(self, seed):
        with pytest.raises(SimulationValidationError):
            validate_seed(seed)


class TestRandomGenerator:
    def test_generator_type(self):
        generator = create_random_generator(42)

        assert isinstance(generator, np.random.Generator)

    def test_bit_generator_type(self):
        generator = create_random_generator(42)

        assert isinstance(
            generator.bit_generator,
            np.random.PCG64,
        )

    def test_seed_reproducibility(self):
        first = create_random_generator(42)
        second = create_random_generator(42)

        np.testing.assert_array_equal(
            first.standard_normal(1_000),
            second.standard_normal(1_000),
        )

    def test_different_seeds(self):
        first = create_random_generator(42)
        second = create_random_generator(123)

        assert not np.array_equal(
            first.standard_normal(100),
            second.standard_normal(100),
        )

    def test_generator_without_seed(self):
        generator = create_random_generator()

        result = generator.standard_normal(10)

        assert result.shape == (10,)
        assert np.isfinite(result).all()

    def test_generator_state_advances(self):
        generator = create_random_generator(42)

        first = generator.standard_normal(100)
        second = generator.standard_normal(100)

        assert not np.array_equal(first, second)

    def test_known_seed_reference(self):
        generator = create_random_generator(42)

        expected = np.array(
            [
                0.30471708,
                -1.03998411,
                0.75045120,
                0.94056472,
                -1.95103519,
            ]
        )

        np.testing.assert_allclose(
            generator.standard_normal(5),
            expected,
            atol=1e-8,
            rtol=0.0,
        )

    def test_standard_normal_distribution(self):
        generator = create_random_generator(42)

        samples = generator.standard_normal(100_000)

        assert abs(samples.mean()) < 0.02
        assert abs(samples.std(ddof=1) - 1.0) < 0.02

    def test_global_random_state_unchanged(self):
        before = np.random.get_state()

        create_random_generator(42).standard_normal(100)

        after = np.random.get_state()

        assert before[0] == after[0]

        np.testing.assert_array_equal(
            before[1],
            after[1],
        )

        assert before[2:] == after[2:]

    def test_validate_existing_generator(self):
        generator = create_random_generator(42)

        assert validate_random_generator(generator) is generator

    @pytest.mark.parametrize(
        "generator",
        [
            None,
            42,
            "generator",
            np.random.RandomState(42),
            np.random.PCG64(42),
        ],
    )
    def test_invalid_generator(self, generator):
        with pytest.raises(SimulationValidationError):
            validate_random_generator(generator)


class TestSpawnedGenerators:
    def test_spawn_count(self):
        generators = spawn_random_generators(
            seed=42,
            count=5,
        )

        assert isinstance(generators, tuple)
        assert len(generators) == 5

        assert all(isinstance(generator, np.random.Generator) for generator in generators)

    def test_spawn_reproducibility(self):
        first = spawn_random_generators(42, 3)
        second = spawn_random_generators(42, 3)

        for first_rng, second_rng in zip(
            first,
            second,
            strict=True,
        ):
            np.testing.assert_array_equal(
                first_rng.standard_normal(100),
                second_rng.standard_normal(100),
            )

    def test_distinct_streams(self):
        generators = spawn_random_generators(42, 3)

        samples = [generator.standard_normal(100) for generator in generators]

        assert not np.array_equal(samples[0], samples[1])
        assert not np.array_equal(samples[0], samples[2])
        assert not np.array_equal(samples[1], samples[2])

    def test_numpy_generator_count(self):
        generators = spawn_random_generators(
            42,
            np.int64(2),
        )

        assert len(generators) == 2

    def test_unseeded_streams(self):
        generators = spawn_random_generators(
            None,
            2,
        )

        assert len(generators) == 2

    def test_single_stream(self):
        generators = spawn_random_generators(42, 1)

        assert len(generators) == 1

    @pytest.mark.parametrize(
        "count",
        [
            0,
            -1,
            10_001,
            True,
            np.bool_(False),
            1.5,
            "2",
            None,
        ],
    )
    def test_invalid_generator_count(self, count):
        with pytest.raises(SimulationValidationError):
            spawn_random_generators(42, count)
