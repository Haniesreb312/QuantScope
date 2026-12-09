"""Reproducible random number generation for financial simulations."""

import numpy as np

from quantscope.simulation.config import MAX_RANDOM_SEED
from quantscope.simulation.exceptions import (
    SimulationValidationError,
)


def validate_seed(seed: int | None) -> int | None:
    """Validate and normalize a random seed."""
    if seed is None:
        return None

    if isinstance(seed, (bool, np.bool_)):
        raise SimulationValidationError("Random seed must be an integer or None.")

    if not isinstance(seed, (int, np.integer)):
        raise SimulationValidationError("Random seed must be an integer or None.")

    validated = int(seed)

    if not 0 <= validated <= MAX_RANDOM_SEED:
        raise SimulationValidationError(f"Random seed must be between zero and {MAX_RANDOM_SEED}.")

    return validated


def create_random_generator(
    seed: int | None = None,
) -> np.random.Generator:
    """Create an independent PCG64 random number generator."""
    validated_seed = validate_seed(seed)

    return np.random.Generator(np.random.PCG64(validated_seed))


def validate_random_generator(
    generator: np.random.Generator,
) -> np.random.Generator:
    """Validate an existing NumPy random generator."""
    if not isinstance(generator, np.random.Generator):
        raise SimulationValidationError("Expected a NumPy random Generator instance.")

    return generator


def spawn_random_generators(
    seed: int | None,
    count: int,
) -> tuple[np.random.Generator, ...]:
    """Create independently spawned random number streams."""
    validated_seed = validate_seed(seed)

    if isinstance(count, (bool, np.bool_)):
        raise SimulationValidationError("Generator count must be an integer.")

    if not isinstance(count, (int, np.integer)):
        raise SimulationValidationError("Generator count must be an integer.")

    validated_count = int(count)

    if not 1 <= validated_count <= 10_000:
        raise SimulationValidationError("Generator count must be between 1 and 10000.")

    sequence = np.random.SeedSequence(validated_seed)

    return tuple(
        np.random.Generator(np.random.PCG64(child)) for child in sequence.spawn(validated_count)
    )
