"""Chronological rebalancing schedules for historical backtesting."""

from dataclasses import dataclass

import pandas as pd

from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.validation import (
    validate_backtest_config,
    validate_historical_index,
)
from quantscope.backtesting.windows import first_signal_position

PERIOD_FREQUENCIES = {
    "weekly": "W-SUN",
    "monthly": "M",
    "quarterly": "Q-DEC",
    "yearly": "Y-DEC",
}


@dataclass(frozen=True, slots=True)
class RebalanceEvent:
    """One historical allocation signal and its delayed execution."""

    signal_position: int
    execution_position: int

    signal_date: pd.Timestamp
    execution_date: pd.Timestamp

    is_initial: bool = False

    @property
    def execution_delay(self) -> int:
        """Return the delay measured in observed price positions."""
        return self.execution_position - self.signal_position

    @property
    def first_evaluation_position(self) -> int:
        """Return the ending position of the first new allocation return."""
        return self.execution_position + 1


@dataclass(frozen=True, slots=True)
class RebalanceSchedule:
    """Immutable collection of ordered historical allocation events."""

    frequency: str
    events: tuple[RebalanceEvent, ...]
    observation_count: int

    @property
    def event_count(self) -> int:
        """Return the total number of allocation events."""
        return len(self.events)

    @property
    def rebalance_count(self) -> int:
        """Return the number of events after the initial allocation."""
        return len(self.events) - 1

    @property
    def initial_event(self) -> RebalanceEvent:
        """Return the initial portfolio allocation event."""
        return self.events[0]

    @property
    def final_event(self) -> RebalanceEvent:
        """Return the final scheduled allocation event."""
        return self.events[-1]

    @property
    def signal_positions(self) -> tuple[int, ...]:
        """Return all historical signal positions."""
        return tuple(event.signal_position for event in self.events)

    @property
    def execution_positions(self) -> tuple[int, ...]:
        """Return all historical execution positions."""
        return tuple(event.execution_position for event in self.events)

    @property
    def signal_dates(self) -> pd.DatetimeIndex:
        """Return all historical signal dates."""
        return pd.DatetimeIndex(
            [event.signal_date for event in self.events],
            name="signal_date",
        )

    @property
    def execution_dates(self) -> pd.DatetimeIndex:
        """Return all historical execution dates."""
        return pd.DatetimeIndex(
            [event.execution_date for event in self.events],
            name="execution_date",
        )

    @property
    def evaluation_return_count(self) -> int:
        """Return the number of returns after initial execution."""
        return self.observation_count - self.initial_event.execution_position - 1

    def to_frame(self) -> pd.DataFrame:
        """Return an independent tabular representation."""
        return pd.DataFrame(
            {
                "signal_position": [event.signal_position for event in self.events],
                "execution_position": [event.execution_position for event in self.events],
                "signal_date": [event.signal_date for event in self.events],
                "execution_date": [event.execution_date for event in self.events],
                "execution_delay": [event.execution_delay for event in self.events],
                "is_initial": [event.is_initial for event in self.events],
            }
        )


def _generate_signal_positions(
    index: pd.DatetimeIndex,
    config: BacktestConfig,
) -> list[int]:
    """Generate causal signal positions from observed calendar periods."""
    first = first_signal_position(config)

    last = len(index) - config.execution_delay - 2

    positions = [first]

    if config.rebalance_frequency == "never":
        return positions

    if config.rebalance_frequency == "daily":
        return list(range(first, last + 1))

    periods = index.to_period(PERIOD_FREQUENCIES[config.rebalance_frequency])

    for position in range(first + 1, last + 1):
        if periods[position] != periods[position - 1]:
            positions.append(position)

    return positions


def build_rebalance_schedule(
    index: pd.DatetimeIndex,
    config: BacktestConfig,
) -> RebalanceSchedule:
    """Construct a deterministic historical rebalancing schedule.

    The initial allocation uses the earliest eligible signal.

    Subsequent signals occur on every eligible observation or
    the first observed trading day of a new calendar period.

    Execution occurs after the configured observation delay.
    Every execution must leave at least one subsequent return.

    The number of allocation events is validated before event
    objects are constructed.
    """
    config = validate_backtest_config(config)

    index = validate_historical_index(
        index,
        min_observations=config.minimum_price_observations,
    )

    config.validate_workload(
        asset_count=1,
        observation_count=len(index),
    )

    positions = _generate_signal_positions(
        index,
        config,
    )

    config.validate_rebalance_count(len(positions))

    events = tuple(
        RebalanceEvent(
            signal_position=signal,
            execution_position=(signal + config.execution_delay),
            signal_date=index[signal],
            execution_date=index[signal + config.execution_delay],
            is_initial=(number == 0),
        )
        for number, signal in enumerate(positions)
    )

    return RebalanceSchedule(
        frequency=config.rebalance_frequency,
        events=events,
        observation_count=len(index),
    )
