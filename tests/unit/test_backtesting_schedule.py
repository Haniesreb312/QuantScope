"""Tests for causal historical rebalancing schedules."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pandas as pd
import pytest

from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.exceptions import (
    BacktestConfigurationError,
    BacktestDataError,
)
from quantscope.backtesting.schedule import (
    RebalanceEvent,
    RebalanceSchedule,
    build_rebalance_schedule,
)
from quantscope.backtesting.windows import build_estimation_window


@pytest.fixture
def config():
    return BacktestConfig(
        lookback=10,
        min_training_observations=3,
        execution_delay=1,
    )


@pytest.fixture
def index():
    return pd.bdate_range(
        "2023-12-20",
        "2025-02-14",
    )


@pytest.fixture
def short_index():
    return pd.DatetimeIndex(
        [
            "2024-01-02",
            "2024-01-03",
            "2024-01-04",
            "2024-01-05",
            "2024-01-08",
            "2024-01-09",
            "2024-01-12",
            "2024-01-16",
            "2024-01-17",
            "2024-01-31",
            "2024-02-01",
            "2024-02-02",
            "2024-02-05",
            "2024-02-06",
            "2024-02-07",
        ]
    )


class TestScheduleTypes:
    def test_schedule_type(self, index, config):
        result = build_rebalance_schedule(index, config)

        assert isinstance(result, RebalanceSchedule)

    def test_event_type(self, index, config):
        result = build_rebalance_schedule(index, config)

        assert isinstance(
            result.initial_event,
            RebalanceEvent,
        )

    def test_schedule_is_immutable(self, index, config):
        schedule = build_rebalance_schedule(index, config)

        with pytest.raises(FrozenInstanceError):
            schedule.frequency = "daily"

    def test_event_is_immutable(self, index, config):
        schedule = build_rebalance_schedule(index, config)

        with pytest.raises(FrozenInstanceError):
            schedule.initial_event.signal_position = 10

    def test_events_are_tuple(self, index, config):
        schedule = build_rebalance_schedule(index, config)

        assert isinstance(schedule.events, tuple)

    def test_observation_count(self, index, config):
        schedule = build_rebalance_schedule(index, config)

        assert schedule.observation_count == len(index)


class TestInitialAllocation:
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
    def test_initial_signal(self, index, config, frequency):
        current = replace(
            config,
            rebalance_frequency=frequency,
        )

        schedule = build_rebalance_schedule(index, current)

        assert schedule.initial_event.signal_position == 3
        assert schedule.initial_event.execution_position == 4

        assert schedule.initial_event.signal_date == index[3]
        assert schedule.initial_event.execution_date == index[4]

        assert schedule.initial_event.is_initial

    def test_only_first_event_is_initial(self, index, config):
        schedule = build_rebalance_schedule(index, config)

        assert sum(event.is_initial for event in schedule.events) == 1

    def test_initial_evaluation_position(self, index, config):
        schedule = build_rebalance_schedule(index, config)

        assert schedule.initial_event.first_evaluation_position == 5

    def test_evaluation_return_count(self, index, config):
        schedule = build_rebalance_schedule(index, config)

        assert schedule.evaluation_return_count == (len(index) - 5)

    def test_default_initial_allocation(self, index):
        schedule = build_rebalance_schedule(
            index,
            BacktestConfig(),
        )

        assert schedule.initial_event.signal_position == 60
        assert schedule.initial_event.execution_position == 61


class TestDailySchedule:
    def test_daily_signal_positions(self, short_index, config):
        current = replace(
            config,
            rebalance_frequency="daily",
        )

        schedule = build_rebalance_schedule(
            short_index,
            current,
        )

        expected = tuple(range(3, len(short_index) - 2))

        assert schedule.signal_positions == expected

    def test_daily_execution_positions(self, short_index, config):
        current = replace(
            config,
            rebalance_frequency="daily",
        )

        schedule = build_rebalance_schedule(
            short_index,
            current,
        )

        assert schedule.execution_positions == tuple(
            position + 1 for position in schedule.signal_positions
        )

    def test_daily_count(self, short_index, config):
        schedule = build_rebalance_schedule(
            short_index,
            replace(config, rebalance_frequency="daily"),
        )

        assert schedule.event_count == 10
        assert schedule.rebalance_count == 9

    def test_daily_final_execution(self, short_index, config):
        schedule = build_rebalance_schedule(
            short_index,
            replace(config, rebalance_frequency="daily"),
        )

        assert schedule.final_event.execution_position == len(short_index) - 2

        assert schedule.final_event.first_evaluation_position == len(short_index) - 1


class TestCalendarSchedules:
    def test_weekly_schedule(self, short_index, config):
        schedule = build_rebalance_schedule(
            short_index,
            replace(config, rebalance_frequency="weekly"),
        )

        assert schedule.signal_positions == (
            3,
            4,
            7,
            9,
            12,
        )

    def test_monthly_schedule(self, short_index, config):
        schedule = build_rebalance_schedule(
            short_index,
            replace(config, rebalance_frequency="monthly"),
        )

        assert schedule.signal_positions == (3, 10)

        assert schedule.events[1].signal_date == pd.Timestamp("2024-02-01")

    def test_quarterly_schedule(self, index, config):
        schedule = build_rebalance_schedule(
            index,
            replace(config, rebalance_frequency="quarterly"),
        )

        expected = [
            index[3],
            pd.Timestamp("2024-01-01"),
            pd.Timestamp("2024-04-01"),
            pd.Timestamp("2024-07-01"),
            pd.Timestamp("2024-10-01"),
            pd.Timestamp("2025-01-01"),
        ]

        assert schedule.signal_dates.tolist() == expected

    def test_yearly_schedule(self, index, config):
        schedule = build_rebalance_schedule(
            index,
            replace(config, rebalance_frequency="yearly"),
        )

        assert schedule.signal_dates.tolist() == [
            index[3],
            pd.Timestamp("2024-01-01"),
            pd.Timestamp("2025-01-01"),
        ]

    def test_monthly_period_boundaries(self, index, config):
        schedule = build_rebalance_schedule(index, config)

        for event in schedule.events[1:]:
            position = event.signal_position

            previous = index[position - 1]
            current = index[position]

            assert previous.to_period("M") != current.to_period("M")

    def test_weekly_period_boundaries(self, index, config):
        schedule = build_rebalance_schedule(
            index,
            replace(config, rebalance_frequency="weekly"),
        )

        for event in schedule.events[1:]:
            position = event.signal_position

            assert index[position].to_period("W-SUN") != index[position - 1].to_period("W-SUN")

    def test_missing_first_calendar_day(self, config):
        dates = pd.DatetimeIndex(
            [
                "2024-01-25",
                "2024-01-26",
                "2024-01-29",
                "2024-01-30",
                "2024-01-31",
                "2024-02-05",
                "2024-02-06",
                "2024-02-07",
            ]
        )

        schedule = build_rebalance_schedule(dates, config)

        assert schedule.events[1].signal_date == pd.Timestamp("2024-02-05")

        assert schedule.events[1].execution_date == pd.Timestamp("2024-02-06")

    def test_no_duplicate_initial_period_signal(
        self,
        short_index,
        config,
    ):
        schedule = build_rebalance_schedule(
            short_index,
            config,
        )

        january_events = [event for event in schedule.events if event.signal_date.month == 1]

        assert len(january_events) == 1


class TestBuyAndHoldSchedule:
    def test_single_allocation(self, index, config):
        schedule = build_rebalance_schedule(
            index,
            replace(config, rebalance_frequency="never"),
        )

        assert schedule.event_count == 1
        assert schedule.rebalance_count == 0

    def test_initial_equals_final_event(self, index, config):
        schedule = build_rebalance_schedule(
            index,
            replace(config, rebalance_frequency="never"),
        )

        assert schedule.initial_event == schedule.final_event

    def test_full_holding_period(self, index, config):
        schedule = build_rebalance_schedule(
            index,
            replace(config, rebalance_frequency="never"),
        )

        assert schedule.evaluation_return_count == (len(index) - 5)


class TestDelayedExecution:
    @pytest.mark.parametrize("delay", [1, 2, 3, 5, 10])
    def test_execution_delay(self, index, config, delay):
        schedule = build_rebalance_schedule(
            index,
            replace(config, execution_delay=delay),
        )

        for event in schedule.events:
            assert event.execution_delay == delay

            assert event.execution_position == (event.signal_position + delay)

            assert event.signal_date < event.execution_date

    def test_weekend_execution(self, short_index, config):
        schedule = build_rebalance_schedule(
            short_index,
            config,
        )

        assert schedule.initial_event.signal_date == pd.Timestamp("2024-01-05")

        assert schedule.initial_event.execution_date == pd.Timestamp("2024-01-08")

    def test_multiple_pending_daily_signals(self, index, config):
        schedule = build_rebalance_schedule(
            index,
            replace(
                config,
                rebalance_frequency="daily",
                execution_delay=3,
            ),
        )

        assert schedule.events[1].signal_position < (schedule.events[0].execution_position)

        assert schedule.execution_positions == tuple(sorted(set(schedule.execution_positions)))

    def test_delay_excludes_terminal_execution(self, index, config):
        schedule = build_rebalance_schedule(
            index,
            replace(
                config,
                rebalance_frequency="daily",
                execution_delay=5,
            ),
        )

        assert schedule.final_event.signal_position == (len(index) - 7)

        assert schedule.final_event.execution_position == (len(index) - 2)


class TestChronologicalInvariants:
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
    def test_strictly_increasing_events(
        self,
        index,
        config,
        frequency,
    ):
        schedule = build_rebalance_schedule(
            index,
            replace(config, rebalance_frequency=frequency),
        )

        signals = schedule.signal_positions
        executions = schedule.execution_positions

        assert signals == tuple(sorted(set(signals)))
        assert executions == tuple(sorted(set(executions)))

        for event in schedule.events:
            assert event.signal_position < event.execution_position
            assert event.execution_position < len(index) - 1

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
    def test_estimation_window_consistency(
        self,
        index,
        config,
        frequency,
    ):
        current = replace(
            config,
            rebalance_frequency=frequency,
        )

        schedule = build_rebalance_schedule(index, current)

        for event in schedule.events:
            window = build_estimation_window(
                index,
                event.signal_position,
                current,
            )

            assert window.signal_date == event.signal_date
            assert window.execution_date == event.execution_date

            assert window.execution_position == event.execution_position

            assert window.training_end_position == event.signal_position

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
    def test_appending_future_dates_preserves_existing_events(
        self,
        index,
        config,
        frequency,
    ):
        current = replace(
            config,
            rebalance_frequency=frequency,
        )

        prefix = index[:150]

        earlier = build_rebalance_schedule(
            prefix,
            current,
        )

        complete = build_rebalance_schedule(
            index,
            current,
        )

        assert complete.events[: earlier.event_count] == earlier.events

    def test_repeatability(self, index, config):
        first = build_rebalance_schedule(index, config)
        second = build_rebalance_schedule(index, config)

        assert first == second


class TestScheduleRepresentation:
    def test_signal_date_index(self, index, config):
        schedule = build_rebalance_schedule(index, config)

        assert isinstance(
            schedule.signal_dates,
            pd.DatetimeIndex,
        )

        assert schedule.signal_dates.name == "signal_date"

    def test_execution_date_index(self, index, config):
        schedule = build_rebalance_schedule(index, config)

        assert isinstance(
            schedule.execution_dates,
            pd.DatetimeIndex,
        )

        assert schedule.execution_dates.name == "execution_date"

    def test_dataframe_columns(self, index, config):
        schedule = build_rebalance_schedule(index, config)

        frame = schedule.to_frame()

        assert frame.columns.tolist() == [
            "signal_position",
            "execution_position",
            "signal_date",
            "execution_date",
            "execution_delay",
            "is_initial",
        ]

    def test_dataframe_event_count(self, index, config):
        schedule = build_rebalance_schedule(index, config)

        assert len(schedule.to_frame()) == schedule.event_count

    def test_dataframe_positions(self, index, config):
        schedule = build_rebalance_schedule(index, config)

        frame = schedule.to_frame()

        np.testing.assert_array_equal(
            frame["signal_position"].to_numpy(),
            schedule.signal_positions,
        )

        np.testing.assert_array_equal(
            frame["execution_position"].to_numpy(),
            schedule.execution_positions,
        )

    def test_dataframe_is_independent(self, index, config):
        schedule = build_rebalance_schedule(index, config)

        frame = schedule.to_frame()
        frame.loc[0, "signal_position"] = 999

        assert schedule.initial_event.signal_position == 3


class TestScheduleValidation:
    @pytest.mark.parametrize(
        "index",
        [
            None,
            pd.RangeIndex(100),
            pd.DatetimeIndex([]),
            pd.bdate_range("2024-01-01", periods=5),
            pd.bdate_range("2024-01-01", periods=20)[::-1],
            pd.date_range("2024-01-01", periods=20, tz="UTC"),
        ],
    )
    def test_invalid_index(self, index, config):
        with pytest.raises(BacktestDataError):
            build_rebalance_schedule(index, config)

    def test_invalid_config(self, index):
        with pytest.raises(BacktestConfigurationError):
            build_rebalance_schedule(index, None)

    def test_exact_minimum_history(self, config):
        dates = pd.bdate_range(
            "2024-01-01",
            periods=config.minimum_price_observations,
        )

        schedule = build_rebalance_schedule(dates, config)

        assert schedule.event_count == 1
        assert schedule.evaluation_return_count == 1

    def test_rebalance_event_limit(self, config, monkeypatch):
        monkeypatch.setattr(
            "quantscope.backtesting.config.MAX_REBALANCE_EVENTS",
            5,
        )

        dates = pd.bdate_range(
            "2024-01-01",
            periods=20,
        )

        current = replace(
            config,
            rebalance_frequency="daily",
        )

        with pytest.raises(BacktestConfigurationError):
            build_rebalance_schedule(dates, current)

    def test_historical_observation_limit(
        self,
        config,
        monkeypatch,
    ):
        monkeypatch.setattr(
            "quantscope.backtesting.config.MAX_HISTORICAL_OBSERVATIONS",
            10,
        )

        dates = pd.bdate_range(
            "2024-01-01",
            periods=20,
        )

        with pytest.raises(BacktestConfigurationError):
            build_rebalance_schedule(dates, config)
