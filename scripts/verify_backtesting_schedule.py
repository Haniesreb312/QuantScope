"""Verify historical rebalancing schedules using PostgreSQL market data."""

from dataclasses import replace
from datetime import date
from time import perf_counter

from quantscope.analytics.market_data import get_price_matrix
from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.schedule import build_rebalance_schedule
from quantscope.backtesting.validation import validate_backtest_prices
from quantscope.backtesting.windows import build_estimation_window
from quantscope.database.connection import dispose_engine

SYMBOLS = [
    "AAPL",
    "MSFT",
    "NVDA",
    "GOOGL",
    "AMZN",
    "META",
    "JPM",
    "GS",
    "JNJ",
    "XOM",
    "SPY",
    "QQQ",
    "GLD",
    "TLT",
    "IWM",
]

START = date(2020, 1, 1)
END = date(2025, 1, 1)

FREQUENCIES = (
    "daily",
    "weekly",
    "monthly",
    "quarterly",
    "yearly",
    "never",
)


def print_header(title: str) -> None:
    print()
    print("=" * 90)
    print(title)
    print("=" * 90)


def main() -> int:
    started = perf_counter()

    try:
        print_header("QUANTSCOPE - BACKTESTING SCHEDULE VERIFICATION")

        base = BacktestConfig()

        database_started = perf_counter()

        prices = get_price_matrix(
            SYMBOLS,
            START,
            END,
            price_field=base.price_field,
        )

        prices = validate_backtest_prices(
            prices,
            base,
        )

        database_elapsed = perf_counter() - database_started

        index = prices.index

        print(f"Assets:               {prices.shape[1]}")
        print(f"Historical prices:    {len(prices):,}")
        print(f"Historical start:     {index[0].date()}")
        print(f"Historical end:       {index[-1].date()}")
        print(f"Minimum training:     {base.min_training_observations}")
        print(f"Execution delay:      {base.execution_delay}")

        checks = {
            "Historical price count": len(prices) == 1258,
            "Historical asset count": prices.shape[1] == 15,
        }

        schedules = {}

        print_header("SCHEDULE COMPARISON")

        print(
            f"{'Frequency':<12}"
            f"{'Events':>9}"
            f"{'Rebalances':>13}"
            f"{'First execution':>19}"
            f"{'Last execution':>19}"
            f"{'Returns':>10}"
        )

        print("-" * 90)

        for frequency in FREQUENCIES:
            config = replace(
                base,
                rebalance_frequency=frequency,
            )

            schedule = build_rebalance_schedule(
                index,
                config,
            )

            schedules[frequency] = schedule

            signals = schedule.signal_positions
            executions = schedule.execution_positions

            checks[f"{frequency}: initial signal"] = (
                schedule.initial_event.signal_position == config.min_training_observations
            )

            checks[f"{frequency}: initial allocation"] = (
                sum(event.is_initial for event in schedule.events) == 1
            )

            checks[f"{frequency}: increasing signals"] = signals == tuple(sorted(set(signals)))

            checks[f"{frequency}: increasing executions"] = executions == tuple(
                sorted(set(executions))
            )

            checks[f"{frequency}: execution delay"] = all(
                event.execution_delay == config.execution_delay for event in schedule.events
            )

            checks[f"{frequency}: valid chronology"] = all(
                event.signal_date < event.execution_date for event in schedule.events
            )

            checks[f"{frequency}: final evaluation available"] = (
                schedule.final_event.execution_position < len(index) - 1
            )

            checks[f"{frequency}: evaluation return count"] = (
                schedule.evaluation_return_count == len(index) - 62
            )

            earlier = build_rebalance_schedule(
                index[:600],
                config,
            )

            checks[f"{frequency}: future date isolation"] = (
                schedule.events[: earlier.event_count] == earlier.events
            )

            sampled_events = (
                schedule.initial_event,
                schedule.events[schedule.event_count // 2],
                schedule.final_event,
            )

            valid_windows = True

            for event in sampled_events:
                window = build_estimation_window(
                    index,
                    event.signal_position,
                    config,
                )

                valid_windows = valid_windows and (
                    window.signal_date == event.signal_date
                    and window.execution_date == event.execution_date
                    and window.training_end_position == event.signal_position
                )

            checks[f"{frequency}: estimation windows"] = valid_windows

            print(
                f"{frequency:<12}"
                f"{schedule.event_count:>9,}"
                f"{schedule.rebalance_count:>13,}"
                f"{str(schedule.initial_event.execution_date.date()):>19}"
                f"{str(schedule.final_event.execution_date.date()):>19}"
                f"{schedule.evaluation_return_count:>10,}"
            )

        checks["Buy-and-hold single allocation"] = schedules["never"].event_count == 1

        checks["Daily allocation count"] = schedules["daily"].event_count == len(index) - 62

        counts = [schedules[frequency].event_count for frequency in FREQUENCIES]

        checks["Frequency count ordering"] = all(
            first >= second
            for first, second in zip(
                counts[:-1],
                counts[1:],
                strict=True,
            )
        )

        print_header("MONTHLY SCHEDULE - FIRST SIX ALLOCATIONS")

        print(schedules["monthly"].to_frame().head(6).to_string(index=False))

        print_header("EXECUTION DELAY SENSITIVITY")

        for delay in (1, 2, 5, 10):
            config = replace(
                base,
                execution_delay=delay,
                rebalance_frequency="monthly",
            )

            schedule = build_rebalance_schedule(
                index,
                config,
            )

            checks[f"Delay {delay}: correct initial position"] = (
                schedule.initial_event.execution_position
                == config.min_training_observations + delay
            )

            checks[f"Delay {delay}: valid executions"] = all(
                event.execution_delay == delay and event.execution_position < len(index) - 1
                for event in schedule.events
            )

            print(
                f"Delay {delay:>2} | "
                f"Initial signal "
                f"{schedule.initial_event.signal_date.date()} | "
                f"Initial execution "
                f"{schedule.initial_event.execution_date.date()} | "
                f"Events {schedule.event_count}"
            )

        print_header("VERIFICATION SUMMARY")

        for name, passed in checks.items():
            status = "OK" if passed else "FAIL"
            print(f"[{status}] {name}")

        successful = sum(bool(value) for value in checks.values())

        print()
        print(f"Verification checks: {successful}/{len(checks)}")
        print(f"Database retrieval:  {database_elapsed:.4f} s")
        print(f"Total execution:     {perf_counter() - started:.4f} s")

        if successful != len(checks):
            print("[FAIL] Schedule verification failed.")
            return 1

        print("[OK] Rebalancing schedule verification completed.")
        return 0

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
