"""Automated tests for the QuantScope simulation CLI."""

import importlib.util
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantscope.simulation.config import SimulationConfig
from quantscope.simulation.exceptions import (
    SimulationCalculationError,
)
from quantscope.simulation.service import simulate_portfolio

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "run_simulation.py"

BASE_ARGS = [
    "--symbols",
    "AAPL",
    "MSFT",
    "SPY",
    "--simulations",
    "30",
    "--horizon",
    "5",
    "--initial-capital",
    "10000",
    "--batch-size",
    "10",
]


@pytest.fixture(scope="module")
def cli():
    spec = importlib.util.spec_from_file_location(
        "quantscope_simulation_cli",
        SCRIPT_PATH,
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


@pytest.fixture
def prices():
    return pd.DataFrame(
        {
            "AAPL": [
                100.0,
                105.0,
                103.0,
                110.0,
                108.0,
                115.0,
                113.0,
                120.0,
            ],
            "MSFT": [
                200.0,
                198.0,
                205.0,
                203.0,
                210.0,
                208.0,
                215.0,
                220.0,
            ],
            "SPY": [
                400.0,
                405.0,
                403.0,
                408.0,
                406.0,
                410.0,
                414.0,
                416.0,
            ],
        },
        index=pd.date_range(
            "2024-01-02",
            periods=8,
        ),
    )


@pytest.fixture
def mocked_service(cli, prices, monkeypatch):
    calls = []

    def simulate(**kwargs):
        calls.append(kwargs)

        return simulate_portfolio(
            prices=prices[kwargs["symbols"]],
            config=kwargs["config"],
            weights=kwargs["weights"],
            scenario=kwargs["scenario"],
            portfolio_config=kwargs["portfolio_config"],
        )

    monkeypatch.setattr(
        cli,
        "simulate_market_portfolio",
        simulate,
    )

    monkeypatch.setattr(
        cli,
        "dispose_engine",
        lambda: None,
    )

    return calls


class TestArgumentParser:
    def test_default_arguments(self, cli):
        args = cli.build_parser().parse_args([])

        assert len(args.symbols) == 15
        assert args.method == "gbm"
        assert args.strategy == "constant_weight"
        assert args.allocation == "equal_weight"
        assert args.simulations == 10_000
        assert args.horizon == 252
        assert args.initial_capital == 100_000.0
        assert args.seed == 42
        assert args.confidence_level == 0.95

    def test_parse_date(self, cli):
        assert cli.parse_date("2024-01-02") == date(2024, 1, 2)

    @pytest.mark.parametrize(
        "value",
        ["invalid", "2024-13-01", "2024-02-30"],
    )
    def test_invalid_date(self, cli, value):
        with pytest.raises(cli.argparse.ArgumentTypeError):
            cli.parse_date(value)

    @pytest.mark.parametrize(
        "arguments",
        [
            ["--method", "unknown"],
            ["--strategy", "unknown"],
            ["--allocation", "unknown"],
            ["--scenario", "unknown"],
            ["--simulations", "abc"],
            ["--horizon", "abc"],
            ["--seed", "42", "--random-seed"],
        ],
    )
    def test_invalid_parser_arguments(
        self,
        cli,
        arguments,
    ):
        with pytest.raises(SystemExit) as exc:
            cli.build_parser().parse_args(arguments)

        assert exc.value.code == 2

    def test_help(self, cli, capsys):
        with pytest.raises(SystemExit) as exc:
            cli.main(["--help"])

        assert exc.value.code == 0

        output = capsys.readouterr().out

        assert "--simulations" in output
        assert "--scenario" in output
        assert "--random-seed" in output
        assert "--allocation" in output


class TestCustomAllocations:
    def test_parse_weights(self, cli):
        weights = cli.parse_allocations(["AAPL=0.5", "MSFT=0.3", "SPY=0.2"])

        np.testing.assert_allclose(
            weights,
            [0.5, 0.3, 0.2],
        )

        assert weights.index.tolist() == [
            "AAPL",
            "MSFT",
            "SPY",
        ]

    def test_symbol_normalization(self, cli):
        weights = cli.parse_allocations([" aapl =0.5", "msft=0.5"])

        assert weights.index.tolist() == [
            "AAPL",
            "MSFT",
        ]

    @pytest.mark.parametrize(
        "values",
        [
            ["AAPL"],
            ["=0.5"],
            ["AAPL=abc"],
            ["AAPL=nan"],
            ["AAPL=inf"],
            ["AAPL=-inf"],
            ["AAPL=0.5", "aapl=0.5"],
        ],
    )
    def test_invalid_allocation_format(
        self,
        cli,
        values,
    ):
        with pytest.raises(ValueError):
            cli.parse_allocations(values)


class TestScenarioResolution:
    def test_default_baseline(self, cli):
        args = cli.build_parser().parse_args([])

        scenario = cli.resolve_scenario(args)

        assert scenario.is_baseline

    @pytest.mark.parametrize(
        "name",
        [
            "baseline",
            "bull_market",
            "bear_market",
            "high_volatility",
            "severe_stress",
        ],
    )
    def test_predefined_scenario(self, cli, name):
        args = cli.build_parser().parse_args(["--scenario", name])

        assert cli.resolve_scenario(args).name == name

    def test_custom_drift(self, cli):
        args = cli.build_parser().parse_args(["--drift-adjustment", "-0.2"])

        scenario = cli.resolve_scenario(args)

        assert scenario.name == "custom"
        assert scenario.annual_log_drift_adjustment == -0.2
        assert scenario.volatility_multiplier == 1.0

    def test_custom_volatility(self, cli):
        args = cli.build_parser().parse_args(["--volatility-multiplier", "2"])

        scenario = cli.resolve_scenario(args)

        assert scenario.annual_log_drift_adjustment == 0.0
        assert scenario.volatility_multiplier == 2.0

    def test_conflicting_scenarios(self, cli):
        args = cli.build_parser().parse_args(
            [
                "--scenario",
                "bear_market",
                "--volatility-multiplier",
                "2",
            ]
        )

        with pytest.raises(ValueError):
            cli.resolve_scenario(args)


class TestAllocationResolution:
    def test_default_allocation(self, cli):
        args = cli.build_parser().parse_args([])

        weights, portfolio = cli.resolve_allocation(
            args,
            SimulationConfig(),
        )

        assert weights is None
        assert portfolio is None

    @pytest.mark.parametrize(
        "method",
        ["minimum_variance", "maximum_sharpe"],
    )
    def test_optimized_allocation(self, cli, method):
        args = cli.build_parser().parse_args(
            [
                "--allocation",
                method,
                "--max-weight",
                "0.5",
            ]
        )

        weights, portfolio = cli.resolve_allocation(
            args,
            SimulationConfig(),
        )

        assert weights is None
        assert portfolio.method == method
        assert portfolio.constraints.max_weight == 0.5
        assert not portfolio.include_frontier

    def test_target_optimization(self, cli):
        args = cli.build_parser().parse_args(
            [
                "--allocation",
                "target_return",
                "--optimization-target",
                "0.2",
            ]
        )

        _, portfolio = cli.resolve_allocation(
            args,
            SimulationConfig(),
        )

        assert portfolio.target_return == 0.2

    def test_constrained_equal_weight(self, cli):
        args = cli.build_parser().parse_args(["--max-weight", "0.5"])

        _, portfolio = cli.resolve_allocation(
            args,
            SimulationConfig(),
        )

        assert portfolio.method == "equal_weight"
        assert portfolio.constraints.max_weight == 0.5

    @pytest.mark.parametrize(
        "arguments",
        [
            ["--allocation", "custom_weight"],
            ["--allocation", "target_return"],
            ["--optimization-target", "0.2"],
            ["--weights", "AAPL=1"],
        ],
    )
    def test_invalid_allocation_arguments(
        self,
        cli,
        arguments,
    ):
        args = cli.build_parser().parse_args(arguments)

        with pytest.raises(ValueError):
            cli.resolve_allocation(
                args,
                SimulationConfig(),
            )


class TestSuccessfulCLI:
    @pytest.mark.parametrize(
        "method",
        ["gbm", "historical_bootstrap"],
    )
    @pytest.mark.parametrize(
        "strategy",
        ["constant_weight", "buy_and_hold"],
    )
    def test_complete_execution(
        self,
        cli,
        mocked_service,
        capsys,
        method,
        strategy,
    ):
        code = cli.main(
            BASE_ARGS
            + [
                "--method",
                method,
                "--strategy",
                strategy,
            ]
        )

        assert code == 0

        output = capsys.readouterr().out

        assert "Simulation completed successfully." in output
        assert "10/10" in output
        assert "TERMINAL WEALTH DISTRIBUTION" in output
        assert "SIMULATED FINANCIAL RISK" in output
        assert "WEALTH PERCENTILE BANDS" in output
        assert "COMPUTATIONAL DIAGNOSTICS" in output

        config = mocked_service[0]["config"]

        assert config.method == method
        assert config.strategy == strategy

    def test_custom_weights(
        self,
        cli,
        mocked_service,
        capsys,
    ):
        code = cli.main(
            BASE_ARGS
            + [
                "--allocation",
                "custom_weight",
                "--weights",
                "AAPL=0.5",
                "MSFT=0.3",
                "SPY=0.2",
            ]
        )

        assert code == 0
        assert "10/10" in capsys.readouterr().out

        np.testing.assert_allclose(
            mocked_service[0]["weights"],
            [0.5, 0.3, 0.2],
        )

    def test_optimized_portfolio(
        self,
        cli,
        mocked_service,
        capsys,
    ):
        code = cli.main(
            BASE_ARGS
            + [
                "--allocation",
                "minimum_variance",
                "--max-weight",
                "0.6",
            ]
        )

        assert code == 0
        assert "10/10" in capsys.readouterr().out

        portfolio = mocked_service[0]["portfolio_config"]

        assert portfolio.method == "minimum_variance"

    def test_custom_scenario(
        self,
        cli,
        mocked_service,
        capsys,
    ):
        code = cli.main(
            BASE_ARGS
            + [
                "--drift-adjustment",
                "-0.15",
                "--volatility-multiplier",
                "1.5",
            ]
        )

        assert code == 0

        scenario = mocked_service[0]["scenario"]

        assert scenario.name == "custom"
        assert scenario.annual_log_drift_adjustment == -0.15
        assert scenario.volatility_multiplier == 1.5

        assert "10/10" in capsys.readouterr().out

    def test_random_seed(
        self,
        cli,
        mocked_service,
        capsys,
    ):
        code = cli.main(BASE_ARGS + ["--random-seed"])

        assert code == 0
        assert mocked_service[0]["config"].seed is None

        output = capsys.readouterr().out

        assert "Effective random seed:" in output

    def test_tail_warning(
        self,
        cli,
        mocked_service,
        capsys,
    ):
        assert cli.main(BASE_ARGS) == 0

        output = capsys.readouterr().out

        assert "CAUTION:" in output
        assert "Tail estimates may be unstable" in output

    def test_single_path(
        self,
        cli,
        mocked_service,
        capsys,
    ):
        code = cli.main(BASE_ARGS + ["--simulations", "1"])

        assert code == 0
        assert "Undefined" in capsys.readouterr().out


class TestRejectedCLI:
    @pytest.mark.parametrize(
        "arguments",
        [
            ["--symbols", "AAPL", "aapl"],
            ["--symbols", ""],
            ["--simulations", "0"],
            ["--horizon", "0"],
            ["--initial-capital", "-100"],
            ["--confidence-level", "1"],
            ["--start", "2025-01-01", "--end", "2024-01-01"],
            ["--simulations", "100000", "--horizon", "252"],
            ["--allocation", "custom_weight"],
            ["--allocation", "target_return"],
            ["--allocation", "custom_weight", "--weights", "AAPL=0.2", "MSFT=0.3"],
            ["--allocation", "custom_weight", "--weights", "AAPL=0.5", "MSFT=0.5"],
            ["--scenario", "bear_market", "--volatility-multiplier", "2"],
            ["--drift-adjustment", "3"],
            ["--volatility-multiplier", "-1"],
        ],
    )
    def test_invalid_request(
        self,
        cli,
        mocked_service,
        capsys,
        arguments,
    ):
        code = cli.main(BASE_ARGS + arguments)

        assert code == 1

        output = capsys.readouterr().out

        assert "Simulation error:" in output
        assert not mocked_service

    def test_infeasible_optimization(
        self,
        cli,
        mocked_service,
        capsys,
    ):
        code = cli.main(
            BASE_ARGS
            + [
                "--allocation",
                "minimum_variance",
                "--max-weight",
                "0.2",
            ]
        )

        assert code == 1
        assert "Simulation error:" in (capsys.readouterr().out)

    def test_service_failure(
        self,
        cli,
        mocked_service,
        monkeypatch,
        capsys,
    ):
        def fail(**kwargs):
            raise SimulationCalculationError("Synthetic database failure.")

        monkeypatch.setattr(
            cli,
            "simulate_market_portfolio",
            fail,
        )

        assert cli.main(BASE_ARGS) == 1

        assert "Synthetic database failure." in (capsys.readouterr().out)

    def test_unexpected_failure(
        self,
        cli,
        mocked_service,
        monkeypatch,
        capsys,
    ):
        def fail(**kwargs):
            raise RuntimeError("Internal details.")

        monkeypatch.setattr(
            cli,
            "simulate_market_portfolio",
            fail,
        )

        assert cli.main(BASE_ARGS) == 1

        output = capsys.readouterr().out

        assert "Unexpected simulation failure" in output
        assert "RuntimeError" in output
        assert "Internal details." not in output

    def test_failed_result_verification(
        self,
        cli,
        mocked_service,
        monkeypatch,
        capsys,
    ):
        monkeypatch.setattr(
            cli,
            "verify_result",
            lambda result: {"Synthetic check": False},
        )

        assert cli.main(BASE_ARGS) == 1

        assert "Simulation verification failed." in (capsys.readouterr().out)

    def test_database_cleanup(
        self,
        cli,
        mocked_service,
        monkeypatch,
    ):
        calls = []

        monkeypatch.setattr(
            cli,
            "dispose_engine",
            lambda: calls.append(True),
        )

        assert cli.main(BASE_ARGS) == 0
        assert calls == [True]

    def test_cleanup_after_validation_failure(
        self,
        cli,
        mocked_service,
        monkeypatch,
    ):
        calls = []

        monkeypatch.setattr(
            cli,
            "dispose_engine",
            lambda: calls.append(True),
        )

        assert cli.main(BASE_ARGS + ["--simulations", "0"]) == 1

        assert calls == [True]
