"""Automated tests for the historical backtesting CLI."""

import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.exceptions import (
    BacktestDataError,
    BacktestStrategyError,
)
from quantscope.backtesting.service import run_backtest

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "run_backtest.py"

SPEC = importlib.util.spec_from_file_location(
    "quantscope_backtest_cli",
    SCRIPT_PATH,
)

assert SPEC is not None
assert SPEC.loader is not None

cli = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cli)


@pytest.fixture
def prices():
    return pd.DataFrame(
        {
            "AAPL": [90.0, 95.0, 98.0, 100.0, 110.0, 121.0],
            "MSFT": [90.0, 95.0, 98.0, 100.0, 95.0, 95.0],
        },
        index=pd.bdate_range(
            "2024-01-02",
            periods=6,
        ),
    )


@pytest.fixture
def result(prices):
    config = BacktestConfig(
        lookback=2,
        min_training_observations=2,
        transaction_cost_bps=0.0,
        rebalance_frequency="never",
    )

    return run_backtest(
        prices,
        config,
        benchmark_prices=prices["MSFT"],
        benchmark_name="MSFT",
    )


@pytest.fixture
def mocked_service(monkeypatch, result):
    service = Mock(return_value=result)
    dispose = Mock()

    monkeypatch.setattr(cli, "run_market_backtest", service)
    monkeypatch.setattr(cli, "dispose_engine", dispose)

    return service, dispose


class TestArgumentParser:
    def test_default_method(self):
        args = cli.build_parser().parse_args([])

        assert args.method == "equal_weight"

    def test_default_benchmark(self):
        args = cli.build_parser().parse_args([])

        assert args.benchmark == "SPY"

    def test_default_frequency(self):
        args = cli.build_parser().parse_args([])

        assert args.frequency == "monthly"

    def test_custom_configuration(self):
        args = cli.build_parser().parse_args(
            [
                "--method",
                "minimum_variance",
                "--window",
                "expanding",
                "--frequency",
                "weekly",
                "--capital",
                "25000",
                "--cost-bps",
                "5",
                "--risk-free-rate",
                "0.02",
                "--max-weight",
                "0.60",
                "--no-initial-fee",
            ]
        )

        config = cli.build_config(args)

        assert config.method == "minimum_variance"
        assert config.window_type == "expanding"
        assert config.rebalance_frequency == "weekly"
        assert config.initial_capital == 25_000.0
        assert config.transaction_cost_bps == 5.0
        assert config.annual_risk_free_rate == 0.02
        assert config.constraints.max_weight == 0.60
        assert not config.charge_initial_allocation

    def test_help(self, capsys):
        with pytest.raises(SystemExit) as exc:
            cli.main(["--help"])

        assert exc.value.code == 0
        assert "QuantScope historical portfolio backtesting" in (capsys.readouterr().out)

    def test_invalid_method(self):
        with pytest.raises(SystemExit) as exc:
            cli.build_parser().parse_args(["--method", "unknown"])

        assert exc.value.code == 2

    def test_invalid_date(self):
        with pytest.raises(SystemExit) as exc:
            cli.build_parser().parse_args(["--start", "not-a-date"])

        assert exc.value.code == 2


class TestCustomWeights:
    def test_valid_custom_weights(self):
        args = cli.build_parser().parse_args(
            [
                "--symbols",
                "aapl",
                "msft",
                "--method",
                "custom_weight",
                "--weights",
                "0.6",
                "0.4",
            ]
        )

        weights = cli.build_custom_weights(args)

        assert weights.index.tolist() == ["AAPL", "MSFT"]
        assert weights.tolist() == [0.6, 0.4]

    def test_no_custom_weights_by_default(self):
        args = cli.build_parser().parse_args([])

        assert cli.build_custom_weights(args) is None

    @pytest.mark.parametrize(
        "arguments",
        [
            [
                "--method",
                "custom_weight",
            ],
            [
                "--symbols",
                "AAPL",
                "MSFT",
                "--method",
                "custom_weight",
                "--weights",
                "1.0",
            ],
            [
                "--symbols",
                "AAPL",
                "MSFT",
                "--weights",
                "0.5",
                "0.5",
            ],
            [
                "--symbols",
                "AAPL",
                "aapl",
            ],
            [
                "--symbols",
                " ",
            ],
        ],
    )
    def test_invalid_custom_weights(self, arguments):
        args = cli.build_parser().parse_args(arguments)

        with pytest.raises(ValueError):
            cli.build_custom_weights(args)


class TestSuccessfulCLIExecution:
    def test_success_exit_code(self, mocked_service):
        service, dispose = mocked_service

        assert cli.main([]) == 0

        service.assert_called_once()
        dispose.assert_called_once()

    def test_human_readable_output(
        self,
        mocked_service,
        capsys,
    ):
        assert cli.main([]) == 0

        output = capsys.readouterr().out

        assert "PORTFOLIO PERFORMANCE" in output
        assert "TRANSACTION ACCOUNTING" in output
        assert "BENCHMARK COMPARISON" in output
        assert "WALK-FORWARD EVALUATION" in output
        assert "FINAL TARGET ALLOCATION" in output

    def test_json_output(self, mocked_service, capsys):
        assert cli.main(["--json"]) == 0

        output = capsys.readouterr()

        parsed = json.loads(output.out)

        assert parsed["assets"] == ["AAPL", "MSFT"]
        assert parsed["asset_count"] == 2
        assert parsed["benchmark_name"] == "MSFT"
        assert output.err == ""

    def test_json_matches_service(
        self,
        mocked_service,
        result,
        capsys,
    ):
        assert cli.main(["--json"]) == 0

        parsed = json.loads(capsys.readouterr().out)

        assert parsed == result.summary()

    def test_show_folds(self, mocked_service, capsys):
        assert cli.main(["--show-folds"]) == 0

        output = capsys.readouterr().out

        assert "HISTORICAL ALLOCATION FOLDS" in output
        assert "signal_date" in output

    def test_disable_benchmark(self, mocked_service):
        service, _ = mocked_service

        assert cli.main(["--no-benchmark"]) == 0

        assert service.call_args.kwargs["benchmark_symbol"] is None

    def test_custom_benchmark(self, mocked_service):
        service, _ = mocked_service

        assert cli.main(["--benchmark", "QQQ"]) == 0

        assert service.call_args.kwargs["benchmark_symbol"] == "QQQ"

    def test_fallback_forwarded(self, mocked_service):
        service, _ = mocked_service

        assert (
            cli.main(
                [
                    "--method",
                    "maximum_sharpe",
                    "--fallback",
                    "minimum_variance",
                ]
            )
            == 0
        )

        assert service.call_args.kwargs["fallback_policy"] == "minimum_variance"

    def test_custom_weights_forwarded(self, mocked_service):
        service, _ = mocked_service

        assert (
            cli.main(
                [
                    "--symbols",
                    "AAPL",
                    "MSFT",
                    "--method",
                    "custom_weight",
                    "--weights",
                    "0.6",
                    "0.4",
                ]
            )
            == 0
        )

        weights = service.call_args.kwargs["custom_weights"]

        assert weights.tolist() == [0.6, 0.4]


class TestCLIErrorHandling:
    @pytest.mark.parametrize(
        "arguments",
        [
            ["--json", "--show-folds"],
            ["--method", "custom_weight"],
            ["--capital", "-100"],
            ["--cost-bps", "-1"],
            ["--lookback", "1"],
            ["--confidence", "1.5"],
        ],
    )
    def test_invalid_request(
        self,
        mocked_service,
        capsys,
        arguments,
    ):
        service, dispose = mocked_service

        assert cli.main(arguments) == 1

        output = capsys.readouterr()

        assert "[ERROR]" in output.err
        service.assert_not_called()
        dispose.assert_called_once()

    @pytest.mark.parametrize(
        "error",
        [
            BacktestDataError("Synthetic market data failure"),
            BacktestStrategyError("Synthetic optimization failure"),
            ValueError("Synthetic validation failure"),
        ],
    )
    def test_service_errors(
        self,
        mocked_service,
        capsys,
        error,
    ):
        service, dispose = mocked_service

        service.side_effect = error

        assert cli.main([]) == 1

        assert str(error) in capsys.readouterr().err
        dispose.assert_called_once()


class TestOptionalStatistics:
    def test_undefined_number(self):
        assert cli.optional_number(None) == "Undefined"

    def test_defined_number(self):
        assert cli.optional_number(1.25) == "1.250000"

    def test_undefined_percentage(self):
        assert cli.optional_percentage(None) == "Undefined"

    def test_defined_percentage(self):
        assert cli.optional_percentage(0.125) == "12.5000%"
