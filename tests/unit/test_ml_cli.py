"""Tests for the QuantScope volatility forecasting CLI."""

import importlib.util
import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest


@pytest.fixture
def cli(monkeypatch):
    path = Path(__file__).resolve().parents[2] / "scripts" / "run_volatility_forecast.py"

    spec = importlib.util.spec_from_file_location(
        "volatility_cli",
        path,
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    monkeypatch.setattr(
        module,
        "dispose_engine",
        Mock(),
    )

    return module


@pytest.fixture
def forecast(cli, monkeypatch):
    origin = pd.Timestamp("2024-12-31")

    result = SimpleNamespace(
        symbol="SPY",
        model_name="ridge",
        config=SimpleNamespace(forecast_horizon=21),
        forecast_origin=origin,
        forecast_volatility=0.13897669593384845,
        training_sample_count=504,
        training_start=pd.Timestamp("2022-11-28"),
        training_end=pd.Timestamp("2024-11-27"),
        training_target_end=pd.Timestamp("2024-12-30"),
        baseline_forecasts=pd.Series(
            {
                "historical_volatility": 0.1419,
                "ewma": 0.1419,
                "historical_mean": 0.1260,
            }
        ),
        trained_model=object(),
        summary=Mock(
            return_value={
                "symbol": "SPY",
                "model": "ridge",
                "forecast_volatility": 0.13897669593384845,
            }
        ),
    )

    handler = Mock(return_value=result)

    monkeypatch.setattr(
        cli,
        "forecast_market_volatility",
        handler,
    )

    return handler


@pytest.fixture
def research(cli, monkeypatch):
    result = SimpleNamespace(
        selection=SimpleNamespace(
            model="ridge",
            policy="rolling",
            validation_rmse=0.025807,
        ),
        validation_candidates=pd.DataFrame(
            {
                "model": ["ridge"],
                "policy": ["rolling"],
                "rmse": [0.025807],
                "mae": [0.021638],
                "qlike": [0.067354],
            }
        ),
        test_metrics=pd.DataFrame(
            {
                "rmse": [0.039894],
                "mae": [0.030441],
                "bias": [0.005851],
                "r_squared": [-0.416335],
                "qlike": [0.241244],
            },
            index=["selected"],
        ),
        relative_test_improvement=0.085618,
        summary=Mock(
            return_value={
                "selected_model": "ridge",
                "selected_policy": "rolling",
                "test_rmse": 0.039894,
            }
        ),
    )

    handler = Mock(return_value=result)

    monkeypatch.setattr(
        cli,
        "research_market_volatility",
        handler,
    )

    return handler


def test_default_arguments(cli):
    args = cli.build_parser().parse_args([])

    assert args.symbol == "SPY"
    assert args.start == date(2020, 1, 1)
    assert args.end == date(2025, 1, 1)
    assert args.horizon == 21
    assert args.price_field == "adjusted_close"
    assert args.research is False


def test_default_forecasting_model(cli, forecast):
    assert cli.main([]) == 0

    assert forecast.call_args.kwargs["model_name"] == "ewma"
    assert forecast.call_args.kwargs["training_window"] == 504


def test_explicit_forecasting_model(cli, forecast):
    assert cli.main(["--model", "ridge"]) == 0

    assert forecast.call_args.kwargs["model_name"] == "ridge"


def test_custom_training_window(cli, forecast):
    assert cli.main(["--model", "ridge", "--training-window", "252"]) == 0

    assert forecast.call_args.kwargs["training_window"] == 252


def test_all_history(cli, forecast):
    assert cli.main(["--model", "historical_mean", "--all-history"]) == 0

    assert forecast.call_args.kwargs["training_window"] is None


def test_custom_forecast_horizon(cli, forecast):
    assert cli.main(["--horizon", "5"]) == 0

    config = forecast.call_args.args[3]

    assert config.forecast_horizon == 5


def test_custom_price_field(cli, forecast):
    assert cli.main(["--price-field", "close"]) == 0

    config = forecast.call_args.args[3]

    assert config.price_field == "close"


def test_custom_dates(cli, forecast):
    assert (
        cli.main(
            [
                "--start",
                "2021-01-01",
                "--end",
                "2024-01-01",
            ]
        )
        == 0
    )

    assert forecast.call_args.args[1] == date(2021, 1, 1)
    assert forecast.call_args.args[2] == date(2024, 1, 1)


def test_human_readable_forecast(cli, forecast, capsys):
    assert cli.main(["--model", "ridge"]) == 0

    output = capsys.readouterr().out

    assert "QUANTSCOPE - VOLATILITY FORECAST" in output
    assert "13.897670%" in output
    assert "2024-12-31" in output
    assert "not a live market prediction" in output


def test_json_forecast(cli, forecast, capsys):
    assert cli.main(["--model", "ridge", "--json"]) == 0

    payload = json.loads(capsys.readouterr().out)

    assert payload["symbol"] == "SPY"
    assert payload["model"] == "ridge"

    assert payload["forecast_volatility"] == pytest.approx(0.13897669593384845)


def test_research_defaults(cli, research):
    assert cli.main(["--research"]) == 0

    assert research.call_args.kwargs["retrain_interval"] == 21

    assert research.call_args.kwargs["rolling_train_samples"] == 504


def test_custom_research_configuration(cli, research):
    assert (
        cli.main(
            [
                "--research",
                "--retrain-interval",
                "63",
                "--rolling-train-samples",
                "252",
            ]
        )
        == 0
    )

    assert research.call_args.kwargs["retrain_interval"] == 63

    assert research.call_args.kwargs["rolling_train_samples"] == 252


def test_research_output(cli, research, capsys):
    assert cli.main(["--research"]) == 0

    output = capsys.readouterr().out

    assert "VALIDATION CANDIDATES" in output
    assert "RESERVED TEST PERFORMANCE" in output
    assert "ridge" in output
    assert "rolling" in output
    assert "8.56%" in output


def test_research_json(cli, research, capsys):
    assert cli.main(["--symbol", " spy ", "--research", "--json"]) == 0

    payload = json.loads(capsys.readouterr().out)

    assert payload["symbol"] == "SPY"
    assert payload["selected_model"] == "ridge"
    assert payload["selected_policy"] == "rolling"


def test_save_model_json(
    cli,
    forecast,
    monkeypatch,
    tmp_path,
    capsys,
):
    destination = tmp_path / "model"

    saver = Mock(return_value=destination)

    monkeypatch.setattr(
        cli,
        "save_volatility_model",
        saver,
    )

    assert (
        cli.main(
            [
                "--model",
                "ridge",
                "--save-model",
                str(destination),
                "--json",
            ]
        )
        == 0
    )

    saver.assert_called_once_with(
        forecast.return_value.trained_model,
        destination,
    )

    payload = json.loads(capsys.readouterr().out)

    assert payload["artifact_directory"] == str(destination)


def test_save_model_human_output(
    cli,
    forecast,
    monkeypatch,
    tmp_path,
    capsys,
):
    destination = tmp_path / "model"

    monkeypatch.setattr(
        cli,
        "save_volatility_model",
        Mock(return_value=destination),
    )

    assert (
        cli.main(
            [
                "--model",
                "ridge",
                "--save-model",
                str(destination),
            ]
        )
        == 0
    )

    assert "Saved model:" in capsys.readouterr().out


@pytest.mark.parametrize(
    "arguments",
    [
        ["--horizon", "0"],
        ["--horizon", "253"],
        ["--start", "2025-01-01", "--end", "2020-01-01"],
        ["--training-window", "504", "--all-history"],
        ["--research", "--model", "ridge"],
        ["--research", "--training-window", "504"],
        ["--research", "--all-history"],
        ["--research", "--save-model", "models/example"],
        ["--retrain-interval", "21"],
        ["--rolling-train-samples", "504"],
        ["--model", "ewma", "--save-model", "models/example"],
        ["--save-model", "models/example"],
    ],
)
def test_invalid_argument_combinations(
    cli,
    forecast,
    research,
    capsys,
    arguments,
):
    assert cli.main(arguments) == 1

    assert "Forecasting error:" in capsys.readouterr().err

    forecast.assert_not_called()
    research.assert_not_called()

    cli.dispose_engine.assert_called_once()


@pytest.mark.parametrize(
    "arguments",
    [
        ["--model", "unknown"],
        ["--price-field", "open"],
        ["--start", "invalid-date"],
        ["--horizon", "invalid"],
    ],
)
def test_parser_errors(cli, arguments):
    with pytest.raises(SystemExit) as exc:
        cli.main(arguments)

    assert exc.value.code == 2


def test_help(cli, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])

    assert exc.value.code == 0

    assert "--research" in capsys.readouterr().out


def test_forecasting_failure(cli, forecast, capsys):
    forecast.side_effect = ValueError("Invalid training window.")

    assert cli.main(["--training-window", "10"]) == 1

    assert "Invalid training window." in capsys.readouterr().err

    cli.dispose_engine.assert_called_once()


def test_research_failure(cli, research, capsys):
    research.side_effect = ValueError("Insufficient observations.")

    assert cli.main(["--research"]) == 1

    assert "Insufficient observations." in capsys.readouterr().err

    cli.dispose_engine.assert_called_once()


def test_artifact_storage_failure(
    cli,
    forecast,
    monkeypatch,
    tmp_path,
    capsys,
):
    monkeypatch.setattr(
        cli,
        "save_volatility_model",
        Mock(side_effect=FileExistsError("Artifact already exists.")),
    )

    assert (
        cli.main(
            [
                "--model",
                "ridge",
                "--save-model",
                str(tmp_path),
            ]
        )
        == 1
    )

    assert "Artifact already exists." in capsys.readouterr().err

    cli.dispose_engine.assert_called_once()


def test_successful_forecast_disposes_engine(cli, forecast):
    assert cli.main(["--model", "ridge"]) == 0

    cli.dispose_engine.assert_called_once()


def test_successful_research_disposes_engine(cli, research):
    assert cli.main(["--research"]) == 0

    cli.dispose_engine.assert_called_once()


def test_undefined_relative_improvement(
    cli,
    research,
    capsys,
):
    research.return_value.relative_test_improvement = None

    assert cli.main(["--research"]) == 0

    assert "Relative test improvement: Undefined" in (capsys.readouterr().out)
