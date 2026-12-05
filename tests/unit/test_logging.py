"""Tests for application logging."""

import logging
from unittest.mock import patch

from quantscope.core.logging import (
    configure_logging,
    get_logger,
)


def test_get_logger():
    logger = get_logger("quantscope.test")

    assert isinstance(logger, logging.Logger)
    assert logger.name == "quantscope.test"


def test_configure_logging():
    with patch("logging.basicConfig") as mock_config:
        configure_logging()

    mock_config.assert_called_once()

    arguments = mock_config.call_args.kwargs

    assert "level" in arguments
    assert "format" in arguments
    assert "datefmt" in arguments


def test_external_library_log_levels():
    configure_logging()

    for name in ["urllib3", "httpx", "yfinance"]:
        assert logging.getLogger(name).level == logging.WARNING
