"""Consistent logging configuration for SpeechSense."""

from __future__ import annotations

import logging
import sys

from speechsense.config.settings import VALID_LOG_LEVELS
from speechsense.exceptions import ConfigurationError

_LOGGER_NAME = "speechsense"
_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure and return the root SpeechSense logger without duplicate handlers."""
    normalized = level.upper()
    if normalized not in VALID_LOG_LEVELS:
        raise ConfigurationError(
            f"log level must be one of {sorted(VALID_LOG_LEVELS)}, got: {level!r}"
        )

    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(normalized)
    logger.propagate = False

    if not logger.handlers:
        handler = logging.StreamHandler(stream=sys.stderr)
        handler.setFormatter(logging.Formatter(fmt=_FORMAT, datefmt=_DATE_FORMAT))
        logger.addHandler(handler)
    else:
        for existing_handler in logger.handlers:
            existing_handler.setLevel(normalized)

    return logger
