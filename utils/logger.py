"""Logging utilities."""

from __future__ import annotations

import logging
from typing import Optional


def get_logger(name: str = "f1_prediction", level: int = logging.INFO) -> logging.Logger:
    """Return a configured logger instance.

    Parameters
    ----------
    name:
        Logger name.
    level:
        Logging level.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        logger.setLevel(level)
        return logger

    logger.setLevel(level)
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def set_global_log_level(level: int, loggers: Optional[list[str]] = None) -> None:
    """Update one or more logger levels at runtime."""
    target_loggers = loggers or ["f1_prediction"]
    for logger_name in target_loggers:
        logging.getLogger(logger_name).setLevel(level)

