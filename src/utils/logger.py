"""Centralized logging configuration safe for CLI, tests, and Streamlit reruns."""

from __future__ import annotations

import logging
import sys
from pathlib import Path


_DEFAULT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DEFAULT_DATEFMT = "%Y-%m-%d %H:%M:%S"


def setup_logger(
    name: str = "safety_copilot",
    level: str = "INFO",
    log_file: Path | None = None,
) -> logging.Logger:
    """Configure and return a logger without duplicating handlers across reloads."""
    logger = logging.getLogger(name)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)
    logger.propagate = False

    if not logger.handlers:
        formatter = logging.Formatter(fmt=_DEFAULT_FORMAT, datefmt=_DEFAULT_DATEFMT)
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
    else:
        for handler in logger.handlers:
            handler.setLevel(numeric_level)

    return logger


def get_logger(name: str = "safety_copilot") -> logging.Logger:
    """Return an existing configured child or root copilot logger."""
    root = logging.getLogger("safety_copilot")
    if not root.handlers:
        setup_logger("safety_copilot")
    if name == "safety_copilot":
        return root
    child = logging.getLogger(name)
    child.parent = root
    child.propagate = True
    return child
