from __future__ import annotations

import logging
from pathlib import Path
from typing import Any


def resolve_project_root() -> Path:
    return Path(__file__).resolve().parent


def configure_logging(name: str = "NIWIS") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def round_metric(value: Any, digits: int = 3) -> float:
    return round(safe_float(value), digits)
