from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


def drought_class(spi: float) -> str:
    """Map a consensus SPI value to the Drought Class severity label."""
    if spi >= 2.0:
        return "Extremely Wet"
    if spi >= 1.5:
        return "Very Wet"
    if spi >= 1.0:
        return "Moderately Wet"
    if spi > -0.5:
        return "Near Normal"
    if spi > -1.0:
        return "Moderate Drought"
    if spi > -1.5:
        return "Severe Drought"
    if spi > -2.0:
        return "Extreme Drought"
    return "Exceptional Drought"


def risk_level(spi: float) -> str:
    """Map a consensus SPI value to the simplified operational risk label."""
    if spi >= -0.5:
        return "Near Normal"
    if spi >= -1.0:
        return "Moderate"
    if spi >= -1.5:
        return "High"
    return "Extreme"


def risk_color(spi: float) -> str:
    if spi >= -0.5:
        return "#32CD32"
    if spi >= -1.0:
        return "#FFD166"
    if spi >= -1.5:
        return "#FF8C42"
    return "#FF4D4D"


def confidence(values: Sequence[float]) -> float:
    """Return a practical ensemble confidence percentage from model agreement and stability."""
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return 0.0

    median = float(np.median(array))
    spread = float(np.std(array))
    abs_deviation = np.abs(array - median)
    mean_deviation = float(np.mean(abs_deviation))

    sign_consistency = float(np.mean(np.sign(array) == np.sign(median))) if median != 0 else 0.5
    spread_score = max(0.0, 1.0 - (spread / 4.0))
    stability_score = max(0.0, 1.0 - (mean_deviation / 2.0))

    score = (0.55 * spread_score) + (0.30 * stability_score) + (0.15 * sign_consistency)
    confidence_value = round(float(score * 100.0), 1)
    return float(np.clip(confidence_value, 5.0, 95.0))


def validate_inputs(values: dict[str, float]) -> None:
    """Perform lightweight runtime validation to protect the dashboard from bogus data."""
    expected_ranges: dict[str, tuple[float, float]] = {
        "rainfall": (0.0, 300.0),
        "rainfall_anomaly": (-200.0, 200.0),
        "rainfall_intensity": (0.0, 200.0),
        "min_temperature": (-30.0, 60.0),
        "max_temperature": (-20.0, 70.0),
        "mean_temperature": (-20.0, 70.0),
        "temperature_anomaly": (-20.0, 20.0),
        "pet": (0.0, 50.0),
        "et0": (0.0, 50.0),
        "humidity": (0.0, 100.0),
        "solar_radiation": (0.0, 500.0),
        "wind_speed": (0.0, 60.0),
        "seasonal_rainfall_3m": (0.0, 800.0),
        "seasonal_rainfall_6m": (0.0, 1600.0),
    }

    for field, (lower, upper) in expected_ranges.items():
        if field not in values:
            raise ValueError(f"Missing required input '{field}'")
        value = float(values[field])
        if not (lower <= value <= upper):
            raise ValueError(f"Input '{field}' is out of range: {value}")