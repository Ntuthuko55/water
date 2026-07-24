from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass
class ClimateInputs:
    rainfall: float
    rainfall_anomaly: float
    rainfall_intensity: float
    min_temperature: float
    max_temperature: float
    mean_temperature: float
    temperature_anomaly: float
    pet: float
    et0: float
    humidity: float
    solar_radiation: float
    wind_speed: float
    seasonal_rainfall_3m: float
    seasonal_rainfall_6m: float

    @classmethod
    def defaults(cls) -> "ClimateInputs":
        return cls(
            rainfall=42.5,
            rainfall_anomaly=5.0,
            rainfall_intensity=8.2,
            min_temperature=12.4,
            max_temperature=27.0,
            mean_temperature=19.7,
            temperature_anomaly=1.2,
            pet=5.6,
            et0=4.1,
            humidity=54.0,
            solar_radiation=240.0,
            wind_speed=6.4,
            seasonal_rainfall_3m=130.0,
            seasonal_rainfall_6m=310.0,
        )

    def as_feature_vector(self) -> List[float]:
        return [
            self.rainfall,
            self.rainfall_anomaly,
            self.rainfall_intensity,
            self.min_temperature,
            self.max_temperature,
            self.mean_temperature,
            self.temperature_anomaly,
            self.pet,
            self.et0,
            self.humidity,
            self.solar_radiation,
            self.wind_speed,
            self.seasonal_rainfall_3m,
            self.seasonal_rainfall_6m,
        ]

    def to_dict(self) -> Dict[str, float]:
        return {
            "rainfall": self.rainfall,
            "rainfall_anomaly": self.rainfall_anomaly,
            "rainfall_intensity": self.rainfall_intensity,
            "min_temperature": self.min_temperature,
            "max_temperature": self.max_temperature,
            "mean_temperature": self.mean_temperature,
            "temperature_anomaly": self.temperature_anomaly,
            "pet": self.pet,
            "et0": self.et0,
            "humidity": self.humidity,
            "solar_radiation": self.solar_radiation,
            "wind_speed": self.wind_speed,
            "seasonal_rainfall_3m": self.seasonal_rainfall_3m,
            "seasonal_rainfall_6m": self.seasonal_rainfall_6m,
        }


class ClimateTwinSimulator:
    """Simple digital-twin simulator for exploring interactions in real time."""

    def __init__(self, climate_inputs: ClimateInputs) -> None:
        self.inputs = climate_inputs

    def adjust(self, delta: Dict[str, float]) -> ClimateInputs:
        updated = self.inputs.to_dict()
        updated.update(delta)
        return ClimateInputs(**updated)

    def stress_index(self) -> float:
        thermal_pressure = max(self.inputs.mean_temperature - 18.0, 0.0) * 0.08
        moisture_pressure = max(60.0 - self.inputs.humidity, 0.0) * 0.02
        pet_pressure = max(self.inputs.pet - 4.5, 0.0) * 0.15
        rainfall_pressure = max(45.0 - self.inputs.rainfall, 0.0) * 0.03
        return float(np.clip(thermal_pressure + moisture_pressure + pet_pressure + rainfall_pressure, 0.0, 1.0))
