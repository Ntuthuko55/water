from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

from core.engine import confidence, drought_class, risk_color, risk_level, validate_inputs


@dataclass
class PredictionBundle:
    linear: float
    multiple: float
    polynomial: float
    ridge: float
    lasso: float
    elastic: float
    q10: float
    q50: float
    q90: float
    drought_days: float
    hazard_ratio: float
    consensus_spi: float
    confidence_score: float
    risk_label: str
    drought_label: str
    variable_importance: Dict[str, float]
    hazard_days_to_moderate: int
    hazard_days_to_severe: int


class NIWISPredictor:
    """Execute every NIWIS AI expert and collapse them into a single decision-support output."""

    FEATURE_COLUMNS: List[str] = [
        "Daily Rainfall (mm)",
        "Rainfall Anomaly (mm)",
        "rain_intensity_mm_h",
        "Minimum Temperature (°C)",
        "Maximum Temperature (°C)",
        "Mean Temperature (°C)",
        "Temperature Anomaly (°C)",
        "Potential Evapotranspiration (mm/day)",
        "Reference Evapotranspiration (mm/day)",
        "Daily Relative Humidity (%)",
        "Solar Radiation (W/m²)",
        "Wind Speed at 2 m (m/s)",
        "Seasonal Rainfall (3 Months)",
        "Seasonal Rainfall (6 Months)",
    ]

    POISSON_COLUMNS: List[str] = [
        "Daily Rainfall (mm)",
        "Rainfall Anomaly (mm)",
        "Minimum Temperature (°C)",
        "Maximum Temperature (°C)",
        "Mean Temperature (°C)",
        "Potential Evapotranspiration (mm/day)",
        "Reference Evapotranspiration (mm/day)",
        "Daily Relative Humidity (%)",
        "Solar Radiation (W/m²)",
        "Wind Speed at 2 m (m/s)",
    ]

    def __init__(self, models: Dict[str, Any]) -> None:
        self.models = models
        self.logger = logging.getLogger("NIWIS.Predictor")

    def _build_feature_frame(self, values: Sequence[float]) -> pd.DataFrame:
        array = np.asarray(values, dtype=float).reshape(1, -1)
        return pd.DataFrame(array, columns=self.FEATURE_COLUMNS)

    def _predict_from_model(self, model: Any, feature_frame: pd.DataFrame) -> float:
        prediction = model.predict(feature_frame)
        scalar = np.asarray(prediction).reshape(-1)[0]
        return float(np.clip(scalar, -3.0, 3.0))

    def _scaler_vector(self, feature_frame: pd.DataFrame) -> np.ndarray:
        feature_array = feature_frame.to_numpy().reshape(1, -1)
        return np.asarray(feature_array, dtype=float)

    def _calculate_variable_importance(self, feature_frame: pd.DataFrame) -> Dict[str, float]:
        multiple_model = self.models["multiple"]
        coef_values = np.asarray(getattr(multiple_model, "coef_", None), dtype=float)
        if coef_values.size == 0:
            return {
                "Rainfall": 0.18,
                "Temperature": 0.16,
                "Humidity": 0.14,
                "Wind": 0.12,
                "PET": 0.15,
                "Seasonal Rainfall": 0.18,
                "Solar Radiation": 0.07,
            }

        weights = np.abs(coef_values)
        weights = weights / np.sum(weights)
        feature_names = [
            "Rainfall",
            "Rainfall Anomaly",
            "Rainfall Intensity",
            "Minimum Temperature",
            "Maximum Temperature",
            "Mean Temperature",
            "Temperature Anomaly",
            "PET",
            "ET0",
            "Humidity",
            "Solar Radiation",
            "Wind",
            "Seasonal Rainfall 3M",
            "Seasonal Rainfall 6M",
        ]
        importance = {}
        for name, weight in zip(feature_names, weights):
            importance[name] = float(weight)
        return importance

    def predict(self, climate_values: Dict[str, float]) -> PredictionBundle:
        validate_inputs(climate_values)
        self.logger.info("Executing NIWIS ensemble prediction")

        feature_vector = [
            climate_values["rainfall"],
            climate_values["rainfall_anomaly"],
            climate_values["rainfall_intensity"],
            climate_values["min_temperature"],
            climate_values["max_temperature"],
            climate_values["mean_temperature"],
            climate_values["temperature_anomaly"],
            climate_values["pet"],
            climate_values["et0"],
            climate_values["humidity"],
            climate_values["solar_radiation"],
            climate_values["wind_speed"],
            climate_values["seasonal_rainfall_3m"],
            climate_values["seasonal_rainfall_6m"],
        ]

        feature_frame = self._build_feature_frame(feature_vector)
        quantile_frame = pd.concat([pd.DataFrame({"const": [1.0]}), feature_frame], axis=1)
        poisson_frame = feature_frame[self.POISSON_COLUMNS].copy()

        linear = self._predict_from_model(self.models["linear"], feature_frame)
        multiple = self._predict_from_model(self.models["multiple"], feature_frame)
        polynomial = self._predict_from_model(self.models["poly"], feature_frame)
        ridge = self._predict_from_model(self.models["ridge"], feature_frame)
        lasso = self._predict_from_model(self.models["lasso"], feature_frame)
        elastic = self._predict_from_model(self.models["elastic"], feature_frame)

        quantile_model = self.models["quantile"]
        q10 = float(np.clip(quantile_model["q10"].predict(quantile_frame)[0], -3.0, 3.0))
        q50 = float(np.clip(quantile_model["q50"].predict(quantile_frame)[0], -3.0, 3.0))
        q90 = float(np.clip(quantile_model["q90"].predict(quantile_frame)[0], -3.0, 3.0))

        drought_days = float(np.clip(self.models["poisson"].predict(poisson_frame)[0], 0.0, 180.0))
        hazard_ratio = float(np.clip(self.models["cox"].predict_partial_hazard(poisson_frame).iloc[0], 0.0, 10.0))

        ensemble = [linear, multiple, polynomial, ridge, lasso, elastic]
        consensus_spi = float(np.mean(ensemble))
        consensus_confidence = confidence(ensemble)
        label = risk_level(consensus_spi)
        dr_class = drought_class(consensus_spi)
        variable_importance = self._calculate_variable_importance(feature_frame)

        return PredictionBundle(
            linear=linear,
            multiple=multiple,
            polynomial=polynomial,
            ridge=ridge,
            lasso=lasso,
            elastic=elastic,
            q10=q10,
            q50=q50,
            q90=q90,
            drought_days=drought_days,
            hazard_ratio=hazard_ratio,
            consensus_spi=consensus_spi,
            confidence_score=consensus_confidence,
            risk_label=label,
            drought_label=dr_class,
            variable_importance=variable_importance,
            hazard_days_to_moderate=max(0, int(round(20 - hazard_ratio * 2))),
            hazard_days_to_severe=max(0, int(round(40 - hazard_ratio * 3))),
        )