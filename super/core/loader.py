from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any, Dict

import joblib
from sklearn.exceptions import InconsistentVersionWarning

warnings.filterwarnings("ignore", category=InconsistentVersionWarning)


class ModelRegistry:
    """Loads all trained NIWIS model artifacts from the project `models/` directory."""

    def __init__(self, project_root: Path | None = None) -> None:
        self.logger = logging.getLogger("NIWIS.ModelRegistry")
        self.project_root = (project_root or Path(__file__).resolve().parents[1]).resolve()
        self.models_dir = self.project_root / "models"

    def _resolve(self, filename: str) -> Path:
        path = self.models_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Required model artifact not found: {path}")
        return path

    def load(self) -> Dict[str, Any]:
        self.logger.info("Loading NIWIS model registry")
        registry: Dict[str, Any] = {}

        registry["linear"] = joblib.load(self._resolve("linear_regression_spi3_model.pkl"))
        registry["multiple"] = joblib.load(self._resolve("multiple_linear_regression_spi3_model.pkl"))
        registry["poly"] = joblib.load(self._resolve("polynomial_regression_spi3_model.pkl"))
        registry["ridge"] = joblib.load(self._resolve("ridge_regression_spi3_model.pkl"))
        registry["lasso"] = joblib.load(self._resolve("lasso_regression_spi3_model.pkl"))
        registry["elastic"] = joblib.load(self._resolve("elastic_net_spi3_model.pkl"))
        registry["quantile"] = joblib.load(self._resolve("quantile_regression_spi3_models.pkl"))
        registry["poisson"] = joblib.load(self._resolve("poisson_regression_drought_days_model.pkl"))
        registry["cox"] = joblib.load(self._resolve("cox_drought_model.pkl"))

        self.logger.info("Model registry loaded successfully")
        return registry