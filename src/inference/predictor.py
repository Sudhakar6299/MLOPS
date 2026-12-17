"""
Inference engine for CropNexa MLOps.

Preserves CropNexa's 8-feature order and supports:
- random_forest
- xgboost
- ensemble (average of RF + XGBoost predicted probabilities)
"""

from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.preprocessing.validator import prepare_inference_vector
from src.training.versioning import ModelRegistry


class CropPredictor:
    """Loads versioned CropNexa models and serves top-K crop recommendations."""

    def __init__(self, registry_dir: Path | str = "models/registry", version: str = "latest"):
        self.registry = ModelRegistry(registry_dir)
        self.rf_model, self.le, self.rf_manifest = self.registry.load_model("random_forest", version=version)
        self.xgb_model, _, self.xgb_manifest = self.registry.load_model("xgboost", version=version)

    def predict(
        self,
        features: Dict[str, float],
        model_choice: str = "ensemble",
        top_k: int = 3,
    ) -> Dict[str, Any]:
        X = prepare_inference_vector(features)

        if model_choice == "random_forest":
            probs = self.rf_model.predict_proba(X)[0]
            model_version = f"random_forest:{self.rf_manifest['version']}"
        elif model_choice == "xgboost":
            probs = self.xgb_model.predict_proba(X)[0]
            model_version = f"xgboost:{self.xgb_manifest['version']}"
        elif model_choice == "ensemble":
            rf_probs = self.rf_model.predict_proba(X)[0]
            xgb_probs = self.xgb_model.predict_proba(X)[0]
            probs = (rf_probs + xgb_probs) / 2.0
            model_version = f"ensemble(rf:{self.rf_manifest['version']},xgb:{self.xgb_manifest['version']})"
        else:
            raise ValueError(f"Unsupported model_choice: {model_choice}")

        top_indices = np.argsort(probs)[::-1][:top_k]
        recommendations: List[Dict[str, Any]] = []
        for idx in top_indices:
            recommendations.append(
                {
                    "crop_name": str(self.le.inverse_transform([idx])[0]),
                    "confidence": round(float(probs[idx]), 4),
                }
            )

        return {
            "recommended_crop": recommendations[0]["crop_name"],
            "confidence": recommendations[0]["confidence"],
            "top_recommendations": recommendations,
            "model_choice": model_choice,
            "model_version": model_version,
        }
