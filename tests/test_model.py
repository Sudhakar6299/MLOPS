from pathlib import Path
import pytest

from src.inference.predictor import CropPredictor


@pytest.mark.skipif(
    not Path("models/registry/random_forest/v1/model.joblib").exists(),
    reason="Trained model artifacts not present in models/registry",
)
def test_predictor_inference_all_modes():
    predictor = CropPredictor("models/registry", version="latest")
    sample = {
        "nitrogen": 90.0,
        "phosphorus": 42.0,
        "potassium": 43.0,
        "ph": 6.5,
        "organic_carbon": 0.65,
        "temperature": 25.0,
        "humidity": 80.0,
        "rainfall": 200.0,
    }
    for mode in ("ensemble", "random_forest", "xgboost"):
        res = predictor.predict(sample, model_choice=mode, top_k=3)
        assert "recommended_crop" in res
        assert 0.0 <= res["confidence"] <= 1.0
        assert len(res["top_recommendations"]) == 3
