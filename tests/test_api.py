from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from api.application import app
from src.training.versioning import ModelRegistry

client = TestClient(app)


def _has_trained_model() -> bool:
    versions = ModelRegistry("models/registry").list_versions("random_forest")
    return any((Path(v["artifact_location"]) / "model.joblib").exists() for v in versions)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "healthy"


@pytest.mark.skipif(
    not _has_trained_model(),
    reason="Trained model artifacts not present in models/registry",
)
def test_recommend_and_monitoring_endpoints():
    payload = {
        "nitrogen": 90.0,
        "phosphorus": 42.0,
        "potassium": 43.0,
        "ph": 6.5,
        "organic_carbon": 0.65,
        "temperature": 25.0,
        "humidity": 80.0,
        "rainfall": 200.0,
        "model_choice": "ensemble",
        "top_k": 3,
    }
    resp = client.post("/api/recommend", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "recommended_crop" in data
    assert "request_id" in data
    assert len(data["top_recommendations"]) == 3

    mon = client.get("/api/monitoring/metrics")
    assert mon.status_code == 200
    assert mon.json()["request_count"] >= 1


def test_recommend_validation_error():
    bad_payload = {"nitrogen": -50.0}
    resp = client.post("/api/recommend", json=bad_payload)
    assert resp.status_code == 422
