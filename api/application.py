"""
FastAPI Inference Application for CropNexa MLOps.

Endpoints:
- GET  /health
- POST /api/recommend
- GET  /api/monitoring/metrics
- GET  /api/models/versions
"""

import os
import time
import uuid
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.inference.predictor import CropPredictor
from src.monitoring.logger import InferenceMonitor

app = FastAPI(
    title="CropNexa MLOps Inference API",
    version="1.0.0",
    description="Reproducible MLOps inference service for CropNexa Smart Crop Recommendation.",
)

REGISTRY_DIR = os.getenv("MODEL_REGISTRY_DIR", "models/registry")
ACTIVE_VERSION = os.getenv("ACTIVE_MODEL_VERSION", "latest")

monitor = InferenceMonitor(log_file=os.getenv("INFERENCE_LOG_FILE", "logs/inference.jsonl"))
_predictor: Optional[CropPredictor] = None


def get_predictor() -> CropPredictor:
    global _predictor
    if _predictor is None:
        _predictor = CropPredictor(registry_dir=REGISTRY_DIR, version=ACTIVE_VERSION)
    return _predictor


class PredictRequest(BaseModel):
    nitrogen: float = Field(..., ge=0, le=600)
    phosphorus: float = Field(..., ge=0, le=200)
    potassium: float = Field(..., ge=0, le=500)
    ph: float = Field(..., ge=3.5, le=10.0)
    organic_carbon: float = Field(..., ge=0.0, le=5.0)
    temperature: float = Field(..., ge=-10.0, le=55.0)
    humidity: float = Field(..., ge=0.0, le=100.0)
    rainfall: float = Field(..., ge=0.0, le=6000.0)
    model_choice: str = Field("ensemble", pattern="^(ensemble|random_forest|xgboost)$")
    top_k: int = Field(3, ge=1, le=18)


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "healthy", "service": "cropnexa-mlops-api"}


@app.post("/api/recommend")
def recommend(req: PredictRequest) -> Dict[str, Any]:
    request_id = str(uuid.uuid4())
    t0 = time.perf_counter()
    try:
        predictor = get_predictor()
        features = {
            "nitrogen": req.nitrogen,
            "phosphorus": req.phosphorus,
            "potassium": req.potassium,
            "ph": req.ph,
            "organic_carbon": req.organic_carbon,
            "temperature": req.temperature,
            "humidity": req.humidity,
            "rainfall": req.rainfall,
        }
        result = predictor.predict(features, model_choice=req.model_choice, top_k=req.top_k)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        monitor.record_event(
            request_id=request_id,
            model_version=result["model_version"],
            status="success",
            latency_ms=latency_ms,
        )
        result["request_id"] = request_id
        result["latency_ms"] = round(latency_ms, 3)
        return result
    except Exception as exc:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        monitor.record_event(
            request_id=request_id,
            model_version="unknown",
            status="error",
            latency_ms=latency_ms,
            error=str(exc),
        )
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/monitoring/metrics")
def monitoring_metrics() -> Dict[str, Any]:
    return monitor.get_metrics()


@app.get("/api/models/versions")
def model_versions() -> Dict[str, List[Dict[str, Any]]]:
    predictor = get_predictor()
    return {
        "random_forest": predictor.registry.list_versions("random_forest"),
        "xgboost": predictor.registry.list_versions("xgboost"),
    }
