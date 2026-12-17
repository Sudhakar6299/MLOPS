# CropNexa – MLOps Implementation

Reproducible MLOps pipeline for the **CropNexa AI-Based Smart Crop Recommendation System** (8 soil/climate features, 18 Indian crops, Random Forest + XGBoost + Ensemble inference, MLflow experiment tracking, versioned model registry, FastAPI inference & monitoring, pytest suite, Docker, and GitHub Actions CI/CD).

## Architecture

```
Data (ICAR/FAO Profiles + Optional SQLite SHC)
   └─▶ Validation & Preprocessing (8 features)
         └─▶ 5-Fold StratifiedKFold Training (RF + XGBoost)
               ├─▶ MLflow Tracking (sqlite:///mlflow.db)
               ├─▶ Versioned Model Registry (models/registry/<model>/vN/)
               └─▶ SHAP Global Explainability (artifacts/shap_global.json)
                     └─▶ FastAPI Inference (/api/recommend) + Monitoring (/api/monitoring/metrics)
```

## Quick Start

```bash
# 1. Setup environment
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env

# 2. Run training pipeline (with MLflow tracking)
python -m src.training.train --config configs/training.yaml

# 3. Launch MLflow UI
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

# 4. Run automated tests
python -m pytest -v tests/

# 5. Launch FastAPI inference server
uvicorn api.application:app --host 0.0.0.0 --port 8000
```

## Docker

```bash
docker build -t cropnexa-mlops:latest .
docker run -p 8000:8000 cropnexa-mlops:latest
```
