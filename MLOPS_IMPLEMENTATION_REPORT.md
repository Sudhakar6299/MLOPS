# CropNexa MLOps Implementation Report

## 1. Project Classification
**(A) Full Pipeline**: Data → Preprocessing → Model Training → Experiment Tracking → Model Versioning → Testing → Containerization → Deployment → Monitoring.

## 2. Dataset & Limitations
- **Source**: CropNexa ICAR/FAO agronomic ecological profiles across 18 major Indian crops (`src/data/crop_profiles.json`), optionally anchored with district Soil Health Card (SHC) distributions from SQLite (`CROPNEXA_DB_PATH`).
- **Dimensions**: 6,480 samples × 8 features (`nitrogen`, `phosphorus`, `potassium`, `ph`, `organic_carbon`, `temperature`, `humidity`, `rainfall`), target `crop_name` (18 classes).
- **Checksum (SHA-256)**: `a458f79a2cdd...`
- **Limitation**: The 6,480 training observations are synthetically generated from agronomic profile ranges rather than raw field-level plot trials.

## 3. Experiment Tracking (MLflow) & Model Versioning
- **Tracking URI**: `sqlite:///mlflow.db`
- **Experiment**: `cropnexa-crop-recommendation`
- **Observed Run Results (5-Fold StratifiedKFold)**:
  - **Random Forest (`v1`, MLflow Run `0d7b444efb124309a246168f2afde7b9`)**: `cv_macro_f1=0.6489`, `cv_balanced_accuracy=0.6515`, `top3_hit_rate=0.9114` (6.19s)
  - **XGBoost (`v1`, MLflow Run `9ec36f54b31149daa85118626c457166`)**: `cv_macro_f1=0.6417`, `cv_balanced_accuracy=0.6426`, `top3_hit_rate=0.9039` (28.66s)
- **Model Registry**: Stored in `models/registry/<model_name>/v1/` with `model.joblib`, `label_encoder.joblib`, and `manifest.json`.

## 4. Automated Testing & CI/CD
- **Test Suite**: `python -m pytest -v tests/` → **10 passed in 15.36s** (0 failures, 0 skipped).
- **CI/CD**: `.github/workflows/ci.yml` (pytest) and `.github/workflows/docker-build.yml` (Docker build).

## 5. Five-Slide Presentation Evidence
- **Slide 1 (Overview & Scope)**: Full pipeline classification; architecture in `README.md`; CropNexa source preserved read-only.
- **Slide 2 (Dataset & Environment)**: 6,480×8 dataset, `configs/training.yaml`, `requirements.txt`, `.env.example`, `Dockerfile`.
- **Slide 3 (Versioning & Tracking)**: MLflow runs `0d7b444efb124309a246168f2afde7b9` & `9ec36f54b31149daa85118626c457166`; `ModelRegistry` manifests.
- **Slide 4 (CI & Testing)**: `.github/workflows/ci.yml` + 10/10 passing pytest results.
- **Slide 5 (Deployment, Monitoring & Lessons)**: FastAPI `/api/recommend` & `/api/monitoring/metrics` with JSONL logs (`logs/inference.jsonl`). Lessons: (1) MLflow 3.18+ requires `skops_trusted_types` for sklearn trees; (2) `python -m pytest` ensures local package resolution; (3) synthetic agronomic sampling requires explicit checksum & limitation documentation.
- **Appendix**: Repo `https://github.com/Sudhakar6299/MLOPS`, setup `pip install -r requirements.txt`, launch `uvicorn api.application:app --host 0.0.0.0 --port 8000`, test `python -m pytest -v tests/`.
