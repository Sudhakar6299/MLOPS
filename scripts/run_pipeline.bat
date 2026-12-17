@echo off
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
echo Running CropNexa MLOps training pipeline with MLflow tracking...
python -m src.training.train --config configs/training.yaml
