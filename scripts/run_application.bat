@echo off
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
echo Starting CropNexa MLOps FastAPI Inference Server on http://localhost:8000 ...
uvicorn api.application:app --host 0.0.0.0 --port 8000
