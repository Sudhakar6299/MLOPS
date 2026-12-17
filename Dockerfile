FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY configs/ configs/
COPY src/ src/
COPY api/ api/
COPY tests/ tests/

# Train and register initial versioned models inside image so API is immediately ready
RUN python -m src.training.train --config configs/training.yaml --no-mlflow

EXPOSE 8000

CMD ["uvicorn", "api.application:app", "--host", "0.0.0.0", "--port", "8000"]
