"""
MLflow experiment tracking for CropNexa MLOps.

Logs:
- Experiment name & Run ID
- Model algorithm & hyperparameters
- Random seed & dataset checksum/dimensions
- Training duration
- Evaluation metrics (cv_macro_f1, cv_balanced_accuracy, top3_hit_rate)
- Model artifacts & signature
- Model version information
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional

import mlflow
import mlflow.sklearn
import mlflow.xgboost
import numpy as np
import yaml
from mlflow.models import infer_signature


def load_mlflow_config(config_path: Path | str = "configs/mlflow.yaml") -> Dict[str, Any]:
    path = Path(config_path)
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def configure_mlflow(config_path: Path | str = "configs/mlflow.yaml") -> str:
    cfg = load_mlflow_config(config_path)
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", cfg.get("tracking_uri", "sqlite:///mlflow.db"))
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", cfg.get("experiment_name", "cropnexa-crop-recommendation"))
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    return experiment_name


def log_model_run(
    model_name: str,
    model: Any,
    hyperparams: Dict[str, Any],
    metrics: Dict[str, float],
    seed: int,
    dataset_checksum: str,
    n_samples: int,
    n_crops: int,
    training_duration_sec: float,
    model_version: str,
    X_sample: Optional[np.ndarray] = None,
    artifact_paths: Optional[list[Path]] = None,
) -> str:
    """Log a training run to MLflow and return the run_id."""
    with mlflow.start_run(run_name=f"{model_name}-{model_version}") as run:
        mlflow.log_param("algorithm", model_name)
        mlflow.log_param("random_seed", seed)
        mlflow.log_param("dataset_checksum", dataset_checksum[:16])
        mlflow.log_param("n_samples", n_samples)
        mlflow.log_param("n_crops", n_crops)
        mlflow.log_param("model_version", model_version)
        for k, v in hyperparams.items():
            mlflow.log_param(f"hp_{k}", v)

        mlflow.log_metric("training_duration_sec", round(training_duration_sec, 3))
        for k, v in metrics.items():
            mlflow.log_metric(k, v)

        signature = None
        if X_sample is not None:
            preds = model.predict(X_sample[:5])
            signature = infer_signature(X_sample[:5], preds)

        if "xgboost" in model_name.lower():
            mlflow.xgboost.log_model(model, name="model", signature=signature)
        else:
            mlflow.sklearn.log_model(
                model,
                name="model",
                signature=signature,
                skops_trusted_types=["sklearn.tree._tree.Tree"],
            )

        if artifact_paths:
            for p in artifact_paths:
                if Path(p).exists():
                    mlflow.log_artifact(str(p))

        return run.info.run_id
