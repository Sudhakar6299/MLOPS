"""
End-to-end reproducible training pipeline for CropNexa MLOps.

Usage:
    python -m src.training.train --config configs/training.yaml
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import shap
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from src.data.loader import FEATURE_LABELS, FEATURE_NAMES, load_or_build_dataset
from src.evaluation.metrics import evaluate_stratified_cv
from src.preprocessing.validator import preprocess_features, validate_dataset
from src.tracking.mlflow_tracker import configure_mlflow, log_model_run
from src.training.versioning import ModelRegistry


def extract_shap_matrix(shap_vals: Any, n_samples: int, n_features: int, pred_classes: np.ndarray) -> np.ndarray:
    """Handle SHAP return formats across versions."""
    if isinstance(shap_vals, list):
        out = np.zeros((n_samples, n_features), dtype=float)
        for i in range(n_samples):
            out[i] = shap_vals[int(pred_classes[i])][i]
        return out
    arr = np.asarray(shap_vals)
    if arr.ndim == 3:
        out = np.zeros((n_samples, n_features), dtype=float)
        for i in range(n_samples):
            out[i] = arr[i, :, int(pred_classes[i])]
        return out
    return arr


def run_training(config_path: Path | str = "configs/training.yaml", enable_mlflow: bool = True) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg.get("seed", 42))
    samples_per_crop = int(cfg.get("samples_per_crop", 360))
    cv_folds = int(cfg.get("cv_folds", 5))

    df, checksum = load_or_build_dataset(seed=seed, samples_per_crop=samples_per_crop)
    is_valid, errors = validate_dataset(df, target_col=cfg.get("target", "crop_name"))
    if not is_valid:
        raise ValueError(f"Dataset validation failed: {errors}")

    X_df = preprocess_features(df)
    X = X_df.values
    le = LabelEncoder()
    y = le.fit_transform(df[cfg.get("target", "crop_name")])
    n_classes = len(le.classes_)

    rf_params = cfg["models"]["random_forest"]
    xgb_params = cfg["models"]["xgboost"]

    rf_factory = lambda: RandomForestClassifier(**rf_params)
    xgb_factory = lambda: XGBClassifier(**xgb_params)

    print(f"[DATA] Loaded {len(df)} samples across {n_classes} crops (checksum: {checksum[:12]}...)")
    print(f"[EVAL] Running {cv_folds}-fold StratifiedKFold validation...")

    t0 = time.perf_counter()
    rf_metrics = evaluate_stratified_cv(rf_factory, X, y, n_classes, n_splits=cv_folds, seed=seed)
    rf_model = rf_factory()
    rf_model.fit(X, y)
    rf_duration = time.perf_counter() - t0
    print(f"  Random Forest OOF: {rf_metrics} ({rf_duration:.2f}s)")

    t1 = time.perf_counter()
    xgb_metrics = evaluate_stratified_cv(xgb_factory, X, y, n_classes, n_splits=cv_folds, seed=seed)
    xgb_model = xgb_factory()
    xgb_model.fit(X, y)
    xgb_duration = time.perf_counter() - t1
    print(f"  XGBoost       OOF: {xgb_metrics} ({xgb_duration:.2f}s)")

    registry = ModelRegistry("models/registry")
    rf_manifest = registry.save_model(
        model_name="random_forest",
        model=rf_model,
        label_encoder=le,
        dataset_checksum=checksum,
        config=rf_params,
        metrics=rf_metrics,
    )
    xgb_manifest = registry.save_model(
        model_name="xgboost",
        model=xgb_model,
        label_encoder=le,
        dataset_checksum=checksum,
        config=xgb_params,
        metrics=xgb_metrics,
    )

    # Generate SHAP global explainability & metadata
    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    shap_n = int(cfg.get("shap", {}).get("samples_per_crop", 12))
    sample_df = df.groupby("crop_name").sample(n=shap_n, random_state=seed).reset_index(drop=True)
    X_sample = sample_df[FEATURE_NAMES].values
    pred_cls = xgb_model.predict(X_sample)

    explainer = shap.TreeExplainer(xgb_model)
    shap_raw = explainer.shap_values(X_sample)
    shap_pred = extract_shap_matrix(shap_raw, len(X_sample), len(FEATURE_NAMES), pred_cls)
    mean_abs_shap = np.mean(np.abs(shap_pred), axis=0)

    global_importance = []
    for idx, feat in enumerate(FEATURE_NAMES):
        global_importance.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS[feat],
                "rf_importance": round(float(rf_model.feature_importances_[idx]), 4),
                "xgb_importance": round(float(xgb_model.feature_importances_[idx]), 4),
                "mean_abs_shap": round(float(mean_abs_shap[idx]), 4),
            }
        )
    global_importance.sort(key=lambda d: d["mean_abs_shap"], reverse=True)

    shap_path = artifacts_dir / "shap_global.json"
    shap_path.write_text(json.dumps({"global_feature_importance": global_importance}, indent=2), encoding="utf-8")

    f_mins = X_df.min().to_dict()
    f_maxs = X_df.max().to_dict()
    metadata = {
        "feature_names": FEATURE_NAMES,
        "feature_labels": FEATURE_LABELS,
        "classes": list(le.classes_),
        "n_samples": int(len(df)),
        "n_crops": int(n_classes),
        "dataset_checksum": checksum,
        "validation_scheme": f"{cv_folds}-Fold StratifiedKFold (Out-of-Fold, leakage-safe)",
        "models": {
            "random_forest": {"version": rf_manifest["version"], **rf_metrics},
            "xgboost": {"version": xgb_manifest["version"], **xgb_metrics},
        },
        "feature_bounds": {f: {"min": float(f_mins[f]), "max": float(f_maxs[f])} for f in FEATURE_NAMES},
    }
    meta_path = artifacts_dir / "model_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    run_ids = {}
    if enable_mlflow:
        configure_mlflow()
        run_ids["random_forest"] = log_model_run(
            model_name="random_forest",
            model=rf_model,
            hyperparams=rf_params,
            metrics=rf_metrics,
            seed=seed,
            dataset_checksum=checksum,
            n_samples=len(df),
            n_crops=n_classes,
            training_duration_sec=rf_duration,
            model_version=rf_manifest["version"],
            X_sample=X_sample,
            artifact_paths=[meta_path, shap_path],
        )
        run_ids["xgboost"] = log_model_run(
            model_name="xgboost",
            model=xgb_model,
            hyperparams=xgb_params,
            metrics=xgb_metrics,
            seed=seed,
            dataset_checksum=checksum,
            n_samples=len(df),
            n_crops=n_classes,
            training_duration_sec=xgb_duration,
            model_version=xgb_manifest["version"],
            X_sample=X_sample,
            artifact_paths=[meta_path, shap_path],
        )
        print(f"[MLFLOW] Logged runs: {run_ids}")

    return {
        "dataset_checksum": checksum,
        "rf_manifest": rf_manifest,
        "xgb_manifest": xgb_manifest,
        "mlflow_run_ids": run_ids,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CropNexa MLOps Training Pipeline")
    parser.add_argument("--config", type=str, default="configs/training.yaml")
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow logging")
    args = parser.parse_args()
    run_training(config_path=args.config, enable_mlflow=not args.no_mlflow)
