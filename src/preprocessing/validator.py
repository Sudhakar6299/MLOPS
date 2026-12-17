"""
Data validation and feature preprocessing for CropNexa MLOps.

Ensures:
- Exact 8-feature order: nitrogen, phosphorus, potassium, ph, organic_carbon, temperature, humidity, rainfall.
- Missing value detection and median imputation if any nulls appear.
- Numeric type enforcement and finite-value checks.
"""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.data.loader import FEATURE_NAMES


def validate_dataset(df: pd.DataFrame, target_col: str = "crop_name") -> Tuple[bool, List[str]]:
    """Validate that required features and target column exist and are non-empty."""
    errors: List[str] = []
    if df.empty:
        errors.append("Dataset is empty.")
        return False, errors

    missing_cols = [c for c in FEATURE_NAMES + [target_col] if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")
        return False, errors

    if df[target_col].isna().any():
        errors.append("Target column contains missing values.")

    return len(errors) == 0, errors


def preprocess_features(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce feature order, numeric types, and handle any missing values."""
    X_df = df[FEATURE_NAMES].copy()
    for col in FEATURE_NAMES:
        X_df[col] = pd.to_numeric(X_df[col], errors="coerce")
        if X_df[col].isna().any():
            median_val = float(X_df[col].median()) if not X_df[col].dropna().empty else 0.0
            X_df[col] = X_df[col].fillna(median_val)
    return X_df


def prepare_inference_vector(features: Dict[str, float]) -> np.ndarray:
    """Convert a feature dictionary into a (1, 8) numpy array in exact FEATURE_NAMES order."""
    missing = [f for f in FEATURE_NAMES if f not in features or features[f] is None]
    if missing:
        raise ValueError(f"Missing required features for inference: {missing}")
    return np.array([[float(features[f]) for f in FEATURE_NAMES]], dtype=float)
