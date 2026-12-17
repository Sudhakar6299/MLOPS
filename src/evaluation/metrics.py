"""
Cross-validation evaluation for CropNexa MLOps.

Uses 5-Fold StratifiedKFold (out-of-fold, leakage-safe) to compute:
- cv_macro_f1
- cv_balanced_accuracy
- top3_hit_rate
"""

from typing import Callable, Dict

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, top_k_accuracy_score
from sklearn.model_selection import StratifiedKFold


def evaluate_stratified_cv(
    model_factory: Callable[[], object],
    X: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    n_splits: int = 5,
    seed: int = 42,
) -> Dict[str, float]:
    """Run leakage-safe StratifiedKFold CV and return evaluation metrics."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_preds = np.zeros(len(y), dtype=int)
    oof_probs = np.zeros((len(y), n_classes), dtype=float)

    for train_idx, val_idx in skf.split(X, y):
        model = model_factory()
        model.fit(X[train_idx], y[train_idx])
        oof_preds[val_idx] = model.predict(X[val_idx])
        oof_probs[val_idx] = model.predict_proba(X[val_idx])

    macro_f1 = float(f1_score(y, oof_preds, average="macro"))
    bal_acc = float(balanced_accuracy_score(y, oof_preds))
    top3_acc = float(top_k_accuracy_score(y, oof_probs, k=min(3, n_classes), labels=list(range(n_classes))))
    return {
        "cv_macro_f1": round(macro_f1, 4),
        "cv_balanced_accuracy": round(bal_acc, 4),
        "top3_hit_rate": round(top3_acc, 4),
    }
