from pathlib import Path

from src.evaluation.metrics import evaluate_stratified_cv
from src.data.loader import load_or_build_dataset
from src.preprocessing.validator import preprocess_features
from src.training.versioning import ModelRegistry
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder


def test_stratified_cv_metrics():
    df, _ = load_or_build_dataset(seed=42, samples_per_crop=15)
    X = preprocess_features(df).values
    le = LabelEncoder()
    y = le.fit_transform(df["crop_name"])
    metrics = evaluate_stratified_cv(
        lambda: RandomForestClassifier(n_estimators=20, random_state=42),
        X,
        y,
        n_classes=len(le.classes_),
        n_splits=3,
        seed=42,
    )
    assert 0.0 <= metrics["cv_macro_f1"] <= 1.0
    assert 0.0 <= metrics["cv_balanced_accuracy"] <= 1.0
    assert 0.0 <= metrics["top3_hit_rate"] <= 1.0


def test_model_registry_versioning(tmp_path: Path):
    registry = ModelRegistry(tmp_path)
    le = LabelEncoder().fit(["Rice", "Wheat", "Maize"])
    m1 = registry.save_model(
        model_name="random_forest",
        model={"dummy": 1},
        label_encoder=le,
        dataset_checksum="abc123",
        config={"n_estimators": 10},
        metrics={"cv_macro_f1": 0.8},
    )
    m2 = registry.save_model(
        model_name="random_forest",
        model={"dummy": 2},
        label_encoder=le,
        dataset_checksum="def456",
        config={"n_estimators": 20},
        metrics={"cv_macro_f1": 0.85},
    )
    assert m1["version"] == "v1"
    assert m2["version"] == "v2"
    versions = registry.list_versions("random_forest")
    assert len(versions) == 2

    loaded_v1, _, man_v1 = registry.load_model("random_forest", version="v1")
    assert loaded_v1["dummy"] == 1
    assert man_v1["version"] == "v1"

    loaded_latest, _, man_latest = registry.load_model("random_forest", version="latest")
    assert loaded_latest["dummy"] == 2
    assert man_latest["version"] == "v2"
