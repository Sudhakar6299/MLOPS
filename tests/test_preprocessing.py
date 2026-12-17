import numpy as np
import pandas as pd
import pytest

from src.data.loader import FEATURE_NAMES, load_or_build_dataset
from src.preprocessing.validator import (
    prepare_inference_vector,
    preprocess_features,
    validate_dataset,
)


def test_dataset_loading_and_checksum():
    df1, cs1 = load_or_build_dataset(seed=42, samples_per_crop=10)
    df2, cs2 = load_or_build_dataset(seed=42, samples_per_crop=10)
    assert len(df1) == 180
    assert df1["crop_name"].nunique() == 18
    assert cs1 == cs2


def test_validate_dataset_success_and_failure():
    df, _ = load_or_build_dataset(seed=42, samples_per_crop=5)
    ok, errs = validate_dataset(df)
    assert ok is True
    assert errs == []

    bad_df = df.drop(columns=["nitrogen"])
    ok_bad, errs_bad = validate_dataset(bad_df)
    assert ok_bad is False
    assert len(errs_bad) > 0


def test_preprocess_features_handles_missing_and_order():
    df, _ = load_or_build_dataset(seed=42, samples_per_crop=5)
    df.loc[0, "nitrogen"] = np.nan
    X_df = preprocess_features(df)
    assert list(X_df.columns) == FEATURE_NAMES
    assert not X_df.isna().any().any()


def test_prepare_inference_vector():
    sample = {f: 10.0 for f in FEATURE_NAMES}
    vec = prepare_inference_vector(sample)
    assert vec.shape == (1, 8)

    with pytest.raises(ValueError):
        prepare_inference_vector({"nitrogen": 10.0})
