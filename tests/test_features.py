"""Tests for the feature-engineering layer."""
import numpy as np
import pandas as pd

from risk_assessment.features import build_feature_matrix


def test_numeric_passthrough_and_nan_fill():
    df = pd.DataFrame({"age": [10, 20, np.nan], "value": [1.0, 2.0, 3.0]})
    X, order, cat_maps = build_feature_matrix(df)
    assert order == ["age", "value"]
    assert cat_maps == {}
    assert X["age"].tolist() == [10.0, 20.0, 0.0]  # NaN -> 0.0
    assert X.dtypes.apply(lambda d: d == float).all()


def test_categorical_encoding_is_learned_and_reused():
    train = pd.DataFrame({"construction_type": ["wood", "brick", "wood"]})
    X_train, order, cat_maps = build_feature_matrix(train)
    assert "construction_type" in cat_maps
    # Same mapping re-applied at scoring time keeps codes stable.
    score = pd.DataFrame({"construction_type": ["brick", "wood"]})
    X_score, _, _ = build_feature_matrix(score, feature_cols=order, cat_maps=cat_maps)
    train_codes = dict(zip(train["construction_type"], X_train["construction_type"]))
    assert X_score["construction_type"].tolist() == [train_codes["brick"], train_codes["wood"]]


def test_unseen_category_maps_to_minus_one():
    train = pd.DataFrame({"construction_type": ["wood", "brick"]})
    _, order, cat_maps = build_feature_matrix(train)
    score = pd.DataFrame({"construction_type": ["steel"]})  # unseen
    X_score, _, _ = build_feature_matrix(score, feature_cols=order, cat_maps=cat_maps)
    assert X_score["construction_type"].tolist() == [-1.0]


def test_id_and_timestamp_columns_are_dropped():
    df = pd.DataFrame({"policy_id": ["p1"], "timestamp": ["2022-01-01"], "age": [5]})
    _, order, _ = build_feature_matrix(df)
    assert order == ["age"]


def test_missing_requested_feature_filled_with_zero():
    df = pd.DataFrame({"age": [1, 2]})
    X, _, _ = build_feature_matrix(df, feature_cols=["age", "missing"])
    assert X["missing"].tolist() == [0.0, 0.0]
