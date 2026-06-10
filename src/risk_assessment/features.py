"""Feature engineering: turn a raw policy DataFrame into a numeric matrix.

Numeric columns are passed through (NaNs filled with 0). Categorical columns
are integer-encoded using a learned ``cat_maps`` mapping so that the exact same
encoding can be re-applied at scoring time. Unseen categories map to ``-1``.
"""
from __future__ import annotations

import pandas as pd

# Columns that are identifiers / metadata, never used as model features.
DROP_COLUMNS = ("policy_id", "timestamp")


def build_feature_matrix(df: pd.DataFrame, feature_cols=None, cat_maps=None):
    """Build a numeric feature matrix from ``df``.

    Args:
        df: Raw input frame.
        feature_cols: Optional explicit list of columns to use. When ``None`` the
            columns are inferred from ``df`` (excluding the internal ``_label``).
        cat_maps: Optional pre-learned categorical encodings. When ``None`` they
            are learned from ``df`` and returned, so training and scoring stay
            consistent.

    Returns:
        Tuple of ``(X, feature_order, cat_maps_out)`` where ``X`` is the numeric
        DataFrame, ``feature_order`` is the ordered list of columns and
        ``cat_maps_out`` is the (possibly newly learned) categorical encoding.
    """
    df = df.copy()
    for c in DROP_COLUMNS:
        if c in df.columns:
            df = df.drop(columns=[c])
    if feature_cols is None:
        feature_cols = [c for c in df.columns if c != "_label"]
    cat_maps_out = {} if cat_maps is None else dict(cat_maps)
    X = pd.DataFrame(index=df.index)
    for col in feature_cols:
        if col not in df.columns:
            X[col] = 0.0
            continue
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            X[col] = s.fillna(0.0).astype(float)
        else:
            if col not in cat_maps_out:
                unique_vals = s.dropna().unique()
                if len(unique_vals) == 0:
                    cat_maps_out[col] = []
                else:
                    cat_maps_out[col] = list(pd.Series(unique_vals).astype(str))
            mapping = {v: i for i, v in enumerate(cat_maps_out[col])}
            X[col] = s.fillna("").astype(str).map(lambda v: mapping.get(v, -1)).astype(float)
    return X, list(X.columns), cat_maps_out
