from __future__ import annotations

import pandas as pd
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

DEFAULT_HASH_BITS = 18  # 2**18 = 262,144 features


@dataclass(frozen=True)
class TaskSpec:
    name: str
    label_col: str
    prediction_col: str


APP_TASK = TaskSpec(name="app", label_col="label", prediction_col="prediction")
ATT_TASK = TaskSpec(name="att", label_col="attribution", prediction_col="prediction")


def split_features_label(df: pd.DataFrame, label_col: str) -> tuple[pd.DataFrame, Optional[pd.Series]]:
    if label_col in df.columns:
        y = df[label_col].astype(str)
        X = df.drop(columns=[label_col])
        return X, y
    return df.copy(), None


def infer_categorical_columns(df: pd.DataFrame) -> List[str]:
    # Treat object + boolean as categorical. IPs usually come as object.
    cat_cols = []
    for c in df.columns:
        if df[c].dtype == "object" or str(df[c].dtype) == "bool":
            cat_cols.append(c)
    return cat_cols


def infer_numeric_columns(df: pd.DataFrame, cat_cols: Iterable[str]) -> List[str]:
    cat_set = set(cat_cols)
    return [c for c in df.columns if c not in cat_set]
