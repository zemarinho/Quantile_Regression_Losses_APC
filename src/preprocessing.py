"""Train/test splitting and leak-free preprocessing utilities."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import PROCESSED_DATA_DIR

RANDOM_STATE = 42
TEST_SIZE = 0.2


def validate_features_target(X: pd.DataFrame, y: pd.Series) -> None:
    """Validate that features and target contain no missing values and align."""
    if len(X) != len(y):
        raise ValueError(f"Mismatched lengths: X={len(X)}, y={len(y)}")
    if len(X) == 0:
        raise ValueError("Dataset is empty.")
    if X.isna().any().any():
        raise ValueError("Feature matrix X contains missing values.")
    if y.isna().any():
        raise ValueError("Target series y contains missing values.")


def split_train_test(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    dataset_key: str | None = None,
    save_indices: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform a reproducible 80/20 train/test split and validate outputs."""
    validate_features_target(X, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )

    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Column mismatch between X_train and X_test.")

    if save_indices and dataset_key is not None:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        split_meta = {
            "dataset_key": dataset_key,
            "test_size": test_size,
            "random_state": random_state,
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "train_indices": [int(i) for i in X_train.index],
            "test_indices": [int(i) for i in X_test.index],
        }
        split_path = PROCESSED_DATA_DIR / f"{dataset_key}_split_indices.json"
        split_path.write_text(json.dumps(split_meta, indent=2), encoding="utf-8")

    return X_train, X_test, y_train, y_test


def build_preprocessing_pipeline(estimator: BaseEstimator) -> Pipeline:
    """Wrap an estimator with a StandardScaler fit exclusively on training data."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("regressor", estimator),
        ]
    )
