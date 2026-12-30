"""Baseline and multi-family quantile/mean regression model builders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import QuantileRegressor, Ridge
from sklearn.pipeline import Pipeline

from src.preprocessing import RANDOM_STATE, build_preprocessing_pipeline


@dataclass(frozen=True)
class ModelSpec:
    """Configuration metadata for one baseline regressor."""

    key: str
    loss: str
    alpha: float | None
    label: str


DEFAULT_GBR_PARAMS: dict[str, Any] = {
    "n_estimators": 100,
    "learning_rate": 0.1,
    "max_depth": 3,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "subsample": 1.0,
    "random_state": RANDOM_STATE,
}

MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(key="mse", loss="squared_error", alpha=None, label="MSE (Mean)"),
    ModelSpec(key="q10", loss="quantile", alpha=0.1, label="Quantile (tau=0.1)"),
    ModelSpec(key="q50", loss="quantile", alpha=0.5, label="Quantile (tau=0.5)"),
    ModelSpec(key="q90", loss="quantile", alpha=0.9, label="Quantile (tau=0.9)"),
)


def build_gbr_pipeline(
    loss: str = "squared_error",
    alpha: float | None = None,
    **gbr_overrides: Any,
) -> Pipeline:
    """Build a StandardScaler + GradientBoostingRegressor pipeline.

    All architectural hyperparameters default to ``DEFAULT_GBR_PARAMS`` so the
    mean (squared_error) and quantile models differ only in the loss function.
    """
    params = {**DEFAULT_GBR_PARAMS, **gbr_overrides}

    if loss == "squared_error":
        estimator = GradientBoostingRegressor(loss="squared_error", **params)
    elif loss == "quantile":
        if alpha is None or not (0.0 < alpha < 1.0):
            raise ValueError(f"Quantile loss requires 0 < alpha < 1; got {alpha}.")
        estimator = GradientBoostingRegressor(loss="quantile", alpha=alpha, **params)
    else:
        raise ValueError(f"Unsupported loss '{loss}'. Use 'squared_error' or 'quantile'.")

    return build_preprocessing_pipeline(estimator)


def build_baseline_models(**gbr_overrides: Any) -> dict[str, Pipeline]:
    """Return the 4 baseline pipelines (MSE, tau=0.1, tau=0.5, tau=0.9)."""
    return {
        spec.key: build_gbr_pipeline(
            loss=spec.loss,
            alpha=spec.alpha,
            **gbr_overrides,
        )
        for spec in MODEL_SPECS
    }


# ---------------------------------------------------------------------------
# Meinshausen (2006) Quantile Regression Forests
# ---------------------------------------------------------------------------
class QuantileRandomForestRegressor(RegressorMixin, BaseEstimator):
    """Quantile Regression Forests (Meinshausen, 2006) on top of RandomForestRegressor.

    Computes the full conditional distribution weights from the terminal leaves
    of a standard MSE-trained random forest and extracts exact weighted quantiles.
    Because all quantiles share the same non-negative weight matrix and CDF,
    predicted quantiles are guaranteed to be monotonic (0% crossing).
    """

    def __init__(
        self,
        quantile: float = 0.5,
        n_estimators: int = 200,
        max_depth: int | None = None,
        min_samples_leaf: int = 1,
        max_features: float | int | str | None = 1.0,
        random_state: int | None = RANDOM_STATE,
        n_jobs: int = -1,
    ) -> None:
        self.quantile = quantile
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X: Any, y: Any) -> QuantileRandomForestRegressor:
        """Fit the underlying RandomForestRegressor and build the sparse leaf-weight matrix."""
        if not (0.0 < self.quantile < 1.0):
            raise ValueError(f"Quantile must lie in (0, 1); got {self.quantile}.")

        X_arr = np.ascontiguousarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(f"Mismatched lengths: X={X_arr.shape[0]}, y={y_arr.shape[0]}")

        # Sort training samples by ascending target so CDF indices match sorted y.
        order = np.argsort(y_arr, kind="mergesort")
        X_sorted = np.ascontiguousarray(X_arr[order], dtype=np.float64)
        y_sorted = y_arr[order]

        self.forest_ = RandomForestRegressor(
            criterion="squared_error",
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        self.forest_.fit(X_sorted, y_sorted)

        n_train = X_sorted.shape[0]
        leaf_ids = self.forest_.apply(X_sorted)
        n_trees = leaf_ids.shape[1]
        sample_cols = np.arange(n_train, dtype=np.int32)

        row_parts: list[np.ndarray] = []
        col_parts: list[np.ndarray] = []
        data_parts: list[np.ndarray] = []
        leaf_lookups: list[np.ndarray] = []
        offset = 0

        for t in range(n_trees):
            col_leaves = leaf_ids[:, t]
            unique_leaves, inverse, counts = np.unique(
                col_leaves, return_inverse=True, return_counts=True
            )
            node_count = int(self.forest_.estimators_[t].tree_.node_count)
            lookup = np.full(node_count, -1, dtype=np.int32)
            lookup[unique_leaves] = np.arange(len(unique_leaves), dtype=np.int32) + offset
            leaf_lookups.append(lookup)

            row_parts.append(inverse.astype(np.int32) + offset)
            col_parts.append(sample_cols)
            data_parts.append(1.0 / (n_trees * counts[inverse].astype(np.float64)))
            offset += len(unique_leaves)

        rows = np.concatenate(row_parts)
        cols = np.concatenate(col_parts)
        data = np.concatenate(data_parts)

        leaf_weights = csr_matrix(
            (data, (rows, cols)),
            shape=(offset, n_train),
            dtype=np.float64,
        )
        leaf_weights.sort_indices()

        self._y_sorted_ = y_sorted
        self._leaf_weights_ = leaf_weights
        self._leaf_lookup_ = leaf_lookups
        self._n_trees_ = n_trees
        self._total_leaves_ = offset
        self.n_features_in_ = X_arr.shape[1]
        return self

    def predict_quantiles(
        self,
        X: Any,
        quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
        chunk_size: int = 256,
    ) -> dict[float, np.ndarray]:
        """Predict multiple conditional quantiles simultaneously in bounded memory."""
        q_tuple = tuple(float(q) for q in quantiles)
        for q in q_tuple:
            if not (0.0 < q < 1.0):
                raise ValueError(f"All quantiles must lie in (0, 1); got {q}.")

        X_arr = np.ascontiguousarray(X, dtype=np.float64)
        n_test = X_arr.shape[0]
        test_leaves = self.forest_.apply(X_arr)

        mapped = np.empty_like(test_leaves, dtype=np.int32)
        for t in range(self._n_trees_):
            mapped[:, t] = self._leaf_lookup_[t][test_leaves[:, t]]

        if np.any(mapped < 0):
            raise RuntimeError("Encountered a test leaf with no training observations.")

        results = {q: np.empty(n_test, dtype=np.float64) for q in q_tuple}
        y_sorted = self._y_sorted_
        n_trees = self._n_trees_
        total_leaves = self._total_leaves_
        leaf_weights = self._leaf_weights_

        for start in range(0, n_test, chunk_size):
            end = min(start + chunk_size, n_test)
            chunk_len = end - start
            q_chunk = csr_matrix(
                (
                    np.ones(chunk_len * n_trees, dtype=np.float64),
                    mapped[start:end].ravel(),
                    np.arange(chunk_len + 1, dtype=np.int64) * n_trees,
                ),
                shape=(chunk_len, total_leaves),
            )
            w_chunk = (q_chunk @ leaf_weights).tocsr()
            w_chunk.sort_indices()
            indptr = w_chunk.indptr
            indices = w_chunk.indices
            data = w_chunk.data

            for r in range(chunk_len):
                s, e = indptr[r], indptr[r + 1]
                cols = indices[s:e]
                cdf = np.cumsum(data[s:e])
                total = cdf[-1]
                for q in q_tuple:
                    idx = int(np.searchsorted(cdf, q * total, side="left"))
                    if idx >= len(cols):
                        idx = len(cols) - 1
                    results[q][start + r] = y_sorted[cols[idx]]

        return results

    def predict(self, X: Any) -> np.ndarray:
        """Predict the configured single quantile."""
        return self.predict_quantiles(X, (self.quantile,))[self.quantile]


# ---------------------------------------------------------------------------
# Multi-family registry (4 model families)
# ---------------------------------------------------------------------------
MODEL_FAMILY_ORDER: tuple[str, ...] = ("linear", "gbr", "hgb", "qrf")

MODEL_FAMILY_LABELS: dict[str, str] = {
    "linear": "Linear (Ridge / QR)",
    "gbr": "Gradient Boosting",
    "hgb": "HistGradientBoosting",
    "qrf": "Random Forest / QRF",
}


def build_model_pipeline(
    family: str,
    loss: str = "squared_error",
    alpha: float | None = None,
    **overrides: Any,
) -> Pipeline:
    """Build a StandardScaler + regressor pipeline for any supported model family."""
    if loss not in ("squared_error", "quantile"):
        raise ValueError(f"Unsupported loss '{loss}'. Use 'squared_error' or 'quantile'.")
    if loss == "quantile" and (alpha is None or not (0.0 < alpha < 1.0)):
        raise ValueError(f"Quantile loss requires 0 < alpha < 1; got {alpha}.")

    if family == "linear":
        if loss == "squared_error":
            estimator = Ridge(random_state=RANDOM_STATE, **overrides)
        else:
            estimator = QuantileRegressor(quantile=alpha, solver="highs", **overrides)
    elif family == "gbr":
        params = {**DEFAULT_GBR_PARAMS, **overrides}
        if loss == "squared_error":
            estimator = GradientBoostingRegressor(loss="squared_error", **params)
        else:
            estimator = GradientBoostingRegressor(loss="quantile", alpha=alpha, **params)
    elif family == "hgb":
        if loss == "squared_error":
            estimator = HistGradientBoostingRegressor(
                loss="squared_error",
                early_stopping=False,
                random_state=RANDOM_STATE,
                **overrides,
            )
        else:
            estimator = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=alpha,
                early_stopping=False,
                random_state=RANDOM_STATE,
                **overrides,
            )
    elif family == "qrf":
        if loss == "squared_error":
            params = {
                "n_estimators": 200,
                "random_state": RANDOM_STATE,
                # Single-threaded to avoid nested parallelism inside GridSearchCV(n_jobs=-1).
                "n_jobs": 1,
                **overrides,
            }
            estimator = RandomForestRegressor(criterion="squared_error", **params)
        else:
            params = {
                "n_estimators": 200,
                "random_state": RANDOM_STATE,
                # Parallelized internally because QRF uses a manual CV loop in src/tuning.py.
                "n_jobs": -1,
                **overrides,
            }
            estimator = QuantileRandomForestRegressor(
                quantile=alpha if alpha is not None else 0.5,
                **params,
            )
    else:
        supported = ", ".join(MODEL_FAMILY_ORDER)
        raise ValueError(f"Unknown model family '{family}'. Expected one of: {supported}")

    return build_preprocessing_pipeline(estimator)


def get_param_grid(family: str, loss: str) -> dict[str, list[Any]]:
    """Return the cross-validation hyperparameter grid for (family, loss)."""
    if loss not in ("squared_error", "quantile"):
        raise ValueError(f"Unsupported loss '{loss}'. Use 'squared_error' or 'quantile'.")

    if family == "linear":
        if loss == "squared_error":
            return {"regressor__alpha": [0.0, 1e-3, 1e-2, 1e-1, 1.0, 10.0]}
        return {"regressor__alpha": [0.0, 1e-4, 1e-3, 1e-2, 1e-1]}

    if family == "gbr":
        return {
            "regressor__n_estimators": [100, 250],
            "regressor__learning_rate": [0.05, 0.1],
            "regressor__max_depth": [3, 5],
            "regressor__min_samples_leaf": [1, 5, 15],
        }

    if family == "hgb":
        return {
            "regressor__max_iter": [100, 250],
            "regressor__learning_rate": [0.05, 0.1],
            "regressor__max_leaf_nodes": [15, 31],
            "regressor__min_samples_leaf": [5, 15, 30],
        }

    if family == "qrf":
        return {
            "regressor__max_depth": [None, 10, 20],
            "regressor__min_samples_leaf": [1, 3, 10],
            "regressor__max_features": [1.0, 0.6],
        }

    supported = ", ".join(MODEL_FAMILY_ORDER)
    raise ValueError(f"Unknown model family '{family}'. Expected one of: {supported}")
