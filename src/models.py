"""Baseline Gradient Boosting Regressor model builders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sklearn.ensemble import GradientBoostingRegressor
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
