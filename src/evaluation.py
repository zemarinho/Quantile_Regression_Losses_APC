"""Evaluation metrics for point accuracy, quantile calibration, and intervals."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import (
    mean_absolute_error,
    mean_pinball_loss,
    root_mean_squared_error,
)

QUANTILE_LEVELS: tuple[float, ...] = (0.1, 0.5, 0.9)


def _to_1d_float(values: ArrayLike, name: str) -> np.ndarray:
    """Convert array-like input to a validated 1D float NumPy array."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D array for '{name}', got shape {arr.shape}.")
    if np.isnan(arr).any() or np.isinf(arr).any():
        raise ValueError(f"Array '{name}' contains NaN or infinite values.")
    return arr


def compute_rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute Root Mean Squared Error in original target units."""
    yt = _to_1d_float(y_true, "y_true")
    yp = _to_1d_float(y_pred, "y_pred")
    return float(root_mean_squared_error(yt, yp))


def compute_mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute Mean Absolute Error in original target units."""
    yt = _to_1d_float(y_true, "y_true")
    yp = _to_1d_float(y_pred, "y_pred")
    return float(mean_absolute_error(yt, yp))


def compute_pinball_loss(
    y_true: ArrayLike, y_pred: ArrayLike, alpha: float
) -> float:
    """Compute mean pinball (quantile) loss for quantile level alpha in (0, 1)."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"Quantile level alpha must lie in (0, 1); got {alpha}.")
    yt = _to_1d_float(y_true, "y_true")
    yp = _to_1d_float(y_pred, "y_pred")
    return float(mean_pinball_loss(yt, yp, alpha=alpha))


def compute_picp(
    y_true: ArrayLike, q_low: ArrayLike, q_high: ArrayLike
) -> float:
    """Compute Prediction Interval Coverage Probability (%) for [q_low, q_high].

    Evaluated directly on un-sorted quantile predictions.
    """
    yt = _to_1d_float(y_true, "y_true")
    ql = _to_1d_float(q_low, "q_low")
    qh = _to_1d_float(q_high, "q_high")
    covered = (yt >= ql) & (yt <= qh)
    return float(100.0 * np.mean(covered))


def compute_mpiw(q_low: ArrayLike, q_high: ArrayLike) -> float:
    """Compute Mean Prediction Interval Width mean(q_high - q_low).

    Evaluated directly on un-sorted quantile predictions.
    """
    ql = _to_1d_float(q_low, "q_low")
    qh = _to_1d_float(q_high, "q_high")
    return float(np.mean(qh - ql))


def compute_quantile_crossing_rate(
    q10: ArrayLike, q50: ArrayLike, q90: ArrayLike
) -> dict[str, float]:
    """Compute quantile crossing percentages BEFORE any sorting.

    A sample exhibits quantile crossing if any of:
        q10 > q50, q50 > q90, or q10 > q90.
    """
    p10 = _to_1d_float(q10, "q10")
    p50 = _to_1d_float(q50, "q50")
    p90 = _to_1d_float(q90, "q90")

    cross_10_50 = p10 > p50
    cross_50_90 = p50 > p90
    cross_10_90 = p10 > p90
    cross_any = cross_10_50 | cross_50_90 | cross_10_90

    return {
        "crossing_rate_pct": float(100.0 * np.mean(cross_any)),
        "crossing_q10_q50_pct": float(100.0 * np.mean(cross_10_50)),
        "crossing_q50_q90_pct": float(100.0 * np.mean(cross_50_90)),
        "crossing_q10_q90_pct": float(100.0 * np.mean(cross_10_90)),
        "n_crossing_samples": int(np.sum(cross_any)),
    }


def compute_empirical_tail_rates(
    y_true: ArrayLike, q10: ArrayLike, q50: ArrayLike, q90: ArrayLike
) -> dict[str, float]:
    """Compute empirical proportion (%) of y_true <= predicted quantile."""
    yt = _to_1d_float(y_true, "y_true")
    p10 = _to_1d_float(q10, "q10")
    p50 = _to_1d_float(q50, "q50")
    p90 = _to_1d_float(q90, "q90")

    return {
        "empirical_below_q10_pct": float(100.0 * np.mean(yt <= p10)),
        "empirical_below_q50_pct": float(100.0 * np.mean(yt <= p50)),
        "empirical_below_q90_pct": float(100.0 * np.mean(yt <= p90)),
    }


def evaluate_predictions(
    y_true: ArrayLike, predictions: dict[str, ArrayLike]
) -> dict[str, float]:
    """Evaluate all baseline metrics on test predictions for one dataset."""
    yt = _to_1d_float(y_true, "y_true")
    y_mse = _to_1d_float(predictions["mse"], "mse")
    y_q10 = _to_1d_float(predictions["q10"], "q10")
    y_q50 = _to_1d_float(predictions["q50"], "q50")
    y_q90 = _to_1d_float(predictions["q90"], "q90")

    # Compute crossing and interval metrics strictly BEFORE any sorting.
    crossing = compute_quantile_crossing_rate(y_q10, y_q50, y_q90)
    tails = compute_empirical_tail_rates(yt, y_q10, y_q50, y_q90)

    return {
        "mse_rmse": compute_rmse(yt, y_mse),
        "q50_rmse": compute_rmse(yt, y_q50),
        "mse_mae": compute_mae(yt, y_mse),
        "q50_mae": compute_mae(yt, y_q50),
        "mse_pinball_01": compute_pinball_loss(yt, y_mse, alpha=0.1),
        "mse_pinball_05": compute_pinball_loss(yt, y_mse, alpha=0.5),
        "mse_pinball_09": compute_pinball_loss(yt, y_mse, alpha=0.9),
        "q10_pinball_01": compute_pinball_loss(yt, y_q10, alpha=0.1),
        "q50_pinball_05": compute_pinball_loss(yt, y_q50, alpha=0.5),
        "q90_pinball_09": compute_pinball_loss(yt, y_q90, alpha=0.9),
        "picp_80_pct": compute_picp(yt, y_q10, y_q90),
        "mpiw_80": compute_mpiw(y_q10, y_q90),
        **crossing,
        **tails,
    }


def sort_quantile_predictions(
    q10: ArrayLike, q50: ArrayLike, q90: ArrayLike
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply post-hoc sorting so that q10 <= q50 <= q90 for every sample."""
    p10 = _to_1d_float(q10, "q10")
    p50 = _to_1d_float(q50, "q50")
    p90 = _to_1d_float(q90, "q90")
    stacked = np.vstack([p10, p50, p90])
    sorted_arr = np.sort(stacked, axis=0)
    return sorted_arr[0], sorted_arr[1], sorted_arr[2]


def evaluate_predictions_with_sorting(
    y_true: ArrayLike, predictions: dict[str, ArrayLike]
) -> dict[str, float]:
    """Evaluate raw (pre-sorting) and post-hoc sorted quantile metrics."""
    yt = _to_1d_float(y_true, "y_true")
    y_q10 = _to_1d_float(predictions["q10"], "q10")
    y_q50 = _to_1d_float(predictions["q50"], "q50")
    y_q90 = _to_1d_float(predictions["q90"], "q90")

    base = evaluate_predictions(yt, predictions)
    mean_pinball = (
        base["q10_pinball_01"] + base["q50_pinball_05"] + base["q90_pinball_09"]
    ) / 3.0

    s10, s50, s90 = sort_quantile_predictions(y_q10, y_q50, y_q90)
    sorted_tails = compute_empirical_tail_rates(yt, s10, s50, s90)
    sorted_q10_pb = compute_pinball_loss(yt, s10, alpha=0.1)
    sorted_q50_pb = compute_pinball_loss(yt, s50, alpha=0.5)
    sorted_q90_pb = compute_pinball_loss(yt, s90, alpha=0.9)

    return {
        **base,
        "mean_quantile_pinball": float(mean_pinball),
        "sorted_q50_rmse": compute_rmse(yt, s50),
        "sorted_q50_mae": compute_mae(yt, s50),
        "sorted_q10_pinball_01": sorted_q10_pb,
        "sorted_q50_pinball_05": sorted_q50_pb,
        "sorted_q90_pinball_09": sorted_q90_pb,
        "sorted_mean_quantile_pinball": float(
            (sorted_q10_pb + sorted_q50_pb + sorted_q90_pb) / 3.0
        ),
        "sorted_picp_80_pct": compute_picp(yt, s10, s90),
        "sorted_mpiw_80": compute_mpiw(s10, s90),
        "sorted_empirical_below_q10_pct": sorted_tails["empirical_below_q10_pct"],
        "sorted_empirical_below_q50_pct": sorted_tails["empirical_below_q50_pct"],
        "sorted_empirical_below_q90_pct": sorted_tails["empirical_below_q90_pct"],
    }
