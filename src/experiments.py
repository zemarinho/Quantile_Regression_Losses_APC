"""Run baseline Gradient Boosting (MSE and Quantile) experiments across datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data import (
    DATASET_ORDER,
    METRICS_DIR,
    get_dataset_spec,
    load_dataset,
    summarize_datasets,
)
from src.evaluation import evaluate_predictions
from src.models import DEFAULT_GBR_PARAMS, MODEL_SPECS, build_baseline_models
from src.preprocessing import RANDOM_STATE, TEST_SIZE, split_train_test


def run_dataset_experiment(
    dataset_key: str,
    gbr_overrides: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Train and evaluate all 4 baseline models on a single dataset."""
    spec = get_dataset_spec(dataset_key)
    X, y = load_dataset(dataset_key)
    X_train, X_test, y_train, y_test = split_train_test(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        dataset_key=dataset_key,
        save_indices=True,
    )

    overrides = gbr_overrides or {}
    models = build_baseline_models(**overrides)
    effective_params = {**DEFAULT_GBR_PARAMS, **overrides}

    predictions: dict[str, np.ndarray] = {}
    for model_spec in MODEL_SPECS:
        pipeline = models[model_spec.key]
        pipeline.fit(X_train, y_train)
        preds = np.asarray(pipeline.predict(X_test), dtype=float)
        if np.isnan(preds).any() or np.isinf(preds).any():
            raise ValueError(
                f"Invalid prediction values for dataset='{dataset_key}', model='{model_spec.key}'."
            )
        predictions[model_spec.key] = preds

    metrics = evaluate_predictions(y_test.to_numpy(), predictions)

    metrics_row: dict[str, Any] = {
        "dataset_key": dataset_key,
        "dataset_name": spec.display_name,
        "short_name": spec.short_name,
        "unit": spec.unit,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_features": int(X.shape[1]),
        **metrics,
        "hyperparams": json.dumps(effective_params, sort_keys=True),
    }

    y_true_arr = y_test.to_numpy(dtype=float)
    q10 = predictions["q10"]
    q50 = predictions["q50"]
    q90 = predictions["q90"]
    is_covered = (y_true_arr >= q10) & (y_true_arr <= q90)
    has_crossing = (q10 > q50) | (q50 > q90) | (q10 > q90)

    pred_df = pd.DataFrame(
        {
            "dataset_key": dataset_key,
            "dataset_name": spec.short_name,
            "unit": spec.unit,
            "sample_index": y_test.index.to_numpy(dtype=int),
            "y_true": y_true_arr,
            "y_pred_mse": predictions["mse"],
            "y_pred_q10": q10,
            "y_pred_q50": q50,
            "y_pred_q90": q90,
            "interval_width": q90 - q10,
            "is_covered": is_covered,
            "has_crossing": has_crossing,
        }
    )

    return metrics_row, pred_df


def run_all_experiments(
    metrics_path: Path = METRICS_DIR / "baseline_metrics.csv",
    predictions_path: Path = METRICS_DIR / "baseline_predictions.csv",
    summary_path: Path = METRICS_DIR / "dataset_summary.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run baseline experiments for all datasets and persist metrics & predictions."""
    summary_df = summarize_datasets(save_path=summary_path)

    metric_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []

    for dataset_key in DATASET_ORDER:
        metrics_row, pred_df = run_dataset_experiment(dataset_key)
        metric_rows.append(metrics_row)
        prediction_frames.append(pred_df)

    metrics_df = pd.DataFrame(metric_rows)
    predictions_df = pd.concat(prediction_frames, ignore_index=True)

    for name, df in (
        ("dataset_summary", summary_df),
        ("baseline_metrics", metrics_df),
        ("baseline_predictions", predictions_df),
    ):
        if df.isna().any().any():
            raise ValueError(f"Detected NaN values in output table '{name}'.")

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(metrics_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)

    return metrics_df, predictions_df


def print_formatted_results(metrics_df: pd.DataFrame) -> None:
    """Print readable tables summarizing point, quantile, and interval metrics."""
    print("\n=== Point Accuracy: MSE (Mean) vs Quantile (tau=0.5, Median) ===")
    point_cols = [
        "short_name",
        "unit",
        "n_train",
        "n_test",
        "mse_rmse",
        "q50_rmse",
        "mse_mae",
        "q50_mae",
    ]
    print(metrics_df[point_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== Pinball Loss Comparison Across Quantiles (tau in {0.1, 0.5, 0.9}) ===")
    pinball_cols = [
        "short_name",
        "mse_pinball_01",
        "q10_pinball_01",
        "mse_pinball_05",
        "q50_pinball_05",
        "mse_pinball_09",
        "q90_pinball_09",
    ]
    print(metrics_df[pinball_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== 80% Prediction Interval Quality & Quantile Crossing ===")
    interval_cols = [
        "short_name",
        "unit",
        "picp_80_pct",
        "mpiw_80",
        "crossing_rate_pct",
        "n_crossing_samples",
        "empirical_below_q10_pct",
        "empirical_below_q50_pct",
        "empirical_below_q90_pct",
    ]
    print(metrics_df[interval_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def main() -> None:
    """Execute the full baseline pipeline and print consolidated tables."""
    metrics_df, predictions_df = run_all_experiments()
    print_formatted_results(metrics_df)
    print(f"\nSaved metrics to:     {METRICS_DIR / 'baseline_metrics.csv'}")
    print(
        f"Saved predictions to: {METRICS_DIR / 'baseline_predictions.csv'} "
        f"({len(predictions_df)} test rows)"
    )


if __name__ == "__main__":
    main()
