"""5-fold cross-validated hyperparameter tuning for 4 regression model families.

Evaluates Linear (Ridge / QuantileRegressor), Gradient Boosting, HistGradientBoosting,
and Random Forest / Quantile Regression Forests (Meinshausen, 2006) across all three
benchmark datasets using leak-free pipelines and native loss selection.

Run from the project root:
    python -m src.tuning
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import make_scorer, mean_pinball_loss
from sklearn.model_selection import GridSearchCV, KFold, ParameterGrid
from sklearn.preprocessing import StandardScaler

from src.data import (
    DATASET_ORDER,
    METRICS_DIR,
    get_dataset_spec,
    load_dataset,
)
from src.evaluation import (
    QUANTILE_LEVELS,
    evaluate_predictions_with_sorting,
    sort_quantile_predictions,
)
from src.models import (
    MODEL_FAMILY_LABELS,
    MODEL_FAMILY_ORDER,
    MODEL_SPECS,
    QuantileRandomForestRegressor,
    build_model_pipeline,
    get_param_grid,
)
from src.preprocessing import RANDOM_STATE, TEST_SIZE, split_train_test

CV_N_SPLITS = 5


def _make_native_scorer(loss: str, alpha: float | None):
    """Return the CV scorer aligned with the model's native training loss."""
    if loss == "squared_error":
        return "neg_root_mean_squared_error", "rmse"
    if loss == "quantile":
        if alpha is None:
            raise ValueError("Quantile scorer requires alpha.")
        return (
            make_scorer(mean_pinball_loss, alpha=alpha, greater_is_better=False),
            f"pinball_{alpha:.1f}",
        )
    raise ValueError(f"Unsupported loss '{loss}'.")


def _clean_params(params: dict[str, Any]) -> dict[str, Any]:
    """Strip the 'regressor__' pipeline prefix for readable serialization."""
    return {
        k.removeprefix("regressor__"): v
        for k, v in params.items()
    }


def _tune_grid_search_variant(
    family: str,
    loss: str,
    alpha: float | None,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    cv: KFold,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run leak-free GridSearchCV for one (family, loss, alpha) variant."""
    pipeline = build_model_pipeline(family=family, loss=loss, alpha=alpha)
    param_grid = get_param_grid(family=family, loss=loss)
    scorer, metric_name = _make_native_scorer(loss, alpha)

    t0 = time.perf_counter()
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=scorer,
        cv=cv,
        n_jobs=-1,
        refit=True,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0

    preds = np.asarray(search.best_estimator_.predict(X_test), dtype=float)
    if np.isnan(preds).any() or np.isinf(preds).any():
        raise ValueError(f"Invalid predictions for family='{family}', loss='{loss}', alpha={alpha}.")

    best_idx = int(search.best_index_)
    cv_mean = float(-search.cv_results_["mean_test_score"][best_idx])
    cv_std = float(search.cv_results_["std_test_score"][best_idx])

    meta: dict[str, Any] = {
        "cv_metric": metric_name,
        "cv_score_mean": cv_mean,
        "cv_score_std": cv_std,
        "best_params": _clean_params(search.best_params_),
        "fit_time_s": float(elapsed),
    }
    return preds, meta


def _tune_qrf_quantiles(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    cv: KFold,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    """Tune QuantileRandomForestRegressor once per fold and predict all 3 quantiles."""
    raw_grid = [
        _clean_params(params)
        for params in ParameterGrid(get_param_grid("qrf", "quantile"))
    ]
    X_train_arr = np.ascontiguousarray(X_train.to_numpy(dtype=np.float64))
    y_train_arr = np.asarray(y_train.to_numpy(dtype=np.float64))
    X_test_arr = np.ascontiguousarray(X_test.to_numpy(dtype=np.float64))
    folds = list(cv.split(X_train_arr, y_train_arr))

    # Pre-scale each fold strictly on its training split to avoid repeated scaling work.
    scaled_folds = []
    for tr_idx, val_idx in folds:
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_train_arr[tr_idx])
        X_val_s = scaler.transform(X_train_arr[val_idx])
        scaled_folds.append((X_tr_s, y_train_arr[tr_idx], X_val_s, y_train_arr[val_idx]))

    t0 = time.perf_counter()
    best_mean_pb = float("inf")
    best_params: dict[str, Any] = {}
    best_fold_scores: dict[float, list[float]] = {}
    best_fold_means: list[float] = []

    for params in raw_grid:
        fold_scores: dict[float, list[float]] = {q: [] for q in QUANTILE_LEVELS}
        fold_means: list[float] = []

        for X_tr_s, y_tr, X_val_s, y_val in scaled_folds:
            qrf = QuantileRandomForestRegressor(
                quantile=0.5,
                n_estimators=200,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                **params,
            )
            qrf.fit(X_tr_s, y_tr)
            q_preds = qrf.predict_quantiles(X_val_s, QUANTILE_LEVELS)

            pb_vals = []
            for q in QUANTILE_LEVELS:
                pb = float(mean_pinball_loss(y_val, q_preds[q], alpha=q))
                fold_scores[q].append(pb)
                pb_vals.append(pb)
            fold_means.append(float(np.mean(pb_vals)))

        mean_pb = float(np.mean(fold_means))
        if mean_pb < best_mean_pb:
            best_mean_pb = mean_pb
            best_params = dict(params)
            best_fold_scores = fold_scores
            best_fold_means = fold_means

    # Refit one forest on the full training set using the winning hyperparameters.
    final_scaler = StandardScaler()
    X_train_full_s = final_scaler.fit_transform(X_train_arr)
    X_test_s = final_scaler.transform(X_test_arr)

    final_qrf = QuantileRandomForestRegressor(
        quantile=0.5,
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        **best_params,
    )
    final_qrf.fit(X_train_full_s, y_train_arr)
    test_q_preds = final_qrf.predict_quantiles(X_test_s, QUANTILE_LEVELS)
    elapsed = time.perf_counter() - t0

    preds_by_key: dict[str, np.ndarray] = {}
    meta_by_key: dict[str, dict[str, Any]] = {}
    for q in QUANTILE_LEVELS:
        key = f"q{int(round(q * 100)):02d}"
        arr = np.asarray(test_q_preds[q], dtype=float)
        if np.isnan(arr).any() or np.isinf(arr).any():
            raise ValueError(f"Invalid QRF predictions for quantile={q}.")
        preds_by_key[key] = arr
        meta_by_key[key] = {
            "cv_metric": f"pinball_{q:.1f}",
            "cv_score_mean": float(np.mean(best_fold_scores[q])),
            "cv_score_std": float(np.std(best_fold_scores[q])),
            "cv_selection_mean_pinball": float(best_mean_pb),
            "cv_selection_std_pinball": float(np.std(best_fold_means)),
            "best_params": best_params,
            "fit_time_s": float(elapsed),
        }

    return preds_by_key, meta_by_key


def run_family_on_dataset(
    dataset_key: str,
    family: str,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    cv: KFold,
) -> tuple[dict[str, Any], pd.DataFrame, list[dict[str, Any]], dict[str, Any]]:
    """Tune all 4 variants of one model family on one dataset."""
    spec = get_dataset_spec(dataset_key)
    family_label = MODEL_FAMILY_LABELS[family]

    predictions: dict[str, np.ndarray] = {}
    variant_meta: dict[str, dict[str, Any]] = {}

    if family == "qrf":
        mse_preds, mse_meta = _tune_grid_search_variant(
            family="qrf",
            loss="squared_error",
            alpha=None,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            cv=cv,
        )
        predictions["mse"] = mse_preds
        variant_meta["mse"] = mse_meta

        q_preds, q_meta = _tune_qrf_quantiles(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            cv=cv,
        )
        predictions.update(q_preds)
        variant_meta.update(q_meta)
    else:
        for model_spec in MODEL_SPECS:
            preds, meta = _tune_grid_search_variant(
                family=family,
                loss=model_spec.loss,
                alpha=model_spec.alpha,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                cv=cv,
            )
            predictions[model_spec.key] = preds
            variant_meta[model_spec.key] = meta

    y_true_arr = y_test.to_numpy(dtype=float)
    metrics = evaluate_predictions_with_sorting(y_true_arr, predictions)

    total_fit_time = float(
        variant_meta["mse"]["fit_time_s"]
        + (
            variant_meta["q10"]["fit_time_s"]
            if family == "qrf"
            else sum(variant_meta[k]["fit_time_s"] for k in ("q10", "q50", "q90"))
        )
    )

    metrics_row: dict[str, Any] = {
        "dataset_key": dataset_key,
        "dataset_name": spec.display_name,
        "short_name": spec.short_name,
        "unit": spec.unit,
        "model_family": family,
        "model_label": family_label,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_features": int(X_train.shape[1]),
        "cv_n_splits": CV_N_SPLITS,
        **metrics,
        "cv_mse_rmse": variant_meta["mse"]["cv_score_mean"],
        "cv_q10_pinball_01": variant_meta["q10"]["cv_score_mean"],
        "cv_q50_pinball_05": variant_meta["q50"]["cv_score_mean"],
        "cv_q90_pinball_09": variant_meta["q90"]["cv_score_mean"],
        "best_params_mse": json.dumps(variant_meta["mse"]["best_params"], sort_keys=True),
        "best_params_q10": json.dumps(variant_meta["q10"]["best_params"], sort_keys=True),
        "best_params_q50": json.dumps(variant_meta["q50"]["best_params"], sort_keys=True),
        "best_params_q90": json.dumps(variant_meta["q90"]["best_params"], sort_keys=True),
        "total_fit_time_s": total_fit_time,
    }

    q10 = predictions["q10"]
    q50 = predictions["q50"]
    q90 = predictions["q90"]
    s10, s50, s90 = sort_quantile_predictions(q10, q50, q90)

    is_covered = (y_true_arr >= q10) & (y_true_arr <= q90)
    has_crossing = (q10 > q50) | (q50 > q90) | (q10 > q90)
    is_covered_sorted = (y_true_arr >= s10) & (y_true_arr <= s90)

    pred_df = pd.DataFrame(
        {
            "dataset_key": dataset_key,
            "dataset_name": spec.short_name,
            "unit": spec.unit,
            "model_family": family,
            "model_label": family_label,
            "sample_index": y_test.index.to_numpy(dtype=int),
            "y_true": y_true_arr,
            "y_pred_mse": predictions["mse"],
            "y_pred_q10": q10,
            "y_pred_q50": q50,
            "y_pred_q90": q90,
            "interval_width": q90 - q10,
            "is_covered": is_covered,
            "has_crossing": has_crossing,
            "y_pred_q10_sorted": s10,
            "y_pred_q50_sorted": s50,
            "y_pred_q90_sorted": s90,
            "interval_width_sorted": s90 - s10,
            "is_covered_sorted": is_covered_sorted,
        }
    )

    cv_rows: list[dict[str, Any]] = []
    for model_spec in MODEL_SPECS:
        meta = variant_meta[model_spec.key]
        cv_rows.append(
            {
                "dataset_key": dataset_key,
                "short_name": spec.short_name,
                "model_family": family,
                "model_label": family_label,
                "model_variant": model_spec.key,
                "loss": model_spec.loss,
                "alpha": model_spec.alpha if model_spec.alpha is not None else -1.0,
                "cv_n_splits": CV_N_SPLITS,
                "cv_metric": meta["cv_metric"],
                "cv_score_mean": meta["cv_score_mean"],
                "cv_score_std": meta["cv_score_std"],
                "best_params": json.dumps(meta["best_params"], sort_keys=True),
                "fit_time_s": meta["fit_time_s"],
            }
        )

    crossing_row: dict[str, Any] = {
        "dataset_key": dataset_key,
        "short_name": spec.short_name,
        "unit": spec.unit,
        "model_family": family,
        "model_label": family_label,
        "n_test": int(len(X_test)),
        "crossing_rate_pct": metrics["crossing_rate_pct"],
        "n_crossing_samples": metrics["n_crossing_samples"],
        "raw_picp_80_pct": metrics["picp_80_pct"],
        "sorted_picp_80_pct": metrics["sorted_picp_80_pct"],
        "picp_delta_pp": metrics["sorted_picp_80_pct"] - metrics["picp_80_pct"],
        "raw_mpiw_80": metrics["mpiw_80"],
        "sorted_mpiw_80": metrics["sorted_mpiw_80"],
        "mpiw_delta": metrics["sorted_mpiw_80"] - metrics["mpiw_80"],
        "raw_q10_pinball_01": metrics["q10_pinball_01"],
        "sorted_q10_pinball_01": metrics["sorted_q10_pinball_01"],
        "raw_q50_pinball_05": metrics["q50_pinball_05"],
        "sorted_q50_pinball_05": metrics["sorted_q50_pinball_05"],
        "raw_q90_pinball_09": metrics["q90_pinball_09"],
        "sorted_q90_pinball_09": metrics["sorted_q90_pinball_09"],
        "raw_mean_quantile_pinball": metrics["mean_quantile_pinball"],
        "sorted_mean_quantile_pinball": metrics["sorted_mean_quantile_pinball"],
        "mean_pinball_delta": (
            metrics["sorted_mean_quantile_pinball"] - metrics["mean_quantile_pinball"]
        ),
    }

    return metrics_row, pred_df, cv_rows, crossing_row


def run_all_tuning_experiments(
    metrics_path: Path = METRICS_DIR / "tuned_metrics.csv",
    predictions_path: Path = METRICS_DIR / "tuned_predictions.csv",
    cv_results_path: Path = METRICS_DIR / "cv_results.csv",
    crossing_path: Path = METRICS_DIR / "crossing_comparison.csv",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run 5-fold CV tuning for all 4 model families across all 3 datasets."""
    cv = KFold(n_splits=CV_N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    metric_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    cv_rows: list[dict[str, Any]] = []
    crossing_rows: list[dict[str, Any]] = []

    for dataset_key in DATASET_ORDER:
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
        print(
            f"\n[{spec.short_name}] train={len(X_train)}, test={len(X_test)}, "
            f"features={X.shape[1]}"
        )

        for family in MODEL_FAMILY_ORDER:
            label = MODEL_FAMILY_LABELS[family]
            print(f"  -> Tuning {label} ({family}) ...", flush=True)
            t0 = time.perf_counter()
            m_row, p_df, c_rows, x_row = run_family_on_dataset(
                dataset_key=dataset_key,
                family=family,
                X_train=X_train,
                X_test=X_test,
                y_train=y_train,
                y_test=y_test,
                cv=cv,
            )
            dt = time.perf_counter() - t0
            print(
                f"     done in {dt:.1f}s | MSE RMSE={m_row['mse_rmse']:.4f}, "
                f"q50 RMSE={m_row['q50_rmse']:.4f}, meanPB={m_row['mean_quantile_pinball']:.4f}, "
                f"PICP={m_row['picp_80_pct']:.1f}%, cross={m_row['crossing_rate_pct']:.2f}%",
                flush=True,
            )
            metric_rows.append(m_row)
            prediction_frames.append(p_df)
            cv_rows.extend(c_rows)
            crossing_rows.append(x_row)

    metrics_df = pd.DataFrame(metric_rows)
    predictions_df = pd.concat(prediction_frames, ignore_index=True)
    cv_df = pd.DataFrame(cv_rows)
    crossing_df = pd.DataFrame(crossing_rows)

    for name, df in (
        ("tuned_metrics", metrics_df),
        ("tuned_predictions", predictions_df),
        ("cv_results", cv_df),
        ("crossing_comparison", crossing_df),
    ):
        if df.isna().any().any():
            na_cols = [c for c in df.columns if df[c].isna().any()]
            raise ValueError(f"Detected NaN values in '{name}' columns: {na_cols}")

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(metrics_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)
    cv_df.to_csv(cv_results_path, index=False)
    crossing_df.to_csv(crossing_path, index=False)

    return metrics_df, predictions_df, cv_df, crossing_df


def print_tuned_summary(
    metrics_df: pd.DataFrame,
    crossing_df: pd.DataFrame,
    baseline_path: Path = METRICS_DIR / "baseline_metrics.csv",
) -> None:
    """Print consolidated comparison tables for all tuned model families."""
    print("\n=== Point Accuracy (Tuned Models): MSE (Mean) vs Quantile tau=0.5 (Median) ===")
    point_cols = [
        "short_name",
        "model_label",
        "unit",
        "mse_rmse",
        "q50_rmse",
        "mse_mae",
        "q50_mae",
    ]
    print(metrics_df[point_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== Pinball Loss Comparison (Raw Pre-Sorting) ===")
    pb_cols = [
        "short_name",
        "model_label",
        "q10_pinball_01",
        "q50_pinball_05",
        "q90_pinball_09",
        "mean_quantile_pinball",
    ]
    print(metrics_df[pb_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== 80% Prediction Intervals & Quantile Crossing (Before vs After Post-Hoc Sorting) ===")
    cross_cols = [
        "short_name",
        "model_label",
        "crossing_rate_pct",
        "raw_picp_80_pct",
        "sorted_picp_80_pct",
        "raw_mpiw_80",
        "sorted_mpiw_80",
        "mean_pinball_delta",
    ]
    print(crossing_df[cross_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    if baseline_path.exists():
        base_df = pd.read_csv(baseline_path).set_index("dataset_key")
        tuned_gbr = metrics_df.loc[metrics_df["model_family"] == "gbr"].set_index("dataset_key")
        print("\n=== Tuned GBR vs Untuned Baseline GBR (Delta = Tuned - Baseline) ===")
        rows = []
        for ds in DATASET_ORDER:
            b = base_df.loc[ds]
            t = tuned_gbr.loc[ds]
            b_mean_pb = (
                b["q10_pinball_01"] + b["q50_pinball_05"] + b["q90_pinball_09"]
            ) / 3.0
            rows.append(
                {
                    "short_name": b["short_name"],
                    "mse_rmse_delta": t["mse_rmse"] - b["mse_rmse"],
                    "q50_rmse_delta": t["q50_rmse"] - b["q50_rmse"],
                    "q50_mae_delta": t["q50_mae"] - b["q50_mae"],
                    "mean_pb_delta": t["mean_quantile_pinball"] - b_mean_pb,
                    "picp_base_pct": b["picp_80_pct"],
                    "picp_tuned_pct": t["picp_80_pct"],
                    "cross_base_pct": b["crossing_rate_pct"],
                    "cross_tuned_pct": t["crossing_rate_pct"],
                }
            )
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:+.4f}"))


def main() -> None:
    """Execute the full 4-family CV tuning pipeline and print summary tables."""
    t0 = time.perf_counter()
    metrics_df, predictions_df, cv_df, crossing_df = run_all_tuning_experiments()
    print_tuned_summary(metrics_df, crossing_df)
    total_s = time.perf_counter() - t0
    print(f"\nCompleted in {total_s:.1f}s")
    print(f"Saved tuned metrics:       {METRICS_DIR / 'tuned_metrics.csv'} ({len(metrics_df)} rows)")
    print(f"Saved tuned predictions:   {METRICS_DIR / 'tuned_predictions.csv'} ({len(predictions_df)} rows)")
    print(f"Saved CV results:          {METRICS_DIR / 'cv_results.csv'} ({len(cv_df)} rows)")
    print(f"Saved crossing comparison: {METRICS_DIR / 'crossing_comparison.csv'} ({len(crossing_df)} rows)")


if __name__ == "__main__":
    main()
