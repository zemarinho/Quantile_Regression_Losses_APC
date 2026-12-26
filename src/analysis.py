"""Post-hoc diagnostic analyses reusing saved tuned/baseline CSVs (no CV retraining).

Analyses performed:
1. Separate tail calibration (empirical below q10 / q50 / q90, lower/upper miss rates).
2. California Housing upper-censoring impact (MedHouseVal >= 5.0 vs. < 5.0).
3. Concrete Compressive Strength exact duplicate rows and train/test leakage check.
4. StandardScaler ablation on tree-based families (GBR, HistGBR, RF/QRF) using the
   saved winning hyperparameters from ``results/metrics/tuned_metrics.csv``.
5. Supporting 300 DPI figures in ``results/figures/``:
   - ``tail_calibration.png``
   - ``california_censoring_impact.png``

Run from the project root:
    python -m src.analysis
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)

from src.data import (
    DATASET_ORDER,
    METRICS_DIR,
    PROCESSED_DATA_DIR,
    get_dataset_spec,
    load_dataset,
)
from src.evaluation import (
    QUANTILE_LEVELS,
    compute_empirical_tail_rates,
    compute_mae,
    compute_mpiw,
    compute_picp,
    compute_pinball_loss,
    compute_quantile_crossing_rate,
    compute_rmse,
    evaluate_predictions_with_sorting,
)
from src.models import (
    DEFAULT_GBR_PARAMS,
    MODEL_FAMILY_LABELS,
    MODEL_FAMILY_ORDER,
    QuantileRandomForestRegressor,
)
from src.plots import (
    DPI,
    FAMILY_COLORS,
    FAMILY_SHORT_LABELS,
    FIGURES_DIR,
    PALETTE,
    _configure_style,
)
from src.preprocessing import RANDOM_STATE

TREE_FAMILIES: tuple[str, ...] = ("gbr", "hgb", "qrf")


def _load_split_indices(dataset_key: str) -> tuple[list[int], list[int]]:
    """Load saved train and test index lists for a dataset."""
    split_path = PROCESSED_DATA_DIR / f"{dataset_key}_split_indices.json"
    if not split_path.exists():
        raise FileNotFoundError(f"Split index file not found: {split_path}")
    meta = json.loads(split_path.read_text(encoding="utf-8"))
    train_idx = [int(i) for i in meta["train_indices"]]
    test_idx = [int(i) for i in meta["test_indices"]]
    if set(train_idx) & set(test_idx):
        raise ValueError(f"Train and test indices overlap for dataset '{dataset_key}'.")
    return train_idx, test_idx


def _assert_no_nan_or_inf(name: str, df: pd.DataFrame) -> None:
    """Validate that a results DataFrame contains no NaN or infinite values."""
    if df.isna().any().any():
        na_cols = [c for c in df.columns if df[c].isna().any()]
        raise ValueError(f"Detected NaN values in '{name}' columns: {na_cols}")
    num_df = df.select_dtypes(include=[np.number])
    if not num_df.empty and np.isinf(num_df.to_numpy(dtype=float)).any():
        raise ValueError(f"Detected infinite values in '{name}'.")


# ---------------------------------------------------------------------------
# 1. Separate tail calibration analysis
# ---------------------------------------------------------------------------
def analyze_tail_calibration(
    tuned_metrics_df: pd.DataFrame,
    tuned_predictions_df: pd.DataFrame,
    baseline_metrics_df: pd.DataFrame,
    output_path: Path = METRICS_DIR / "tail_calibration.csv",
) -> pd.DataFrame:
    """Compute separate lower/median/upper tail calibration and miss rates."""
    base_lookup = baseline_metrics_df.set_index("dataset_key")
    rows: list[dict[str, Any]] = []

    for dataset_key in DATASET_ORDER:
        spec = get_dataset_spec(dataset_key)
        b_row = base_lookup.loc[dataset_key]

        for family in MODEL_FAMILY_ORDER:
            m_row = tuned_metrics_df.loc[
                (tuned_metrics_df["dataset_key"] == dataset_key)
                & (tuned_metrics_df["model_family"] == family)
            ].iloc[0]
            sub = tuned_predictions_df.loc[
                (tuned_predictions_df["dataset_key"] == dataset_key)
                & (tuned_predictions_df["model_family"] == family)
            ]
            if sub.empty:
                raise ValueError(f"Missing predictions for ({dataset_key}, {family}).")

            yt = sub["y_true"].to_numpy(dtype=float)
            q10 = sub["y_pred_q10"].to_numpy(dtype=float)
            q50 = sub["y_pred_q50"].to_numpy(dtype=float)
            q90 = sub["y_pred_q90"].to_numpy(dtype=float)
            s10 = sub["y_pred_q10_sorted"].to_numpy(dtype=float)
            s50 = sub["y_pred_q50_sorted"].to_numpy(dtype=float)
            s90 = sub["y_pred_q90_sorted"].to_numpy(dtype=float)

            raw_tails = compute_empirical_tail_rates(yt, q10, q50, q90)
            srt_tails = compute_empirical_tail_rates(yt, s10, s50, s90)
            picp_raw = compute_picp(yt, q10, q90)
            mpiw_raw = compute_mpiw(q10, q90)
            picp_srt = compute_picp(yt, s10, s90)
            mpiw_srt = compute_mpiw(s10, s90)
            crossing_rate = compute_quantile_crossing_rate(q10, q50, q90)[
                "crossing_rate_pct"
            ]

            # Cross-check against tuned_metrics.csv
            if not np.isclose(
                raw_tails["empirical_below_q10_pct"],
                float(m_row["empirical_below_q10_pct"]),
                atol=1e-9,
            ) or not np.isclose(picp_raw, float(m_row["picp_80_pct"]), atol=1e-9):
                raise ValueError(
                    f"Prediction/metric mismatch for ({dataset_key}, {family})."
                )

            lower_miss = float(100.0 * np.mean(yt < q10))
            upper_miss = float(100.0 * np.mean(yt > q90))
            crossing_overlap = float(100.0 * np.mean((yt < q10) & (yt > q90)))
            if not np.isclose(
                100.0 - picp_raw,
                lower_miss + upper_miss - crossing_overlap,
                atol=1e-9,
            ):
                raise ValueError(
                    f"Tail miss decomposition mismatch for ({dataset_key}, {family})."
                )

            dev_q10 = raw_tails["empirical_below_q10_pct"] - 10.0
            dev_q50 = raw_tails["empirical_below_q50_pct"] - 50.0
            dev_q90 = raw_tails["empirical_below_q90_pct"] - 90.0
            mean_abs_dev = float(np.mean([abs(dev_q10), abs(dev_q50), abs(dev_q90)]))

            rows.append(
                {
                    "dataset_key": dataset_key,
                    "short_name": spec.short_name,
                    "unit": spec.unit,
                    "model_family": family,
                    "model_label": MODEL_FAMILY_LABELS[family],
                    "n_test": int(len(yt)),
                    "empirical_below_q10_pct": raw_tails["empirical_below_q10_pct"],
                    "dev_q10_pp": dev_q10,
                    "lower_miss_pct": lower_miss,
                    "lower_miss_dev_pp": lower_miss - 10.0,
                    "empirical_below_q50_pct": raw_tails["empirical_below_q50_pct"],
                    "dev_q50_pp": dev_q50,
                    "empirical_below_q90_pct": raw_tails["empirical_below_q90_pct"],
                    "dev_q90_pp": dev_q90,
                    "upper_miss_pct": upper_miss,
                    "upper_miss_dev_pp": upper_miss - 10.0,
                    "crossing_overlap_pct": crossing_overlap,
                    "mean_abs_tail_dev_pp": mean_abs_dev,
                    "picp_80_pct": picp_raw,
                    "picp_dev_pp": picp_raw - 80.0,
                    "mpiw_80": mpiw_raw,
                    "crossing_rate_pct": crossing_rate,
                    "sorted_empirical_below_q10_pct": srt_tails[
                        "empirical_below_q10_pct"
                    ],
                    "sorted_empirical_below_q50_pct": srt_tails[
                        "empirical_below_q50_pct"
                    ],
                    "sorted_empirical_below_q90_pct": srt_tails[
                        "empirical_below_q90_pct"
                    ],
                    "sorted_picp_80_pct": picp_srt,
                    "sorted_mpiw_80": mpiw_srt,
                    "baseline_gbr_picp_80_pct": float(b_row["picp_80_pct"]),
                    "baseline_gbr_mpiw_80": float(b_row["mpiw_80"]),
                    "baseline_gbr_below_q10_pct": float(
                        b_row["empirical_below_q10_pct"]
                    ),
                    "baseline_gbr_below_q90_pct": float(
                        b_row["empirical_below_q90_pct"]
                    ),
                }
            )

    tail_df = pd.DataFrame(rows)
    _assert_no_nan_or_inf("tail_calibration", tail_df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tail_df.to_csv(output_path, index=False)
    return tail_df


# ---------------------------------------------------------------------------
# 2. California Housing upper-censoring analysis
# ---------------------------------------------------------------------------
def analyze_california_censoring(
    tuned_predictions_df: pd.DataFrame,
    cap: float = 5.0,
    output_path: Path = METRICS_DIR / "california_censoring_analysis.csv",
) -> pd.DataFrame:
    """Compare quantile interval metrics on censored (y >= cap) vs. uncensored rows."""
    cal_df = tuned_predictions_df.loc[
        tuned_predictions_df["dataset_key"] == "california"
    ].copy()
    if cal_df.empty:
        raise ValueError("No California Housing predictions found in tuned_predictions.")

    rows: list[dict[str, Any]] = []
    for family in MODEL_FAMILY_ORDER:
        fam_df = cal_df.loc[cal_df["model_family"] == family].copy()
        n_total = len(fam_df)
        is_censored = fam_df["y_true"].to_numpy(dtype=float) >= cap

        subsets = [
            ("uncensored", fam_df.loc[~is_censored]),
            ("censored", fam_df.loc[is_censored]),
            ("all", fam_df),
        ]
        for subset_name, sub in subsets:
            yt = sub["y_true"].to_numpy(dtype=float)
            ymse = sub["y_pred_mse"].to_numpy(dtype=float)
            q10 = sub["y_pred_q10"].to_numpy(dtype=float)
            q50 = sub["y_pred_q50"].to_numpy(dtype=float)
            q90 = sub["y_pred_q90"].to_numpy(dtype=float)
            s10 = sub["y_pred_q10_sorted"].to_numpy(dtype=float)
            s90 = sub["y_pred_q90_sorted"].to_numpy(dtype=float)

            tails = compute_empirical_tail_rates(yt, q10, q50, q90)
            pb10 = compute_pinball_loss(yt, q10, alpha=0.1)
            pb50 = compute_pinball_loss(yt, q50, alpha=0.5)
            pb90 = compute_pinball_loss(yt, q90, alpha=0.9)

            rows.append(
                {
                    "model_family": family,
                    "model_label": MODEL_FAMILY_LABELS[family],
                    "subset": subset_name,
                    "n_samples": int(len(yt)),
                    "pct_of_test": float(100.0 * len(yt) / n_total),
                    "picp_80_pct": compute_picp(yt, q10, q90),
                    "sorted_picp_80_pct": compute_picp(yt, s10, s90),
                    "mpiw_80": compute_mpiw(q10, q90),
                    "sorted_mpiw_80": compute_mpiw(s10, s90),
                    "crossing_rate_pct": compute_quantile_crossing_rate(q10, q50, q90)[
                        "crossing_rate_pct"
                    ],
                    "empirical_below_q10_pct": tails["empirical_below_q10_pct"],
                    "empirical_below_q50_pct": tails["empirical_below_q50_pct"],
                    "empirical_below_q90_pct": tails["empirical_below_q90_pct"],
                    "lower_miss_pct": float(100.0 * np.mean(yt < q10)),
                    "upper_miss_pct": float(100.0 * np.mean(yt > q90)),
                    "q10_pinball_01": pb10,
                    "q50_pinball_05": pb50,
                    "q90_pinball_09": pb90,
                    "mean_quantile_pinball": float((pb10 + pb50 + pb90) / 3.0),
                    "mse_rmse": compute_rmse(yt, ymse),
                    "q50_rmse": compute_rmse(yt, q50),
                    "mse_mae": compute_mae(yt, ymse),
                    "q50_mae": compute_mae(yt, q50),
                    "mean_y_true": float(np.mean(yt)),
                    "mean_pred_q10": float(np.mean(q10)),
                    "mean_pred_q50": float(np.mean(q50)),
                    "mean_pred_q90": float(np.mean(q90)),
                    "pct_q90_ge_cap": float(100.0 * np.mean(q90 >= cap)),
                }
            )

    censoring_df = pd.DataFrame(rows)
    _assert_no_nan_or_inf("california_censoring_analysis", censoring_df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    censoring_df.to_csv(output_path, index=False)
    return censoring_df


# ---------------------------------------------------------------------------
# 3. Concrete Strength duplicate rows & train/test leakage analysis
# ---------------------------------------------------------------------------
def analyze_concrete_duplicates(
    tuned_predictions_df: pd.DataFrame,
    groups_output_path: Path = METRICS_DIR / "concrete_duplicates_groups.csv",
    impact_output_path: Path = METRICS_DIR / "concrete_duplicates_impact.csv",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Audit exact duplicate rows in Concrete Strength and evaluate split leakage."""
    X, y = load_dataset("concrete")
    combined = pd.concat([X, y], axis=1)
    train_idx, test_idx = _load_split_indices("concrete")
    train_set = set(train_idx)
    test_set = set(test_idx)

    if len(train_idx) != 824 or len(test_idx) != 206:
        raise ValueError(
            f"Unexpected Concrete split sizes: train={len(train_idx)}, test={len(test_idx)}"
        )
    if (train_set | test_set) != set(combined.index):
        raise ValueError("Concrete split indices do not cover the full dataset (1030 rows).")

    # Feature-only duplicates (including differing target values)
    feature_dup_mask = X.duplicated(keep=False)
    feature_only_diff_y = 0
    for _, grp in combined.loc[feature_dup_mask].groupby(list(X.columns), sort=False):
        if grp[y.name].nunique() > 1:
            feature_only_diff_y += 1

    # Exact full-row duplicate groups
    group_rows: list[dict[str, Any]] = []
    leaked_test_indices: set[int] = set()
    excess_total = 0
    group_id = 0

    for _, grp in combined.groupby(list(combined.columns), sort=False):
        if len(grp) < 2:
            continue
        group_id += 1
        idxs = [int(i) for i in grp.index]
        g_train = sorted(i for i in idxs if i in train_set)
        g_test = sorted(i for i in idxs if i in test_set)
        n_excess = len(idxs) - 1
        excess_total += n_excess

        if g_train and g_test:
            status = "split_train_test"
            leaked_test_indices.update(g_test)
        elif g_train:
            status = "train_only"
        else:
            status = "test_only"

        group_rows.append(
            {
                "group_id": group_id,
                "group_size": int(len(idxs)),
                "n_excess_duplicates": int(n_excess),
                "n_in_train": int(len(g_train)),
                "n_in_test": int(len(g_test)),
                "split_status": status,
                "target_value": float(grp[y.name].iloc[0]),
                "train_indices": json.dumps(g_train),
                "test_indices": json.dumps(g_test),
            }
        )

    if excess_total != 25:
        raise ValueError(f"Expected 25 exact duplicate rows in Concrete, found {excess_total}.")

    groups_df = pd.DataFrame(group_rows).sort_values(
        ["split_status", "group_size", "group_id"], ascending=[True, False, True]
    ).reset_index(drop=True)
    _assert_no_nan_or_inf("concrete_duplicates_groups", groups_df)
    groups_output_path.parent.mkdir(parents=True, exist_ok=True)
    groups_df.to_csv(groups_output_path, index=False)

    # Impact on tuned test metrics
    conc_preds = tuned_predictions_df.loc[
        tuned_predictions_df["dataset_key"] == "concrete"
    ].copy()
    if conc_preds.empty:
        raise ValueError("No Concrete predictions found in tuned_predictions.")

    impact_rows: list[dict[str, Any]] = []
    for family in MODEL_FAMILY_ORDER:
        fam_df = conc_preds.loc[conc_preds["model_family"] == family].copy()
        is_leaked = fam_df["sample_index"].isin(leaked_test_indices)

        all_metrics = _subset_eval_metrics(fam_df)
        subsets = [("all_test", fam_df), ("unseen_test", fam_df.loc[~is_leaked])]
        if bool(is_leaked.any()):
            subsets.append(("leaked_test_only", fam_df.loc[is_leaked]))

        for subset_name, sub in subsets:
            m = _subset_eval_metrics(sub)
            impact_rows.append(
                {
                    "model_family": family,
                    "model_label": MODEL_FAMILY_LABELS[family],
                    "subset": subset_name,
                    "n_samples": int(len(sub)),
                    **m,
                    "delta_mse_rmse_vs_all": m["mse_rmse"] - all_metrics["mse_rmse"],
                    "delta_q50_rmse_vs_all": m["q50_rmse"] - all_metrics["q50_rmse"],
                    "delta_mean_pinball_vs_all": (
                        m["mean_quantile_pinball"] - all_metrics["mean_quantile_pinball"]
                    ),
                    "delta_picp_vs_all_pp": m["picp_80_pct"] - all_metrics["picp_80_pct"],
                }
            )

    impact_df = pd.DataFrame(impact_rows)
    _assert_no_nan_or_inf("concrete_duplicates_impact", impact_df)
    impact_output_path.parent.mkdir(parents=True, exist_ok=True)
    impact_df.to_csv(impact_output_path, index=False)

    meta = {
        "n_groups": int(len(groups_df)),
        "n_excess_duplicates": int(excess_total),
        "n_rows_in_duplicate_groups": int(groups_df["group_size"].sum()),
        "n_groups_train_only": int((groups_df["split_status"] == "train_only").sum()),
        "n_groups_test_only": int((groups_df["split_status"] == "test_only").sum()),
        "n_groups_split_train_test": int(
            (groups_df["split_status"] == "split_train_test").sum()
        ),
        "n_leaked_test_rows": int(len(leaked_test_indices)),
        "n_feature_groups_with_different_y": int(feature_only_diff_y),
    }
    return groups_df, impact_df, meta


def _subset_eval_metrics(sub: pd.DataFrame) -> dict[str, float]:
    """Compute core point, pinball, and interval metrics for a prediction subset."""
    yt = sub["y_true"].to_numpy(dtype=float)
    ymse = sub["y_pred_mse"].to_numpy(dtype=float)
    q10 = sub["y_pred_q10"].to_numpy(dtype=float)
    q50 = sub["y_pred_q50"].to_numpy(dtype=float)
    q90 = sub["y_pred_q90"].to_numpy(dtype=float)
    pb10 = compute_pinball_loss(yt, q10, alpha=0.1)
    pb50 = compute_pinball_loss(yt, q50, alpha=0.5)
    pb90 = compute_pinball_loss(yt, q90, alpha=0.9)
    return {
        "mse_rmse": compute_rmse(yt, ymse),
        "q50_rmse": compute_rmse(yt, q50),
        "mse_mae": compute_mae(yt, ymse),
        "q50_mae": compute_mae(yt, q50),
        "q10_pinball_01": pb10,
        "q50_pinball_05": pb50,
        "q90_pinball_09": pb90,
        "mean_quantile_pinball": float((pb10 + pb50 + pb90) / 3.0),
        "picp_80_pct": compute_picp(yt, q10, q90),
        "mpiw_80": compute_mpiw(q10, q90),
        "crossing_rate_pct": compute_quantile_crossing_rate(q10, q50, q90)[
            "crossing_rate_pct"
        ],
    }


# ---------------------------------------------------------------------------
# 4. StandardScaler ablation on tree-based model families (no CV)
# ---------------------------------------------------------------------------
def run_tree_scaler_ablation(
    tuned_metrics_df: pd.DataFrame,
    tuned_predictions_df: pd.DataFrame,
    output_path: Path = METRICS_DIR / "scaler_ablation.csv",
) -> pd.DataFrame:
    """Compare tree-based models with StandardScaler (saved) vs. without scaling."""
    rows: list[dict[str, Any]] = []

    for dataset_key in DATASET_ORDER:
        spec = get_dataset_spec(dataset_key)
        X, y = load_dataset(dataset_key)
        train_idx, test_idx = _load_split_indices(dataset_key)

        X_train_arr = np.ascontiguousarray(X.loc[train_idx].to_numpy(dtype=np.float64))
        y_train_arr = y.loc[train_idx].to_numpy(dtype=np.float64)
        X_test_arr = np.ascontiguousarray(X.loc[test_idx].to_numpy(dtype=np.float64))
        y_test_arr = y.loc[test_idx].to_numpy(dtype=np.float64)

        for family in TREE_FAMILIES:
            m_row = tuned_metrics_df.loc[
                (tuned_metrics_df["dataset_key"] == dataset_key)
                & (tuned_metrics_df["model_family"] == family)
            ].iloc[0]
            saved_preds = (
                tuned_predictions_df.loc[
                    (tuned_predictions_df["dataset_key"] == dataset_key)
                    & (tuned_predictions_df["model_family"] == family)
                ]
                .set_index("sample_index")
                .loc[test_idx]
            )
            if not np.allclose(saved_preds["y_true"].to_numpy(dtype=float), y_test_arr, atol=1e-12):
                raise ValueError(
                    f"Aligned y_true mismatch in scaler ablation for ({dataset_key}, {family})."
                )

            p_mse = json.loads(str(m_row["best_params_mse"]))
            p_q10 = json.loads(str(m_row["best_params_q10"]))
            p_q50 = json.loads(str(m_row["best_params_q50"]))
            p_q90 = json.loads(str(m_row["best_params_q90"]))

            t0 = time.perf_counter()
            preds_no_scaler = _fit_predict_without_scaler(
                family=family,
                X_train_arr=X_train_arr,
                y_train_arr=y_train_arr,
                X_test_arr=X_test_arr,
                p_mse=p_mse,
                p_q10=p_q10,
                p_q50=p_q50,
                p_q90=p_q90,
            )
            elapsed = time.perf_counter() - t0

            no_s = evaluate_predictions_with_sorting(y_test_arr, preds_no_scaler)

            diff_mse = np.abs(
                preds_no_scaler["mse"] - saved_preds["y_pred_mse"].to_numpy(dtype=float)
            )
            diff_q10 = np.abs(
                preds_no_scaler["q10"] - saved_preds["y_pred_q10"].to_numpy(dtype=float)
            )
            diff_q50 = np.abs(
                preds_no_scaler["q50"] - saved_preds["y_pred_q50"].to_numpy(dtype=float)
            )
            diff_q90 = np.abs(
                preds_no_scaler["q90"] - saved_preds["y_pred_q90"].to_numpy(dtype=float)
            )

            rows.append(
                {
                    "dataset_key": dataset_key,
                    "short_name": spec.short_name,
                    "unit": spec.unit,
                    "model_family": family,
                    "model_label": MODEL_FAMILY_LABELS[family],
                    "n_train": int(len(train_idx)),
                    "n_test": int(len(test_idx)),
                    "with_mse_rmse": float(m_row["mse_rmse"]),
                    "without_mse_rmse": no_s["mse_rmse"],
                    "delta_mse_rmse": no_s["mse_rmse"] - float(m_row["mse_rmse"]),
                    "with_q50_rmse": float(m_row["q50_rmse"]),
                    "without_q50_rmse": no_s["q50_rmse"],
                    "delta_q50_rmse": no_s["q50_rmse"] - float(m_row["q50_rmse"]),
                    "with_q50_mae": float(m_row["q50_mae"]),
                    "without_q50_mae": no_s["q50_mae"],
                    "delta_q50_mae": no_s["q50_mae"] - float(m_row["q50_mae"]),
                    "with_mean_pinball": float(m_row["mean_quantile_pinball"]),
                    "without_mean_pinball": no_s["mean_quantile_pinball"],
                    "delta_mean_pinball": (
                        no_s["mean_quantile_pinball"]
                        - float(m_row["mean_quantile_pinball"])
                    ),
                    "with_picp_80_pct": float(m_row["picp_80_pct"]),
                    "without_picp_80_pct": no_s["picp_80_pct"],
                    "delta_picp_80_pp": no_s["picp_80_pct"] - float(m_row["picp_80_pct"]),
                    "with_mpiw_80": float(m_row["mpiw_80"]),
                    "without_mpiw_80": no_s["mpiw_80"],
                    "delta_mpiw_80": no_s["mpiw_80"] - float(m_row["mpiw_80"]),
                    "with_crossing_rate_pct": float(m_row["crossing_rate_pct"]),
                    "without_crossing_rate_pct": no_s["crossing_rate_pct"],
                    "delta_crossing_rate_pp": (
                        no_s["crossing_rate_pct"] - float(m_row["crossing_rate_pct"])
                    ),
                    "max_abs_diff_mse": float(np.max(diff_mse)),
                    "max_abs_diff_q10": float(np.max(diff_q10)),
                    "max_abs_diff_q50": float(np.max(diff_q50)),
                    "max_abs_diff_q90": float(np.max(diff_q90)),
                    "mean_abs_diff_q50": float(np.mean(diff_q50)),
                    "fit_time_no_scaler_s": float(elapsed),
                }
            )

    ablation_df = pd.DataFrame(rows)
    _assert_no_nan_or_inf("scaler_ablation", ablation_df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ablation_df.to_csv(output_path, index=False)
    return ablation_df


def _fit_predict_without_scaler(
    family: str,
    X_train_arr: np.ndarray,
    y_train_arr: np.ndarray,
    X_test_arr: np.ndarray,
    p_mse: dict[str, Any],
    p_q10: dict[str, Any],
    p_q50: dict[str, Any],
    p_q90: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Fit one tree-based family directly on unscaled features and predict test set."""
    if family == "gbr":
        mse_est = GradientBoostingRegressor(
            loss="squared_error", **{**DEFAULT_GBR_PARAMS, **p_mse}
        )
        mse_est.fit(X_train_arr, y_train_arr)
        preds = {"mse": np.asarray(mse_est.predict(X_test_arr), dtype=float)}
        for key, alpha, params in (
            ("q10", 0.1, p_q10),
            ("q50", 0.5, p_q50),
            ("q90", 0.9, p_q90),
        ):
            est = GradientBoostingRegressor(
                loss="quantile", alpha=alpha, **{**DEFAULT_GBR_PARAMS, **params}
            )
            est.fit(X_train_arr, y_train_arr)
            preds[key] = np.asarray(est.predict(X_test_arr), dtype=float)
        return preds

    if family == "hgb":
        mse_est = HistGradientBoostingRegressor(
            loss="squared_error",
            early_stopping=False,
            random_state=RANDOM_STATE,
            **p_mse,
        )
        mse_est.fit(X_train_arr, y_train_arr)
        preds = {"mse": np.asarray(mse_est.predict(X_test_arr), dtype=float)}
        for key, alpha, params in (
            ("q10", 0.1, p_q10),
            ("q50", 0.5, p_q50),
            ("q90", 0.9, p_q90),
        ):
            est = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=alpha,
                early_stopping=False,
                random_state=RANDOM_STATE,
                **params,
            )
            est.fit(X_train_arr, y_train_arr)
            preds[key] = np.asarray(est.predict(X_test_arr), dtype=float)
        return preds

    if family == "qrf":
        mse_est = RandomForestRegressor(
            criterion="squared_error",
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            **p_mse,
        )
        mse_est.fit(X_train_arr, y_train_arr)
        qrf_est = QuantileRandomForestRegressor(
            quantile=0.5,
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            **p_q50,
        )
        qrf_est.fit(X_train_arr, y_train_arr)
        q_preds = qrf_est.predict_quantiles(X_test_arr, QUANTILE_LEVELS)
        return {
            "mse": np.asarray(mse_est.predict(X_test_arr), dtype=float),
            "q10": np.asarray(q_preds[0.1], dtype=float),
            "q50": np.asarray(q_preds[0.5], dtype=float),
            "q90": np.asarray(q_preds[0.9], dtype=float),
        }

    raise ValueError(f"Unsupported tree family '{family}'.")


# ---------------------------------------------------------------------------
# 5. Supporting visualizations (300 DPI)
# ---------------------------------------------------------------------------
def plot_tail_calibration(
    tail_df: pd.DataFrame,
    output_path: Path = FIGURES_DIR / "tail_calibration.png",
) -> Path:
    """Plot 2x3 tail calibration deviations and lower/upper tail miss rates."""
    _configure_style()
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.6))

    x_labels = [FAMILY_SHORT_LABELS[f] for f in MODEL_FAMILY_ORDER]
    x_fam = np.arange(len(MODEL_FAMILY_ORDER))
    bar_w_top = 0.25
    bar_w_bot = 0.34

    tau_specs = [
        ("dev_q10_pp", r"$q_{0.1}$ (vs. 10%)", "#2B5C8F"),
        ("dev_q50_pp", r"$q_{0.5}$ (vs. 50%)", "#6A5ACD"),
        ("dev_q90_pp", r"$q_{0.9}$ (vs. 90%)", "#D95F02"),
    ]

    for col_idx, dataset_key in enumerate(DATASET_ORDER):
        spec = get_dataset_spec(dataset_key)
        ds_df = tail_df.loc[tail_df["dataset_key"] == dataset_key].set_index(
            "model_family"
        )

        # Top row: Signed deviation (Empirical % - Nominal %)
        ax_top = axes[0, col_idx]
        min_v, max_v = 0.0, 0.0
        for idx, (col, label, color) in enumerate(tau_specs):
            vals = [float(ds_df.loc[f, col]) for f in MODEL_FAMILY_ORDER]
            min_v = min(min_v, min(vals))
            max_v = max(max_v, max(vals))
            offset = (idx - 1) * bar_w_top
            bars = ax_top.bar(
                x_fam + offset,
                vals,
                width=bar_w_top,
                color=color,
                edgecolor="white",
                label=label,
            )
            for bar, v in zip(bars, vals):
                y_text = v + 0.6 if v >= 0 else v - 0.6
                va = "bottom" if v >= 0 else "top"
                ax_top.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    y_text,
                    f"{v:+.1f}",
                    ha="center",
                    va=va,
                    fontsize=6.8,
                    fontweight="bold",
                )

        ax_top.axhline(0.0, color="#222222", linewidth=1.3, linestyle="-")
        pad_top = max(abs(max_v), 3.0) * 0.30
        pad_bot = max(abs(min_v), 3.0) * 0.32
        ax_top.set_ylim(min(min_v - pad_bot, -4.0), max(max_v + pad_top, 4.0))
        ax_top.set_xticks(x_fam)
        ax_top.set_xticklabels(x_labels, fontsize=8.8)
        ax_top.set_ylabel("Empirical − Nominal (pp)")
        ax_top.set_title(spec.short_name, pad=10, fontsize=12)

        # Bottom row: Lower miss (y < q10) vs Upper miss (y > q90)
        ax_bot = axes[1, col_idx]
        low_vals = [float(ds_df.loc[f, "lower_miss_pct"]) for f in MODEL_FAMILY_ORDER]
        up_vals = [float(ds_df.loc[f, "upper_miss_pct"]) for f in MODEL_FAMILY_ORDER]
        picp_vals = [float(ds_df.loc[f, "picp_80_pct"]) for f in MODEL_FAMILY_ORDER]

        bars_low = ax_bot.bar(
            x_fam - bar_w_bot / 2.0,
            low_vals,
            width=bar_w_bot,
            color=PALETTE["mse"],
            edgecolor="white",
            label=r"Lower miss ($y < \hat{q}_{0.1}$)",
        )
        bars_up = ax_bot.bar(
            x_fam + bar_w_bot / 2.0,
            up_vals,
            width=bar_w_bot,
            color=PALETTE["q50"],
            edgecolor="white",
            label=r"Upper miss ($y > \hat{q}_{0.9}$)",
        )
        ax_bot.axhline(
            10.0,
            color=PALETTE["censor"],
            linestyle="--",
            linewidth=1.7,
            label="Nominal Tail Miss (10%)",
        )
        for bars in (bars_low, bars_up):
            for bar in bars:
                h = bar.get_height()
                ax_bot.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 0.45,
                    f"{h:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold",
                )

        max_miss = max(max(low_vals), max(up_vals), 10.0)
        ax_bot.set_ylim(0, max_miss * 1.32)
        for xi, picp in zip(x_fam, picp_vals):
            ax_bot.text(
                xi,
                max_miss * 1.24,
                f"PICP {picp:.1f}%",
                ha="center",
                va="center",
                fontsize=7.2,
                color="#333333",
                bbox={
                    "facecolor": "#F4F6F8",
                    "edgecolor": "#CCCCCC",
                    "boxstyle": "round,pad=0.22",
                },
            )
        ax_bot.set_xticks(x_fam)
        ax_bot.set_xticklabels(x_labels, fontsize=8.8)
        ax_bot.set_ylabel("Observations Outside Bound (%)")

    top_h, top_l = axes[0, 0].get_legend_handles_labels()
    bot_h, bot_l = axes[1, 0].get_legend_handles_labels()
    fig.legend(
        top_h + bot_h,
        top_l + bot_l,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=6,
        frameon=True,
        fontsize=8.8,
    )
    fig.suptitle(
        "Quantile Tail Calibration Diagnostics — Tuned Model Families (Raw Predictions)",
        fontsize=14.5,
        y=1.01,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_california_censoring_impact(
    censoring_df: pd.DataFrame,
    output_path: Path = FIGURES_DIR / "california_censoring_impact.png",
) -> Path:
    """Plot 2x2 comparison of uncensored vs. censored (MedHouseVal >= 5.0) test points."""
    _configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2))

    x = np.arange(len(MODEL_FAMILY_ORDER))
    x_labels = [FAMILY_SHORT_LABELS[f] for f in MODEL_FAMILY_ORDER]
    bar_width = 0.35

    unc_df = censoring_df.loc[censoring_df["subset"] == "uncensored"].set_index(
        "model_family"
    )
    cen_df = censoring_df.loc[censoring_df["subset"] == "censored"].set_index(
        "model_family"
    )
    n_unc = int(unc_df["n_samples"].iloc[0])
    n_cen = int(cen_df["n_samples"].iloc[0])
    pct_cen = float(cen_df["pct_of_test"].iloc[0])

    panel_specs = [
        (0, 0, "picp_80_pct", "80% Prediction Interval Coverage (PICP)", "Coverage (%)", True, "{:.1f}%"),
        (0, 1, "mpiw_80", "Mean Interval Width (MPIW)", "Width ($100k)", False, "{:.2f}"),
        (1, 0, "mean_quantile_pinball", "Mean Quantile Pinball Loss", "Pinball Loss ($100k)", False, "{:.3f}"),
        (1, 1, "q90_pinball_09", r"Upper-Tail Pinball Loss ($\tau = 0.9$)", "Pinball Loss ($100k)", False, "{:.3f}"),
    ]

    for r, c, col, title, ylabel, has_picp_line, fmt in panel_specs:
        ax = axes[r, c]
        u_vals = [float(unc_df.loc[f, col]) for f in MODEL_FAMILY_ORDER]
        c_vals = [float(cen_df.loc[f, col]) for f in MODEL_FAMILY_ORDER]

        bars_u = ax.bar(
            x - bar_width / 2.0,
            u_vals,
            width=bar_width,
            color=PALETTE["mse"],
            edgecolor="white",
            label=f"Uncensored: y < 5.0 (n={n_unc:,})",
        )
        bars_c = ax.bar(
            x + bar_width / 2.0,
            c_vals,
            width=bar_width,
            color=PALETTE["censor"],
            edgecolor="white",
            label=f"Censored: y ≥ 5.0 (n={n_cen:,}, {pct_cen:.1f}%)",
        )
        if has_picp_line:
            ax.axhline(
                80.0,
                color="#222222",
                linestyle="--",
                linewidth=1.7,
                label="Nominal Target (80%)",
            )
            ax.set_ylim(0, 108)
        else:
            ax.set_ylim(0, max(max(u_vals), max(c_vals)) * 1.24)

        for bars in (bars_u, bars_c):
            for bar in bars:
                val = bar.get_height()
                ax.annotate(
                    fmt.format(val),
                    xy=(bar.get_x() + bar.get_width() / 2.0, val),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.2,
                    fontweight="bold",
                    zorder=7,
                    bbox={
                        "facecolor": "white",
                        "alpha": 0.88,
                        "edgecolor": "none",
                        "pad": 0.9,
                    },
                )

        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=9.2)
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=10, fontsize=11.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=3,
        frameon=True,
        fontsize=9.8,
    )
    fig.suptitle(
        "California Housing — Impact of Upper-Limit Censoring (MedHouseVal ≥ 5.0) on Tuned Models",
        fontsize=14,
        y=1.01,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# Console reporting & CLI entrypoint
# ---------------------------------------------------------------------------
def _print_reports(
    tail_df: pd.DataFrame,
    censoring_df: pd.DataFrame,
    groups_df: pd.DataFrame,
    impact_df: pd.DataFrame,
    dup_meta: dict[str, int],
    ablation_df: pd.DataFrame,
) -> None:
    """Print concise diagnostic tables to stdout."""
    print("\n=== 1. Separate Tail Calibration (Raw Predictions, % below quantile) ===")
    t_cols = [
        "short_name",
        "model_label",
        "empirical_below_q10_pct",
        "empirical_below_q50_pct",
        "empirical_below_q90_pct",
        "lower_miss_pct",
        "upper_miss_pct",
        "picp_80_pct",
        "mpiw_80",
        "crossing_rate_pct",
        "baseline_gbr_picp_80_pct",
        "baseline_gbr_mpiw_80",
    ]
    print(tail_df[t_cols].to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    print("\n=== 2. California Housing Censoring Impact (MedHouseVal >= 5.0 vs < 5.0) ===")
    c_cols = [
        "model_label",
        "subset",
        "n_samples",
        "picp_80_pct",
        "mpiw_80",
        "q10_pinball_01",
        "q50_pinball_05",
        "q90_pinball_09",
        "mean_quantile_pinball",
        "mean_pred_q90",
        "pct_q90_ge_cap",
    ]
    print(censoring_df[c_cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n=== 3. Concrete Strength Duplicate Audit & Leakage Impact ===")
    print(
        f"Exact duplicate groups: {dup_meta['n_groups']} "
        f"(rows involved: {dup_meta['n_rows_in_duplicate_groups']}, "
        f"excess duplicates: {dup_meta['n_excess_duplicates']})"
    )
    print(
        f"Split status -> train_only: {dup_meta['n_groups_train_only']}, "
        f"test_only: {dup_meta['n_groups_test_only']}, "
        f"split_train_test: {dup_meta['n_groups_split_train_test']} "
        f"(leaked test rows: {dup_meta['n_leaked_test_rows']})"
    )
    print(
        f"Feature-only duplicate groups with differing y: "
        f"{dup_meta['n_feature_groups_with_different_y']}"
    )
    if not groups_df.loc[groups_df["split_status"] == "split_train_test"].empty:
        print(
            groups_df.loc[
                groups_df["split_status"] == "split_train_test",
                [
                    "group_id",
                    "group_size",
                    "n_in_train",
                    "n_in_test",
                    "target_value",
                    "train_indices",
                    "test_indices",
                ],
            ].to_string(index=False)
        )
    i_cols = [
        "model_label",
        "subset",
        "n_samples",
        "mse_rmse",
        "q50_rmse",
        "mean_quantile_pinball",
        "picp_80_pct",
        "delta_mse_rmse_vs_all",
        "delta_mean_pinball_vs_all",
    ]
    print(impact_df[i_cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n=== 4. StandardScaler Ablation on Tree Models (Delta = Without - With) ===")
    a_cols = [
        "short_name",
        "model_label",
        "with_mse_rmse",
        "without_mse_rmse",
        "delta_mse_rmse",
        "delta_q50_rmse",
        "delta_mean_pinball",
        "delta_picp_80_pp",
        "max_abs_diff_mse",
        "max_abs_diff_q50",
        "fit_time_no_scaler_s",
    ]
    print(ablation_df[a_cols].to_string(index=False, float_format=lambda v: f"{v:.6f}"))


def main() -> None:
    """Run all diagnostic analyses and save CSV tables and 300 DPI figures."""
    t0 = time.perf_counter()
    tuned_metrics_path = METRICS_DIR / "tuned_metrics.csv"
    tuned_preds_path = METRICS_DIR / "tuned_predictions.csv"
    baseline_metrics_path = METRICS_DIR / "baseline_metrics.csv"

    for req_path in (tuned_metrics_path, tuned_preds_path, baseline_metrics_path):
        if not req_path.exists():
            raise FileNotFoundError(f"Required input CSV not found: {req_path}")

    tuned_metrics_df = pd.read_csv(tuned_metrics_path)
    tuned_predictions_df = pd.read_csv(tuned_preds_path)
    baseline_metrics_df = pd.read_csv(baseline_metrics_path)

    tail_df = analyze_tail_calibration(
        tuned_metrics_df, tuned_predictions_df, baseline_metrics_df
    )
    censoring_df = analyze_california_censoring(tuned_predictions_df)
    groups_df, impact_df, dup_meta = analyze_concrete_duplicates(tuned_predictions_df)
    ablation_df = run_tree_scaler_ablation(tuned_metrics_df, tuned_predictions_df)

    fig_tail = plot_tail_calibration(tail_df)
    fig_censor = plot_california_censoring_impact(censoring_df)

    _print_reports(tail_df, censoring_df, groups_df, impact_df, dup_meta, ablation_df)

    elapsed = time.perf_counter() - t0
    print(f"\nCompleted diagnostic analysis in {elapsed:.2f}s")
    print("Saved CSV tables:")
    for filename in (
        "tail_calibration.csv",
        "california_censoring_analysis.csv",
        "concrete_duplicates_groups.csv",
        "concrete_duplicates_impact.csv",
        "scaler_ablation.csv",
    ):
        print(f"  - {METRICS_DIR / filename}")
    print("Saved figures (300 DPI):")
    print(f"  - {fig_tail}")
    print(f"  - {fig_censor}")


if __name__ == "__main__":
    main()
