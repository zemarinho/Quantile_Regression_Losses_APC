"""Presentation-ready visualization routines (300 DPI, English labels)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.data import (
    DATASET_ORDER,
    METRICS_DIR,
    ROOT_DIR,
    get_dataset_spec,
    load_dataset,
)
from src.models import MODEL_FAMILY_LABELS, MODEL_FAMILY_ORDER
from src.preprocessing import RANDOM_STATE

FIGURES_DIR = ROOT_DIR / "results" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

DPI = 300
SAMPLE_INTERVAL_POINTS = 60

PALETTE = {
    "mse": "#2B5C8F",
    "q50": "#D95F02",
    "band": "#4C72B0",
    "covered": "#1B9E77",
    "uncovered": "#D92B2B",
    "censor": "#C0392B",
    "reference": "#333333",
}


def _configure_style() -> None:
    """Apply clean matplotlib/seaborn aesthetics for presentation slides."""
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
    plt.rcParams.update(
        {
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "figure.titleweight": "bold",
            "grid.alpha": 0.35,
            "grid.linestyle": "--",
        }
    )


def plot_target_distributions(
    output_path: Path = FIGURES_DIR / "target_distributions.png",
) -> Path:
    """Create 1x3 histogram + KDE plot of target variables for all 3 datasets."""
    _configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))

    for ax, dataset_key in zip(axes, DATASET_ORDER):
        spec = get_dataset_spec(dataset_key)
        _, y = load_dataset(dataset_key)

        sns.histplot(
            y,
            bins=30,
            kde=True,
            stat="density",
            color=PALETTE["mse"],
            alpha=0.45,
            edgecolor="white",
            linewidth=0.6,
            line_kws={"linewidth": 2.0},
            ax=ax,
        )

        mean_val = float(y.mean())
        median_val = float(y.median())
        ax.axvline(
            mean_val,
            color="#111111",
            linestyle="--",
            linewidth=1.5,
            label=f"Mean: {mean_val:.2f}",
        )
        ax.axvline(
            median_val,
            color=PALETTE["q50"],
            linestyle=":",
            linewidth=2.0,
            label=f"Median: {median_val:.2f}",
        )

        if spec.upper_censoring is not None:
            cap = spec.upper_censoring
            n_capped = int((y >= cap).sum())
            pct_capped = 100.0 * n_capped / len(y)
            ax.axvline(
                cap,
                color=PALETTE["censor"],
                linestyle="-.",
                linewidth=2.0,
                label=f"Cap at {cap:.1f} ({pct_capped:.1f}%)",
            )
            ax.set_xlim(float(y.min()) - 0.25, cap + 0.45)
            _, ymax = ax.get_ylim()
            ax.set_ylim(0, ymax * 1.18)

        ax.set_title(f"{spec.short_name} (n={len(y):,})", pad=10)
        ax.set_xlabel(spec.target_label)
        ax.set_ylabel("Density")
        legend_loc = "upper center" if spec.upper_censoring is not None else "upper right"
        ax.legend(frameon=True, fontsize=8.5, loc=legend_loc)

    fig.suptitle(
        "Target Variable Distributions Across Benchmark Datasets",
        fontsize=14,
        y=1.02,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_point_errors_comparison(
    metrics_df: pd.DataFrame,
    output_path: Path = FIGURES_DIR / "point_errors_comparison.png",
) -> Path:
    """Plot side-by-side RMSE and MAE for MSE (Mean) vs Quantile (tau=0.5)."""
    _configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0))
    metric_labels = ["RMSE", "MAE"]
    x = np.arange(len(metric_labels))
    bar_width = 0.34

    for ax, dataset_key in zip(axes, DATASET_ORDER):
        row = metrics_df.loc[metrics_df["dataset_key"] == dataset_key].iloc[0]
        spec = get_dataset_spec(dataset_key)

        mse_vals = [float(row["mse_rmse"]), float(row["mse_mae"])]
        q50_vals = [float(row["q50_rmse"]), float(row["q50_mae"])]

        bars_mse = ax.bar(
            x - bar_width / 2,
            mse_vals,
            width=bar_width,
            color=PALETTE["mse"],
            label="MSE (Conditional Mean)",
            edgecolor="white",
        )
        bars_q50 = ax.bar(
            x + bar_width / 2,
            q50_vals,
            width=bar_width,
            color=PALETTE["q50"],
            label="Quantile tau=0.5 (Conditional Median)",
            edgecolor="white",
        )

        for bars in (bars_mse, bars_q50):
            for bar in bars:
                height = bar.get_height()
                ax.annotate(
                    f"{height:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                )

        max_height = max(mse_vals + q50_vals)
        ax.set_ylim(0, max_height * 1.18)
        ax.set_xticks(x)
        ax.set_xticklabels(metric_labels, fontweight="bold")
        ax.set_ylabel(f"Error ({spec.unit})")
        ax.set_title(f"{spec.short_name}", pad=10)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=2,
        frameon=True,
    )
    fig.suptitle(
        "Point Prediction Error: MSE (Mean) vs. Quantile Regression (tau = 0.5 Median)",
        fontsize=14,
        y=1.03,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_picp_mpiw_comparison(
    metrics_df: pd.DataFrame,
    output_path: Path = FIGURES_DIR / "picp_mpiw_comparison.png",
) -> Path:
    """Plot 80% PICP (with 80% target line) and MPIW per dataset."""
    _configure_style()
    ordered = (
        metrics_df.set_index("dataset_key")
        .loc[list(DATASET_ORDER)]
        .reset_index()
    )
    short_names = ordered["short_name"].tolist()
    units = ordered["unit"].tolist()
    picp_vals = ordered["picp_80_pct"].to_numpy(dtype=float)
    mpiw_vals = ordered["mpiw_80"].to_numpy(dtype=float)

    fig, (ax_picp, ax_mpiw) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    x = np.arange(len(short_names))
    colors = [PALETTE["mse"], PALETTE["covered"], PALETTE["q50"]]

    # Left: PICP
    bars_picp = ax_picp.bar(
        x, picp_vals, width=0.52, color=colors, edgecolor="white"
    )
    ax_picp.axhline(
        80.0,
        color=PALETTE["censor"],
        linestyle="--",
        linewidth=1.8,
        label="Nominal Target (80%)",
    )
    for bar, val in zip(bars_picp, picp_vals):
        ax_picp.annotate(
            f"{val:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, val / 2.0),
            ha="center",
            va="center",
            color="white",
            fontsize=10.5,
            fontweight="bold",
        )
    ax_picp.set_ylim(0, 102)
    ax_picp.set_xticks(x)
    ax_picp.set_xticklabels(short_names, rotation=10, ha="right")
    ax_picp.set_ylabel("Coverage Probability (%)")
    ax_picp.set_title("80% Prediction Interval Coverage (PICP)", pad=10)
    ax_picp.legend(loc="upper right", frameon=True)

    # Right: MPIW
    bars_mpiw = ax_mpiw.bar(
        x, mpiw_vals, width=0.52, color=colors, edgecolor="white"
    )
    for bar, val, unit in zip(bars_mpiw, mpiw_vals, units):
        ax_mpiw.annotate(
            f"{val:.2f} {unit}",
            xy=(bar.get_x() + bar.get_width() / 2, val),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax_mpiw.set_ylim(0, float(np.max(mpiw_vals)) * 1.18)
    ax_mpiw.set_xticks(x)
    ax_mpiw.set_xticklabels(short_names, rotation=10, ha="right")
    ax_mpiw.set_ylabel("Mean Interval Width (Native Target Units)")
    ax_mpiw.set_title("Mean Prediction Interval Width (MPIW — Native Units)", pad=10)

    fig.suptitle(
        "80% Central Prediction Interval Calibration & Sharpness (Test Set)",
        fontsize=14,
        y=1.01,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_prediction_intervals_for_dataset(
    dataset_key: str,
    predictions_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    n_samples: int = SAMPLE_INTERVAL_POINTS,
    output_path: Path | None = None,
) -> Path:
    """Plot 60 test observations sorted by true y with [q0.1, q0.9] interval band."""
    _configure_style()
    spec = get_dataset_spec(dataset_key)
    sub = predictions_df.loc[predictions_df["dataset_key"] == dataset_key].copy()
    if len(sub) > n_samples:
        sub = sub.sample(n=n_samples, random_state=RANDOM_STATE)
    sub = sub.sort_values("y_true", kind="mergesort").reset_index(drop=True)

    metric_row = metrics_df.loc[metrics_df["dataset_key"] == dataset_key].iloc[0]
    full_picp = float(metric_row["picp_80_pct"])
    full_mpiw = float(metric_row["mpiw_80"])

    x_idx = np.arange(1, len(sub) + 1)
    y_true = sub["y_true"].to_numpy(dtype=float)
    q10 = sub["y_pred_q10"].to_numpy(dtype=float)
    q50 = sub["y_pred_q50"].to_numpy(dtype=float)
    q90 = sub["y_pred_q90"].to_numpy(dtype=float)
    covered = sub["is_covered"].to_numpy(dtype=bool)

    fig, ax = plt.subplots(figsize=(12.5, 5.2))

    # Draw interval band using raw q10 and q90 (matplotlib handles ordering cleanly).
    ax.fill_between(
        x_idx,
        q10,
        q90,
        color=PALETTE["band"],
        alpha=0.25,
        label="80% Interval [q0.1, q0.9]",
    )
    ax.plot(
        x_idx,
        q50,
        color=PALETTE["mse"],
        linewidth=1.8,
        label="Predicted Median (q0.5)",
        zorder=3,
    )

    ax.scatter(
        x_idx[covered],
        y_true[covered],
        color=PALETTE["covered"],
        s=38,
        marker="o",
        edgecolor="white",
        linewidth=0.6,
        label="Observed (Inside Interval)",
        zorder=4,
    )
    ax.scatter(
        x_idx[~covered],
        y_true[~covered],
        color=PALETTE["uncovered"],
        s=52,
        marker="X",
        edgecolor="black",
        linewidth=0.4,
        label="Observed (Outside Interval)",
        zorder=5,
    )

    if spec.upper_censoring is not None:
        ax.axhline(
            spec.upper_censoring,
            color=PALETTE["censor"],
            linestyle="--",
            linewidth=1.2,
            alpha=0.8,
            label=f"Upper Cap ({spec.upper_censoring:.1f})",
        )
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, max(ymax, spec.upper_censoring * 1.12))

    sample_picp = 100.0 * float(np.mean(covered))
    ax.set_title(
        f"{spec.short_name} — 80% Prediction Intervals "
        f"(Full Test PICP={full_picp:.1f}%, MPIW={full_mpiw:.2f} {spec.unit} | "
        f"Sample PICP={sample_picp:.1f}%)",
        pad=10,
    )
    ax.set_xlabel(
        f"Test Observations Sorted by True Value (n={len(sub)} random sample, seed={RANDOM_STATE})"
    )
    ax.set_ylabel(spec.target_label)
    ax.set_xlim(0.5, len(sub) + 0.5)

    handles = [
        Patch(facecolor=PALETTE["band"], alpha=0.30, label="80% Interval [q0.1, q0.9]"),
        Line2D([0], [0], color=PALETTE["mse"], lw=1.8, label="Predicted Median (q0.5)"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=PALETTE["covered"],
            markersize=7,
            label="Observed (Covered)",
        ),
        Line2D(
            [0],
            [0],
            marker="X",
            color="w",
            markerfacecolor=PALETTE["uncovered"],
            markeredgecolor="black",
            markersize=7,
            label="Observed (Uncovered)",
        ),
    ]
    if spec.upper_censoring is not None:
        handles.append(
            Line2D(
                [0],
                [0],
                color=PALETTE["censor"],
                lw=1.2,
                ls="--",
                label=f"Upper Cap ({spec.upper_censoring:.1f})",
            )
        )
    ax.legend(handles=handles, loc="upper left", frameon=True, fontsize=9)

    fig.tight_layout()
    if output_path is None:
        output_path = FIGURES_DIR / f"prediction_intervals_{dataset_key}.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_all_plots(
    metrics_path: Path = METRICS_DIR / "baseline_metrics.csv",
    predictions_path: Path = METRICS_DIR / "baseline_predictions.csv",
) -> list[Path]:
    """Generate all baseline presentation figures from saved CSV results."""
    if not metrics_path.exists() or not predictions_path.exists():
        raise FileNotFoundError(
            "Missing experiment CSV files. Run 'python -m src.experiments' first."
        )

    metrics_df = pd.read_csv(metrics_path)
    predictions_df = pd.read_csv(predictions_path)

    generated: list[Path] = [
        plot_target_distributions(),
        plot_point_errors_comparison(metrics_df),
        plot_picp_mpiw_comparison(metrics_df),
    ]
    for dataset_key in DATASET_ORDER:
        generated.append(
            plot_prediction_intervals_for_dataset(
                dataset_key, predictions_df, metrics_df
            )
        )
    return generated


# ---------------------------------------------------------------------------
# Multi-model tuned benchmark & post-hoc sorting visualizations
# ---------------------------------------------------------------------------
FAMILY_COLORS = {
    "linear": "#6A5ACD",
    "gbr": "#2B5C8F",
    "hgb": "#1B9E77",
    "qrf": "#D95F02",
}

FAMILY_SHORT_LABELS = {
    "linear": "Linear\n(Ridge/QR)",
    "gbr": "GBR",
    "hgb": "HistGBR",
    "qrf": "RF / QRF",
}


def plot_pinball_loss_comparison(
    tuned_metrics_df: pd.DataFrame,
    output_path: Path = FIGURES_DIR / "pinball_loss_comparison.png",
) -> Path:
    """Plot Pinball Loss at tau in {0.1, 0.5, 0.9} for all 4 tuned model families."""
    _configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4))
    taus = [
        (0.1, "q10_pinball_01", "mse_pinball_01", r"$\tau = 0.1$"),
        (0.5, "q50_pinball_05", "mse_pinball_05", r"$\tau = 0.5$"),
        (0.9, "q90_pinball_09", "mse_pinball_09", r"$\tau = 0.9$"),
    ]
    n_fam = len(MODEL_FAMILY_ORDER)
    x = np.arange(len(taus))
    bar_width = 0.19
    offsets = (np.arange(n_fam) - (n_fam - 1) / 2.0) * bar_width

    for ax, dataset_key in zip(axes, DATASET_ORDER):
        spec = get_dataset_spec(dataset_key)
        ds_df = tuned_metrics_df.loc[
            tuned_metrics_df["dataset_key"] == dataset_key
        ].set_index("model_family")

        # Best MSE model by RMSE provides the MSE reference pinball loss at each tau.
        best_mse_family = ds_df["mse_rmse"].idxmin()
        best_mse_row = ds_df.loc[best_mse_family]
        max_val = 0.0

        for idx, family in enumerate(MODEL_FAMILY_ORDER):
            vals = [float(ds_df.loc[family, col]) for _, col, _, _ in taus]
            max_val = max(max_val, max(vals))
            bars = ax.bar(
                x + offsets[idx],
                vals,
                width=bar_width,
                color=FAMILY_COLORS[family],
                edgecolor="white",
                label=MODEL_FAMILY_LABELS[family],
            )
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.2f}",
                    xy=(bar.get_x() + bar.get_width() / 2.0, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    rotation=90,
                )

        mse_ref_vals = [float(best_mse_row[mcol]) for _, _, mcol, _ in taus]
        max_val = max(max_val, max(mse_ref_vals))
        ax.scatter(
            x,
            mse_ref_vals,
            color="#111111",
            marker="D",
            s=52,
            zorder=6,
            edgecolor="white",
            linewidth=0.7,
            label="Best Tuned MSE Model (Ref.)",
        )

        ax.set_ylim(0, max_val * 1.28)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, _, _, lbl in taus], fontsize=10, fontweight="bold")
        ax.set_ylabel(f"Pinball Loss ({spec.unit})")
        ax.set_title(
            f"{spec.short_name}\n(MSE ref: {FAMILY_SHORT_LABELS[best_mse_family].replace(chr(10), ' ')})",
            pad=10,
        )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=5,
        frameon=True,
        fontsize=9.2,
    )
    fig.suptitle(
        "Pinball Loss Comparison Across Quantiles and Tuned Model Families (Lower is Better)",
        fontsize=14,
        y=1.03,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_model_point_errors(
    tuned_metrics_df: pd.DataFrame,
    baseline_metrics_df: pd.DataFrame,
    output_path: Path = FIGURES_DIR / "model_comparison_point_errors.png",
) -> Path:
    """Plot 2x3 RMSE and MAE grid comparing MSE vs q50 across all 4 tuned families."""
    _configure_style()
    fig, axes = plt.subplots(2, 3, figsize=(17.0, 9.2))
    x = np.arange(len(MODEL_FAMILY_ORDER))
    bar_width = 0.35
    x_labels = [FAMILY_SHORT_LABELS[f] for f in MODEL_FAMILY_ORDER]

    row_specs = [
        ("RMSE", "mse_rmse", "q50_rmse"),
        ("MAE", "mse_mae", "q50_mae"),
    ]

    for row_idx, (metric_label, mse_col, q50_col) in enumerate(row_specs):
        for col_idx, dataset_key in enumerate(DATASET_ORDER):
            ax = axes[row_idx, col_idx]
            spec = get_dataset_spec(dataset_key)
            ds_df = tuned_metrics_df.loc[
                tuned_metrics_df["dataset_key"] == dataset_key
            ].set_index("model_family")
            base_val = float(
                baseline_metrics_df.loc[
                    baseline_metrics_df["dataset_key"] == dataset_key, mse_col
                ].iloc[0]
            )

            mse_vals = [float(ds_df.loc[f, mse_col]) for f in MODEL_FAMILY_ORDER]
            q50_vals = [float(ds_df.loc[f, q50_col]) for f in MODEL_FAMILY_ORDER]

            bars_mse = ax.bar(
                x - bar_width / 2.0,
                mse_vals,
                width=bar_width,
                color=PALETTE["mse"],
                edgecolor="white",
                label="MSE (Conditional Mean)",
            )
            bars_q50 = ax.bar(
                x + bar_width / 2.0,
                q50_vals,
                width=bar_width,
                color=PALETTE["q50"],
                edgecolor="white",
                label=r"Quantile $\tau=0.5$ (Median)",
            )
            ax.axhline(
                base_val,
                color="#444444",
                linestyle="--",
                linewidth=1.5,
                label="Untuned Baseline GBR (MSE)",
            )

            for bars in (bars_mse, bars_q50):
                for bar in bars:
                    h = bar.get_height()
                    ax.annotate(
                        f"{h:.2f}",
                        xy=(bar.get_x() + bar.get_width() / 2.0, h),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=7.6,
                        fontweight="bold",
                        zorder=7,
                        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 0.8},
                    )

            max_h = max(max(mse_vals), max(q50_vals), base_val)
            ax.set_ylim(0, max_h * 1.22)
            ax.set_xticks(x)
            ax.set_xticklabels(x_labels, fontsize=8.8)
            ax.set_ylabel(f"{metric_label} ({spec.unit})")
            if row_idx == 0:
                ax.set_title(spec.short_name, pad=10, fontsize=12)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=3,
        frameon=True,
        fontsize=10,
    )
    fig.suptitle(
        "Point Prediction Accuracy Across 4 Tuned Model Families (Test Set)",
        fontsize=14.5,
        y=1.01,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_model_intervals_comparison(
    tuned_metrics_df: pd.DataFrame,
    baseline_metrics_df: pd.DataFrame,
    output_path: Path = FIGURES_DIR / "model_comparison_intervals.png",
) -> Path:
    """Plot 2x3 grid comparing 80% PICP and MPIW across all 4 tuned model families."""
    _configure_style()
    fig, axes = plt.subplots(2, 3, figsize=(17.0, 9.2))
    x = np.arange(len(MODEL_FAMILY_ORDER))
    colors = [FAMILY_COLORS[f] for f in MODEL_FAMILY_ORDER]
    x_labels = [FAMILY_SHORT_LABELS[f] for f in MODEL_FAMILY_ORDER]

    for col_idx, dataset_key in enumerate(DATASET_ORDER):
        spec = get_dataset_spec(dataset_key)
        ds_df = tuned_metrics_df.loc[
            tuned_metrics_df["dataset_key"] == dataset_key
        ].set_index("model_family")
        base_row = baseline_metrics_df.loc[
            baseline_metrics_df["dataset_key"] == dataset_key
        ].iloc[0]

        # Row 0: PICP (%)
        ax_p = axes[0, col_idx]
        picp_vals = [float(ds_df.loc[f, "picp_80_pct"]) for f in MODEL_FAMILY_ORDER]
        base_picp = float(base_row["picp_80_pct"])
        bars_p = ax_p.bar(x, picp_vals, width=0.56, color=colors, edgecolor="white")
        ax_p.axhline(
            80.0,
            color=PALETTE["censor"],
            linestyle="--",
            linewidth=1.8,
            label="Nominal Target (80%)",
        )
        ax_p.axhline(
            base_picp,
            color="#444444",
            linestyle=":",
            linewidth=1.6,
            label="Untuned Baseline GBR",
        )
        for bar, val in zip(bars_p, picp_vals):
            ax_p.annotate(
                f"{val:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2.0, val),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                zorder=7,
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 0.8},
            )
        ax_p.set_ylim(0, 106)
        ax_p.set_xticks(x)
        ax_p.set_xticklabels(x_labels, fontsize=8.8)
        ax_p.set_ylabel("Coverage Probability (%)")
        ax_p.set_title(spec.short_name, pad=10, fontsize=12)

        # Row 1: MPIW (native units)
        ax_w = axes[1, col_idx]
        mpiw_vals = [float(ds_df.loc[f, "mpiw_80"]) for f in MODEL_FAMILY_ORDER]
        base_mpiw = float(base_row["mpiw_80"])
        bars_w = ax_w.bar(x, mpiw_vals, width=0.56, color=colors, edgecolor="white")
        ax_w.axhline(
            base_mpiw,
            color="#444444",
            linestyle=":",
            linewidth=1.6,
            label="Untuned Baseline GBR",
        )
        for bar, val in zip(bars_w, mpiw_vals):
            ax_w.annotate(
                f"{val:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2.0, val),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                zorder=7,
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 0.8},
            )
        ax_w.set_ylim(0, max(max(mpiw_vals), base_mpiw) * 1.22)
        ax_w.set_xticks(x)
        ax_w.set_xticklabels(x_labels, fontsize=8.8)
        ax_w.set_ylabel(f"Mean Width — MPIW ({spec.unit})")

    legend_handles = [
        Line2D([0], [0], color=PALETTE["censor"], lw=1.8, ls="--", label="Nominal Target (80% PICP)"),
        Line2D([0], [0], color="#444444", lw=1.6, ls=":", label="Untuned Baseline GBR"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=2,
        frameon=True,
        fontsize=10,
    )
    fig.suptitle(
        "80% Prediction Interval Coverage (PICP) & Sharpness (MPIW) — Tuned Model Families",
        fontsize=14.5,
        y=1.01,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_crossing_before_after_sorting(
    crossing_df: pd.DataFrame,
    output_path: Path = FIGURES_DIR / "crossing_before_after_sorting.png",
) -> Path:
    """Plot raw crossing rates and 80% PICP before vs after post-hoc quantile sorting."""
    _configure_style()
    fig, axes = plt.subplots(2, 3, figsize=(17.0, 9.2))
    x = np.arange(len(MODEL_FAMILY_ORDER))
    x_labels = [FAMILY_SHORT_LABELS[f] for f in MODEL_FAMILY_ORDER]
    colors = [FAMILY_COLORS[f] for f in MODEL_FAMILY_ORDER]
    bar_width = 0.35

    for col_idx, dataset_key in enumerate(DATASET_ORDER):
        spec = get_dataset_spec(dataset_key)
        ds_df = crossing_df.loc[
            crossing_df["dataset_key"] == dataset_key
        ].set_index("model_family")

        # Row 0: Raw crossing rate (%)
        ax_c = axes[0, col_idx]
        cross_vals = [float(ds_df.loc[f, "crossing_rate_pct"]) for f in MODEL_FAMILY_ORDER]
        bars_c = ax_c.bar(x, cross_vals, width=0.56, color=colors, edgecolor="white")
        for bar, val in zip(bars_c, cross_vals):
            ax_c.annotate(
                f"{val:.2f}%",
                xy=(bar.get_x() + bar.get_width() / 2.0, val),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
        max_c = max(max(cross_vals), 1.0)
        ax_c.set_ylim(0, max_c * 1.28)
        ax_c.set_xticks(x)
        ax_c.set_xticklabels(x_labels, fontsize=8.8)
        ax_c.set_ylabel("Raw Quantile Crossing (%)")
        ax_c.set_title(spec.short_name, pad=10, fontsize=12)

        # Row 1: PICP Before vs After post-hoc sorting
        ax_s = axes[1, col_idx]
        raw_picp = [float(ds_df.loc[f, "raw_picp_80_pct"]) for f in MODEL_FAMILY_ORDER]
        sorted_picp = [float(ds_df.loc[f, "sorted_picp_80_pct"]) for f in MODEL_FAMILY_ORDER]

        bars_raw = ax_s.bar(
            x - bar_width / 2.0,
            raw_picp,
            width=bar_width,
            color="#5B7FA6",
            edgecolor="white",
            label="Before Sorting (Raw)",
        )
        bars_srt = ax_s.bar(
            x + bar_width / 2.0,
            sorted_picp,
            width=bar_width,
            color=PALETTE["covered"],
            edgecolor="white",
            label="After Post-Hoc Sorting",
        )
        ax_s.axhline(
            80.0,
            color=PALETTE["censor"],
            linestyle="--",
            linewidth=1.8,
            label="Nominal Target (80%)",
        )
        for bars in (bars_raw, bars_srt):
            for bar in bars:
                val = bar.get_height()
                ax_s.annotate(
                    f"{val:.1f}",
                    xy=(bar.get_x() + bar.get_width() / 2.0, val),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    fontweight="bold",
                    zorder=7,
                    bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 0.8},
                )
        ax_s.set_ylim(0, 106)
        ax_s.set_xticks(x)
        ax_s.set_xticklabels(x_labels, fontsize=8.8)
        ax_s.set_ylabel("80% PICP (%)")

    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=3,
        frameon=True,
        fontsize=10,
    )
    fig.suptitle(
        "Quantile Crossing Rate & Impact of Post-Hoc Sorting on 80% Interval Coverage",
        fontsize=14.5,
        y=1.01,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_best_model_intervals(
    tuned_predictions_df: pd.DataFrame,
    tuned_metrics_df: pd.DataFrame,
    n_samples: int = SAMPLE_INTERVAL_POINTS,
) -> list[Path]:
    """Plot 60-sample 80% intervals for the best tuned model family per dataset."""
    _configure_style()
    output_paths: list[Path] = []

    for dataset_key in DATASET_ORDER:
        spec = get_dataset_spec(dataset_key)
        ds_metrics = tuned_metrics_df.loc[tuned_metrics_df["dataset_key"] == dataset_key]
        best_row = ds_metrics.loc[ds_metrics["mean_quantile_pinball"].idxmin()]
        best_family = str(best_row["model_family"])
        best_label = str(best_row["model_label"])
        full_picp = float(best_row["picp_80_pct"])
        full_mpiw = float(best_row["mpiw_80"])
        best_pb = float(best_row["mean_quantile_pinball"])

        sub = tuned_predictions_df.loc[
            (tuned_predictions_df["dataset_key"] == dataset_key)
            & (tuned_predictions_df["model_family"] == best_family)
        ].copy()
        if len(sub) > n_samples:
            sub = sub.sample(n=n_samples, random_state=RANDOM_STATE)
        sub = sub.sort_values("y_true", kind="mergesort").reset_index(drop=True)

        x_idx = np.arange(1, len(sub) + 1)
        y_true = sub["y_true"].to_numpy(dtype=float)
        q10 = sub["y_pred_q10"].to_numpy(dtype=float)
        q50 = sub["y_pred_q50"].to_numpy(dtype=float)
        q90 = sub["y_pred_q90"].to_numpy(dtype=float)
        covered = sub["is_covered"].to_numpy(dtype=bool)

        fig, ax = plt.subplots(figsize=(12.5, 5.2))
        ax.fill_between(
            x_idx,
            q10,
            q90,
            color=PALETTE["band"],
            alpha=0.25,
            label="80% Interval [q0.1, q0.9]",
        )
        ax.plot(
            x_idx,
            q50,
            color=PALETTE["mse"],
            linewidth=1.8,
            label="Predicted Median (q0.5)",
            zorder=3,
        )
        ax.scatter(
            x_idx[covered],
            y_true[covered],
            color=PALETTE["covered"],
            s=38,
            marker="o",
            edgecolor="white",
            linewidth=0.6,
            zorder=4,
        )
        ax.scatter(
            x_idx[~covered],
            y_true[~covered],
            color=PALETTE["uncovered"],
            s=52,
            marker="X",
            edgecolor="black",
            linewidth=0.4,
            zorder=5,
        )

        if spec.upper_censoring is not None:
            ax.axhline(
                spec.upper_censoring,
                color=PALETTE["censor"],
                linestyle="--",
                linewidth=1.2,
                alpha=0.8,
            )
            ymin, ymax = ax.get_ylim()
            ax.set_ylim(ymin, max(ymax, spec.upper_censoring * 1.12))

        sample_picp = 100.0 * float(np.mean(covered))
        ax.set_title(
            f"{spec.short_name} — Best Model: {best_label} "
            f"(Mean PB={best_pb:.3f} | Full PICP={full_picp:.1f}%, MPIW={full_mpiw:.2f} {spec.unit} | "
            f"Sample PICP={sample_picp:.1f}%)",
            pad=10,
        )
        ax.set_xlabel(
            f"Test Observations Sorted by True Value (n={len(sub)} random sample, seed={RANDOM_STATE})"
        )
        ax.set_ylabel(spec.target_label)
        ax.set_xlim(0.5, len(sub) + 0.5)

        handles = [
            Patch(facecolor=PALETTE["band"], alpha=0.30, label="80% Interval [q0.1, q0.9]"),
            Line2D([0], [0], color=PALETTE["mse"], lw=1.8, label="Predicted Median (q0.5)"),
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=PALETTE["covered"],
                markersize=7,
                label="Observed (Covered)",
            ),
            Line2D(
                [0],
                [0],
                marker="X",
                color="w",
                markerfacecolor=PALETTE["uncovered"],
                markeredgecolor="black",
                markersize=7,
                label="Observed (Uncovered)",
            ),
        ]
        if spec.upper_censoring is not None:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=PALETTE["censor"],
                    lw=1.2,
                    ls="--",
                    label=f"Upper Cap ({spec.upper_censoring:.1f})",
                )
            )
        ax.legend(handles=handles, loc="upper left", frameon=True, fontsize=9)

        fig.tight_layout()
        output_path = FIGURES_DIR / f"prediction_intervals_best_{dataset_key}.png"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=DPI, bbox_inches="tight")
        plt.close(fig)
        output_paths.append(output_path)

    return output_paths


def generate_all_tuned_plots(
    tuned_metrics_path: Path = METRICS_DIR / "tuned_metrics.csv",
    tuned_predictions_path: Path = METRICS_DIR / "tuned_predictions.csv",
    crossing_path: Path = METRICS_DIR / "crossing_comparison.csv",
    baseline_metrics_path: Path = METRICS_DIR / "baseline_metrics.csv",
) -> list[Path]:
    """Generate all multi-model tuned and post-hoc sorting figures from CSVs."""
    for req_path in (
        tuned_metrics_path,
        tuned_predictions_path,
        crossing_path,
        baseline_metrics_path,
    ):
        if not req_path.exists():
            raise FileNotFoundError(
                f"Missing required metrics file: {req_path}. "
                "Run 'python -m src.experiments' and 'python -m src.tuning' first."
            )

    tuned_metrics_df = pd.read_csv(tuned_metrics_path)
    tuned_predictions_df = pd.read_csv(tuned_predictions_path)
    crossing_df = pd.read_csv(crossing_path)
    baseline_metrics_df = pd.read_csv(baseline_metrics_path)

    generated: list[Path] = [
        plot_pinball_loss_comparison(tuned_metrics_df),
        plot_model_point_errors(tuned_metrics_df, baseline_metrics_df),
        plot_model_intervals_comparison(tuned_metrics_df, baseline_metrics_df),
        plot_crossing_before_after_sorting(crossing_df),
    ]
    generated.extend(plot_best_model_intervals(tuned_predictions_df, tuned_metrics_df))
    return generated


def main() -> None:
    """Regenerate baseline, tuned, or all figures and report output paths."""
    parser = argparse.ArgumentParser(description="Generate project figures (300 DPI).")
    parser.add_argument(
        "--mode",
        choices=("baseline", "tuned", "all"),
        default="all",
        help="Which figure set to generate (default: all).",
    )
    args = parser.parse_args()

    paths: list[Path] = []
    if args.mode in ("baseline", "all"):
        paths.extend(generate_all_plots())
    if args.mode in ("tuned", "all"):
        paths.extend(generate_all_tuned_plots())

    print(f"Generated {len(paths)} figures (300 DPI, mode='{args.mode}'):")
    for p in paths:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
