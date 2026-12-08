"""Presentation-ready visualization routines (300 DPI, English labels)."""

from __future__ import annotations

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
    """Generate all presentation figures from saved CSV results."""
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


def main() -> None:
    """Regenerate all figures and report output paths."""
    paths = generate_all_plots()
    print("Generated presentation figures (300 DPI):")
    for p in paths:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
