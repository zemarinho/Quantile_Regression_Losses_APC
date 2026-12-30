"""Generate the 5-minute English final presentation (16:9) with python-pptx.

Builds 7 main slides (exact total = 5:00 min) plus 2 optional backup Q&A slides
(Backup A1 and Backup A2). All quantitative statements are loaded from
``results/metrics/*.csv`` (and the concrete label-conflict check from
``src.data.load_dataset``) and verified against ``EXPECTED_FACTS``.

Run from the project root:

    python -m src.generate_final_presentation
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

from src.data import load_dataset

ROOT_DIR = Path(__file__).resolve().parent.parent
FIGURES_DIR = ROOT_DIR / "results" / "figures"
METRICS_DIR = ROOT_DIR / "results" / "metrics"
ASSETS_DIR = ROOT_DIR / "report" / "assets"
LOSS_FIG_PATH = ASSETS_DIR / "loss_functions_mse_vs_pinball.png"
OUTPUT_PATH = ROOT_DIR / "report" / "final_presentation.pptx"

# --- Visual identity (matching src/generate_presentation.py) ----------------
NAVY = RGBColor(0x1B, 0x36, 0x5D)
ORANGE = RGBColor(0xD9, 0x5F, 0x02)
RED_ACCENT = RGBColor(0xB9, 0x1C, 0x1C)
GREEN_ACCENT = RGBColor(0x15, 0x80, 0x3D)
BACKGROUND = RGBColor(0xF7, 0xF8, 0xFA)
CARD_FILL = RGBColor(0xFF, 0xFF, 0xFF)
CARD_BORDER = RGBColor(0xDD, 0xE1, 0xE7)
FORMULA_FILL = RGBColor(0xFD, 0xF1, 0xE8)
FORMULA_BORDER = RGBColor(0xF3, 0xC9, 0xA8)
SOFT_RED_FILL = RGBColor(0xFE, 0xF2, 0xF2)
SOFT_RED_BORDER = RGBColor(0xFE, 0xCA, 0xCA)
SOFT_GREEN_FILL = RGBColor(0xF0, 0xFD, 0xF4)
SOFT_GREEN_BORDER = RGBColor(0xBB, 0xF7, 0xD0)
TEXT_COLOR = RGBColor(0x2B, 0x2B, 0x2B)
MUTED = RGBColor(0x6B, 0x72, 0x80)
SUBTITLE_COLOR = RGBColor(0xDC, 0xE3, 0xEE)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT = "Calibri"
CODE_FONT = "Consolas"
BODY_PT = 17
MIN_MAIN_BODY_PT = 16
MIN_BACKUP_BODY_PT = 15

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
MARGIN_X = Inches(0.55)
CONTENT_W = SLIDE_W - 2 * MARGIN_X

MAIN_SLIDES = 7
BACKUP_SLIDES = 2
TOTAL_SLIDES = MAIN_SLIDES + BACKUP_SLIDES

# Exact target seconds for main slides 1..7 (sum == 300 s == 5:00)
TIMINGS = [20, 40, 45, 50, 50, 50, 45]
assert sum(TIMINGS) == 300, f"Main slide timings must sum to 300 s, got {sum(TIMINGS)}"

FOOTER_TEXT = "Quantile Regression Losses vs. MSE  |  Final Presentation  |  Machine Learning (APC) \u2014 MEEC 2026/27"

# Inline markup: **bold**, *italic*, `code`, _{subscript}, ^{superscript}
_TOKEN_RE = re.compile(r"(\*\*.+?\*\*|\*.+?\*|`.+?`|_\{.+?\}|\^\{.+?\})")

# Verified numbers interpolated directly into slides
EXPECTED_FACTS = {
    "n_concrete": "1,030",
    "n_energy": "768",
    "n_california": "20,640",
    "mse_rmse_wins": "10",
    "median_mae_wins": "5",
    "pinball_01_red_min": "13.57",
    "pinball_01_red_max": "65.98",
    "pinball_09_red_min": "36.73",
    "pinball_09_red_max": "70.35",
    "boost_picp_min": "54.55",
    "boost_picp_max": "74.20",
    "boost_cross_max": "18.18",
    "boost_cross_small_min": "12.99",
    "boost_cross_small_max": "18.18",
    "boost_cross_cal_min": "2.45",
    "boost_cross_cal_max": "2.96",
    "qrf_cross_max": "0.00",
    "concrete_qrf_picp": "82.52",
    "concrete_qrf_mpiw": "13.27",
    "concrete_linear_mpiw": "27.17",
    "boost_sort_picp_delta_min": "0.70",
    "boost_sort_picp_delta_max": "3.25",
    "energy_hgb_sorted_picp": "57.79",
    "cal_censored_n": "184",
    "cal_censored_pct": "4.46",
    "cal_censored_gbr_picp": "26.09",
    "cal_censored_hgb_picp": "20.11",
    "cal_censored_qrf_picp": "83.15",
    "scaler_max_abs_delta_rmse": "0.0078",
    "scaler_max_abs_delta_pinball": "0.0031",
    "scaler_max_abs_delta_picp": "1.30",
    "dup_excess": "25",
    "dup_groups": "11",
    "dup_split_groups": "4",
    "dup_leaked_test_rows": "6",
    "dup_leaked_test_pct": "2.91",
    "dup_max_abs_delta_q50_rmse": "0.0562",
    "dup_max_abs_delta_picp": "0.52",
    "conflict_y_high": "55.90",
    "conflict_y_low": "22.90",
    "conflict_hgb_mse_pred": "43.91",
    "conflict_hgb_mse_err": "\u221211.99",
    "conflict_hgb_q50_pred": "53.50",
    "conflict_hgb_q50_err": "\u22122.40",
}

# Audit-only checks verifying consistency with results/metrics/*.csv and report/relatorio_final.md
# (not interpolated directly into slide text).
EXPECTED_AUDIT_FACTS = {
    "n_test_california": "4,128",
    "boost_lower_miss_min": "13.57",
    "boost_lower_miss_max": "25.97",
    "boost_upper_miss_min": "12.43",
    "boost_upper_miss_max": "19.48",
    "cal_censored_gbr_q90_ratio": "2.90",
    "cal_censored_hgb_q90_ratio": "2.86",
    "hgb_scaler_strict_invariant": "True",
}


# --- Formatting & figure helpers --------------------------------------------
def fmt_mmss(seconds: int) -> str:
    """Format an integer number of seconds as M:SS."""
    mins, secs = divmod(seconds, 60)
    return f"{mins}:{secs:02d}"


def fmt_signed_minus(val: float, decimals: int = 2) -> str:
    """Format a float using Unicode minus sign U+2212 when negative."""
    s = f"{abs(val):.{decimals}f}"
    return f"\u2212{s}" if val < 0 else s


def make_loss_figure(output_path: Path = LOSS_FIG_PATH) -> Path:
    """Plot MSE vs. Pinball Loss (tau in {0.1, 0.5, 0.9}) on residuals [-2, 2]."""
    u = np.linspace(-2.0, 2.0, 801)
    mse = u**2
    pin_01 = np.maximum(0.1 * u, -0.9 * u)
    pin_05 = np.maximum(0.5 * u, -0.5 * u)
    pin_09 = np.maximum(0.9 * u, -0.1 * u)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 13,
        "axes.titlesize": 14,
        "axes.labelsize": 13.5,
        "xtick.labelsize": 12.5,
        "ytick.labelsize": 12.5,
        "legend.fontsize": 12,
    })

    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#FAFBFC")

    ax.plot(u, mse, color="#1B365D", linewidth=2.8, label="MSE: $u^2$", zorder=4)
    ax.plot(u, pin_01, color="#F59E0B", linewidth=2.2, linestyle="--", label="Pinball $\\tau$ = 0.1", zorder=3)
    ax.plot(u, pin_05, color="#D95F02", linewidth=2.2, linestyle="-.", label="Pinball $\\tau$ = 0.5", zorder=3)
    ax.plot(u, pin_09, color="#B45309", linewidth=2.3, linestyle=":", label="Pinball $\\tau$ = 0.9", zorder=3)

    ax.axvline(0, color="#9CA3AF", linewidth=1.0, linestyle="-", zorder=1)
    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(0.0, 4.0)
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_xlabel("Residual $u = y - \\hat{y}$", color="#1B365D", fontweight="bold", labelpad=6)
    ax.set_ylabel("Loss", color="#1B365D", fontweight="bold", labelpad=6)
    ax.grid(True, color="#E2E8F0", linewidth=0.8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#94A3B8")

    # Small directional cue for asymmetry
    ax.annotate(
        "Under-prediction\n(y > $\\hat{y}$): slope = $\\tau$",
        xy=(1.2, 0.9 * 1.2),
        xytext=(0.25, 3.05),
        fontsize=10.5,
        color="#7C2D12",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FDF1E8", ec="#F3C9A8", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.1),
    )

    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#DDE1E7",
        borderpad=0.5,
    )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, facecolor="white")
    plt.close(fig)
    return output_path


# --- Low-level PowerPoint helpers -------------------------------------------
def add_rich_text(
    paragraph,
    text: str,
    size: float = BODY_PT,
    color: RGBColor = TEXT_COLOR,
    bold: bool = False,
    bold_color: RGBColor | None = NAVY,
) -> None:
    """Append runs to a paragraph, interpreting the lightweight inline markup."""
    for part in _TOKEN_RE.split(text):
        if not part:
            continue
        run_bold, run_italic, font_name, baseline = bold, False, FONT, None
        run_color = color
        if part.startswith("**"):
            content, run_bold = part[2:-2], True
            run_color = bold_color if bold_color is not None else color
        elif part.startswith("`"):
            content, font_name = part[1:-1], CODE_FONT
        elif part.startswith("_{"):
            content, baseline = part[2:-1], "-25000"
        elif part.startswith("^{"):
            content, baseline = part[2:-1], "30000"
        elif part.startswith("*") and len(part) > 2:
            content, run_italic = part[1:-1], True
        else:
            content = part

        run = paragraph.add_run()
        run.text = content
        font = run.font
        font.name = font_name
        font.size = Pt(size)
        font.bold = run_bold
        font.italic = run_italic
        font.color.rgb = run_color
        if baseline is not None:
            run._r.get_or_add_rPr().set("baseline", baseline)


def set_bullet(paragraph, level: int = 0, char: str = "\u2022") -> None:
    """Turn a paragraph into a hanging-indent bullet with an orange marker."""
    pPr = paragraph._p.get_or_add_pPr()
    indent = Inches(0.24)
    pPr.set("marL", str(int(Inches(0.04) + indent * (level + 1))))
    pPr.set("indent", str(-int(indent)))
    for tag in ("a:buClr", "a:buFont", "a:buChar", "a:buNone", "a:buAutoNum"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    bu_clr = etree.SubElement(pPr, qn("a:buClr"))
    etree.SubElement(bu_clr, qn("a:srgbClr")).set("val", "D95F02")
    etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
    etree.SubElement(pPr, qn("a:buChar")).set("char", char if level == 0 else "\u2013")


def add_textbox(slide, left, top, width, height, anchor=MSO_ANCHOR.TOP, name: str | None = None):
    """Create a word-wrapped text box with small, consistent inner margins."""
    box = slide.shapes.add_textbox(left, top, width, height)
    if name:
        box.name = name
    tf = box.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.08)
    tf.margin_top = tf.margin_bottom = Inches(0.04)
    return tf


def add_bullets(
    tf,
    items,
    size: float = BODY_PT,
    space_after: float = 8,
    line_spacing: float = 1.08,
    color: RGBColor = TEXT_COLOR,
    bold_color: RGBColor | None = NAVY,
) -> None:
    """Fill a text frame with bullet items: str or (str, level) tuples."""
    first = True
    for item in items:
        text, level = (item, 0) if isinstance(item, str) else item
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after if level == 0 else 4)
        if level > 0:
            p.space_before = Pt(0)
        set_bullet(p, level)
        add_rich_text(p, text, size=size, color=color, bold_color=bold_color)


def add_card(
    slide,
    left,
    top,
    width,
    height,
    fill: RGBColor = CARD_FILL,
    border: RGBColor = CARD_BORDER,
    radius: float = 0.04,
):
    """Add a softly rounded card used as a background panel."""
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    shape.adjustments[0] = radius
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = border
    shape.line.width = Pt(1)
    shape.shadow.inherit = False
    return shape


def add_rect(slide, left, top, width, height, color: RGBColor):
    """Add a borderless solid rectangle (bands and accent bars)."""
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def add_picture_fit(slide, path: Path, left, top, max_w, max_h, valign: str = "center", border: bool = True):
    """Insert an image scaled to fit the box while preserving its aspect ratio."""
    if not path.exists():
        raise FileNotFoundError(f"Missing figure: {path}")
    with Image.open(path) as img:
        px_w, px_h = img.size
    ratio = px_w / px_h
    if max_w / max_h > ratio:
        height = int(max_h)
        width = int(round(height * ratio))
    else:
        width = int(max_w)
        height = int(round(width / ratio))
    x = int(left + (max_w - width) / 2)
    y = int(top) if valign == "top" else int(top + (max_h - height) / 2)
    pic = slide.shapes.add_picture(str(path), Emu(x), Emu(y), width=Emu(width), height=Emu(height))
    if border:
        pic.line.color.rgb = CARD_BORDER
        pic.line.width = Pt(0.75)
    return pic


def add_footer(slide, label: str) -> None:
    """Add a discreet footer with the deck name and slide counter."""
    tf = add_textbox(slide, MARGIN_X, Inches(7.04), Inches(10.5), Inches(0.32), MSO_ANCHOR.MIDDLE, "Footer")
    add_rich_text(tf.paragraphs[0], FOOTER_TEXT, size=11, color=MUTED, bold_color=None)
    tf = add_textbox(
        slide,
        SLIDE_W - MARGIN_X - Inches(1.5),
        Inches(7.04),
        Inches(1.5),
        Inches(0.32),
        MSO_ANCHOR.MIDDLE,
        "Footer",
    )
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    add_rich_text(p, label, size=11, color=ORANGE, bold=True, bold_color=ORANGE)


def new_slide(prs: Presentation):
    """Create a blank slide with the light academic background."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = BACKGROUND
    return slide


def add_title(slide, title: str, size: float = 29) -> None:
    """Add the navy slide title with an orange accent bar underneath."""
    tf = add_textbox(slide, MARGIN_X, Inches(0.28), CONTENT_W, Inches(0.72), MSO_ANCHOR.MIDDLE, "Title")
    add_rich_text(tf.paragraphs[0], title, size=size, color=NAVY, bold=True, bold_color=NAVY)
    add_rect(slide, MARGIN_X + Inches(0.08), Inches(1.03), Inches(1.35), Inches(0.055), ORANGE)


def add_card_header(slide, text: str, left, top, width, size: float = 20) -> None:
    """Add a bold section header used inside cards."""
    tf = add_textbox(slide, left, top, width, Inches(0.45), MSO_ANCHOR.MIDDLE, "CardHeader")
    add_rich_text(tf.paragraphs[0], text, size=size, color=NAVY, bold=True, bold_color=NAVY)
    add_rect(slide, left + Inches(0.08), top + Inches(0.46), Inches(0.55), Inches(0.045), ORANGE)


def set_notes(slide, header: str, body: str) -> None:
    """Store header + blank line + spoken script in the slide's speaker notes."""
    clean_body = " ".join(body.split())
    slide.notes_slide.notes_text_frame.text = f"{header}\n\n{clean_body}"


def main_notes_header(slide_num: int) -> str:
    """Build exact timing header for main slides 1..7."""
    target = TIMINGS[slide_num - 1]
    cumulative = sum(TIMINGS[:slide_num])
    return f"TARGET {fmt_mmss(target)} | CUMULATIVE {fmt_mmss(cumulative)} | Slide {slide_num} of {MAIN_SLIDES}"


# --- Data loading & strict fact verification --------------------------------
def load_facts() -> dict[str, str]:
    """Load every quantitative claim from saved CSVs and verify against EXPECTED_FACTS."""
    summary = pd.read_csv(METRICS_DIR / "dataset_summary.csv").set_index("dataset_key")
    tuned = pd.read_csv(METRICS_DIR / "tuned_metrics.csv")
    tails = pd.read_csv(METRICS_DIR / "tail_calibration.csv")
    crossing = pd.read_csv(METRICS_DIR / "crossing_comparison.csv")
    censor = pd.read_csv(METRICS_DIR / "california_censoring_analysis.csv")
    scaler = pd.read_csv(METRICS_DIR / "scaler_ablation.csv")
    dup_groups = pd.read_csv(METRICS_DIR / "concrete_duplicates_groups.csv")
    dup_impact = pd.read_csv(METRICS_DIR / "concrete_duplicates_impact.csv")
    preds = pd.read_csv(METRICS_DIR / "tuned_predictions.csv")

    assert len(tuned) == 12, f"Expected 12 rows in tuned_metrics.csv, got {len(tuned)}"

    rmse_exceptions = tuned.loc[~(tuned["mse_rmse"] < tuned["q50_rmse"]), ["dataset_key", "model_family"]]
    exc_pairs = {(r.dataset_key, r.model_family) for r in rmse_exceptions.itertuples()}
    assert exc_pairs == {("concrete", "hgb"), ("concrete", "qrf")}, (
        f"Unexpected RMSE exceptions: {exc_pairs}"
    )

    red_01 = 100.0 * (tuned["mse_pinball_01"] - tuned["q10_pinball_01"]) / tuned["mse_pinball_01"]
    red_09 = 100.0 * (tuned["mse_pinball_09"] - tuned["q90_pinball_09"]) / tuned["mse_pinball_09"]
    assert (red_01 > 0).all() and (red_09 > 0).all(), "Expected tail Pinball reductions in all 12/12 cases."

    boost = tuned[tuned["model_family"].isin(["gbr", "hgb"])]
    boost_small = boost[boost["dataset_key"].isin(["concrete", "energy"])]
    boost_cal = boost[boost["dataset_key"] == "california"]

    for ds_key, grp in tuned.groupby("dataset_key"):
        best_fam = grp.loc[grp["mean_quantile_pinball"].idxmin(), "model_family"]
        assert best_fam in {"gbr", "hgb"}, f"Expected boosting to lead mean Pinball on {ds_key}, got {best_fam}"

    qrf = tuned[tuned["model_family"] == "qrf"]
    con_qrf = tuned[(tuned["dataset_key"] == "concrete") & (tuned["model_family"] == "qrf")].iloc[0]
    con_lin = tuned[(tuned["dataset_key"] == "concrete") & (tuned["model_family"] == "linear")].iloc[0]
    cal_n_test = int(tuned.loc[tuned["dataset_key"] == "california", "n_test"].iloc[0])

    tails_boost = tails[tails["model_family"].isin(["gbr", "hgb"])]
    cross_boost = crossing[crossing["model_family"].isin(["gbr", "hgb"])]
    cross_affected = crossing[crossing["crossing_rate_pct"] > 0]
    assert (cross_affected["mean_pinball_delta"] < 0).all(), (
        "Expected post-hoc sorting to lower mean Pinball Loss in every affected case."
    )
    ene_hgb_sorted_picp = float(
        crossing.loc[
            (crossing["dataset_key"] == "energy") & (crossing["model_family"] == "hgb"),
            "sorted_picp_80_pct",
        ].iloc[0]
    )

    cen_only = censor[censor["subset"] == "censored"].set_index("model_family")
    unc_only = censor[censor["subset"] == "uncensored"].set_index("model_family")
    gbr_q90_ratio = float(cen_only.loc["gbr", "q90_pinball_09"] / unc_only.loc["gbr", "q90_pinball_09"])
    hgb_q90_ratio = float(cen_only.loc["hgb", "q90_pinball_09"] / unc_only.loc["hgb", "q90_pinball_09"])

    hgb_scaler = scaler[
        (scaler["model_family"] == "hgb") & (scaler["dataset_key"].isin(["energy", "california"]))
    ]
    zero_cols = [c for c in scaler.columns if c.startswith("delta_") or c.startswith("max_abs_diff_")]
    strict_inv = bool((hgb_scaler[zero_cols] == 0).all().all())
    assert strict_inv, "Expected HistGBR to be strictly invariant to StandardScaler on energy and california."

    split_dups = dup_groups[dup_groups["split_status"] == "split_train_test"]
    n_leaked = int(split_dups["n_in_test"].sum())
    n_con_test = int(tuned.loc[tuned["dataset_key"] == "concrete", "n_test"].iloc[0])
    dup_unseen = dup_impact[dup_impact["subset"] == "unseen_test"]

    # Concrete label conflict at indices 106, 109, 111 vs. 114
    X_con, y_con = load_dataset("concrete")
    assert float(y_con.loc[106]) == float(y_con.loc[109]) == float(y_con.loc[111]) == 55.90
    assert float(y_con.loc[114]) == 22.90
    assert (X_con.loc[106] == X_con.loc[114]).all() and (X_con.loc[109] == X_con.loc[114]).all()

    hgb_106 = preds[
        (preds["dataset_key"] == "concrete")
        & (preds["model_family"] == "hgb")
        & (preds["sample_index"] == 106)
    ].iloc[0]
    hgb_109 = preds[
        (preds["dataset_key"] == "concrete")
        & (preds["model_family"] == "hgb")
        & (preds["sample_index"] == 109)
    ].iloc[0]
    assert np.isclose(hgb_106["y_pred_mse"], hgb_109["y_pred_mse"])
    assert np.isclose(hgb_106["y_pred_q50"], hgb_109["y_pred_q50"])

    y_106 = float(hgb_106["y_true"])
    mse_pred_106 = float(hgb_106["y_pred_mse"])
    q50_pred_106 = float(hgb_106["y_pred_q50"])

    facts = {
        "n_concrete": f"{int(summary.loc['concrete', 'n_samples']):,}",
        "n_energy": f"{int(summary.loc['energy', 'n_samples']):,}",
        "n_california": f"{int(summary.loc['california', 'n_samples']):,}",
        "mse_rmse_wins": f"{int((tuned['mse_rmse'] < tuned['q50_rmse']).sum())}",
        "median_mae_wins": f"{int((tuned['q50_mae'] < tuned['mse_mae']).sum())}",
        "pinball_01_red_min": f"{float(red_01.min()):.2f}",
        "pinball_01_red_max": f"{float(red_01.max()):.2f}",
        "pinball_09_red_min": f"{float(red_09.min()):.2f}",
        "pinball_09_red_max": f"{float(red_09.max()):.2f}",
        "boost_picp_min": f"{float(boost['picp_80_pct'].min()):.2f}",
        "boost_picp_max": f"{float(boost['picp_80_pct'].max()):.2f}",
        "boost_cross_max": f"{float(boost['crossing_rate_pct'].max()):.2f}",
        "boost_cross_small_min": f"{float(boost_small['crossing_rate_pct'].min()):.2f}",
        "boost_cross_small_max": f"{float(boost_small['crossing_rate_pct'].max()):.2f}",
        "boost_cross_cal_min": f"{float(boost_cal['crossing_rate_pct'].min()):.2f}",
        "boost_cross_cal_max": f"{float(boost_cal['crossing_rate_pct'].max()):.2f}",
        "qrf_cross_max": f"{float(qrf['crossing_rate_pct'].max()):.2f}",
        "concrete_qrf_picp": f"{float(con_qrf['picp_80_pct']):.2f}",
        "concrete_qrf_mpiw": f"{float(con_qrf['mpiw_80']):.2f}",
        "concrete_linear_mpiw": f"{float(con_lin['mpiw_80']):.2f}",
        "boost_sort_picp_delta_min": f"{float(cross_boost['picp_delta_pp'].min()):.2f}",
        "boost_sort_picp_delta_max": f"{float(cross_boost['picp_delta_pp'].max()):.2f}",
        "energy_hgb_sorted_picp": f"{ene_hgb_sorted_picp:.2f}",
        "cal_censored_n": f"{int(cen_only.loc['gbr', 'n_samples'])}",
        "cal_censored_pct": f"{float(cen_only.loc['gbr', 'pct_of_test']):.2f}",
        "cal_censored_gbr_picp": f"{float(cen_only.loc['gbr', 'picp_80_pct']):.2f}",
        "cal_censored_hgb_picp": f"{float(cen_only.loc['hgb', 'picp_80_pct']):.2f}",
        "cal_censored_qrf_picp": f"{float(cen_only.loc['qrf', 'picp_80_pct']):.2f}",
        "scaler_max_abs_delta_rmse": f"{float(scaler['delta_mse_rmse'].abs().max()):.4f}",
        "scaler_max_abs_delta_pinball": f"{float(scaler['delta_mean_pinball'].abs().max()):.4f}",
        "scaler_max_abs_delta_picp": f"{float(scaler['delta_picp_80_pp'].abs().max()):.2f}",
        "dup_excess": f"{int(dup_groups['n_excess_duplicates'].sum())}",
        "dup_groups": f"{int(len(dup_groups))}",
        "dup_split_groups": f"{int(len(split_dups))}",
        "dup_leaked_test_rows": f"{n_leaked}",
        "dup_leaked_test_pct": f"{100.0 * n_leaked / n_con_test:.2f}",
        "dup_max_abs_delta_q50_rmse": f"{float(dup_unseen['delta_q50_rmse_vs_all'].abs().max()):.4f}",
        "dup_max_abs_delta_picp": f"{float(dup_unseen['delta_picp_vs_all_pp'].abs().max()):.2f}",
        "conflict_y_high": f"{float(y_con.loc[106]):.2f}",
        "conflict_y_low": f"{float(y_con.loc[114]):.2f}",
        "conflict_hgb_mse_pred": f"{mse_pred_106:.2f}",
        "conflict_hgb_mse_err": fmt_signed_minus(mse_pred_106 - y_106, 2),
        "conflict_hgb_q50_pred": f"{q50_pred_106:.2f}",
        "conflict_hgb_q50_err": fmt_signed_minus(q50_pred_106 - y_106, 2),
    }

    audit_facts = {
        "n_test_california": f"{cal_n_test:,}",
        "boost_lower_miss_min": f"{float(tails_boost['lower_miss_pct'].min()):.2f}",
        "boost_lower_miss_max": f"{float(tails_boost['lower_miss_pct'].max()):.2f}",
        "boost_upper_miss_min": f"{float(tails_boost['upper_miss_pct'].min()):.2f}",
        "boost_upper_miss_max": f"{float(tails_boost['upper_miss_pct'].max()):.2f}",
        "cal_censored_gbr_q90_ratio": f"{gbr_q90_ratio:.2f}",
        "cal_censored_hgb_q90_ratio": f"{hgb_q90_ratio:.2f}",
        "hgb_scaler_strict_invariant": str(strict_inv),
    }

    for k, expected in EXPECTED_FACTS.items():
        if facts.get(k) != expected:
            raise ValueError(f"Fact mismatch for '{k}': expected {expected!r}, got {facts.get(k)!r}")
    for k, expected in EXPECTED_AUDIT_FACTS.items():
        if audit_facts.get(k) != expected:
            raise ValueError(f"Audit fact mismatch for '{k}': expected {expected!r}, got {audit_facts.get(k)!r}")
    return facts


# --- Slide builders ---------------------------------------------------------
def slide_1_title(prs: Presentation) -> None:
    """Slide 1: Title, course, team members, and concise study context."""
    slide = new_slide(prs)
    add_rect(slide, 0, 0, SLIDE_W, Inches(2.95), NAVY)
    add_rect(slide, 0, Inches(2.95), SLIDE_W, Inches(0.08), ORANGE)

    tf = add_textbox(slide, MARGIN_X, Inches(0.55), CONTENT_W, Inches(1.45), MSO_ANCHOR.MIDDLE, "Title")
    p = tf.paragraphs[0]
    p.line_spacing = 1.08
    add_rich_text(
        p,
        "Quantile Regression Losses vs.\nMean Squared Error on Tabular Data",
        size=36,
        color=WHITE,
        bold=True,
        bold_color=WHITE,
    )

    tf = add_textbox(slide, MARGIN_X, Inches(2.12), CONTENT_W, Inches(0.55), MSO_ANCHOR.MIDDLE, "Subtitle")
    add_rich_text(
        tf.paragraphs[0],
        "Final Presentation \u2014 Machine Learning (APC) \u00b7 MEEC 2026/27",
        size=20,
        color=SUBTITLE_COLOR,
        bold_color=WHITE,
    )

    tf = add_textbox(slide, MARGIN_X, Inches(3.22), CONTENT_W, Inches(0.52), MSO_ANCHOR.MIDDLE, "Team")
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    add_rich_text(
        p,
        "**Ant\u00f3nio Fernandes** (202305582)   \u00b7   **Jos\u00e9 Marinho** (202304867)   \u00b7   "
        "**Santiago Marques** (202304598)",
        size=18,
        color=MUTED,
        bold_color=NAVY,
    )

    card_x = Inches(1.9)
    card_w = SLIDE_W - 2 * card_x
    card_top = Inches(4.02)
    card_h = Inches(2.42)
    add_card(slide, card_x, card_top, card_w, card_h)
    add_card_header(slide, "Study Scope", card_x + Inches(0.35), card_top + Inches(0.18), card_w - Inches(0.7))

    tf = add_textbox(
        slide,
        card_x + Inches(0.35),
        card_top + Inches(0.84),
        card_w - Inches(0.7),
        Inches(1.4),
        name="Body",
    )
    add_bullets(tf, [
        "3 tabular datasets \u00b7 4 model families \u00b7 \u03c4 \u2208 {0.1, 0.5, 0.9}",
        "Point accuracy, tail accuracy and 80% prediction intervals",
        "Python 3.13 \u00b7 scikit-learn 1.9.1",
    ], size=19, space_after=10)

    add_footer(slide, f"1 / {MAIN_SLIDES}")
    set_notes(
        slide,
        main_notes_header(1),
        """
        Good afternoon. We are Ant\u00f3nio Fernandes, Jos\u00e9 Marinho and Santiago Marques.
        In this five-minute talk, our project compares quantile regression losses with the standard mean squared error
        on tabular data, across three datasets and four model families, for the Machine Learning course.
        """,
    )


def slide_2_motivation(prs: Presentation) -> None:
    """Slide 2: MSE vs. Pinball Loss figure, intuition, and research question."""
    slide = new_slide(prs)
    add_title(slide, "Why Go Beyond MSE? Mean vs. Quantiles")

    top = Inches(1.28)
    row_h = Inches(4.12)
    img_card_w = Inches(6.55)
    add_card(slide, MARGIN_X, top, img_card_w, row_h)
    add_picture_fit(
        slide,
        LOSS_FIG_PATH,
        MARGIN_X + Inches(0.12),
        top + Inches(0.12),
        img_card_w - Inches(0.24),
        row_h - Inches(0.24),
    )

    right_x = MARGIN_X + img_card_w + Inches(0.28)
    right_w = SLIDE_W - MARGIN_X - right_x

    # Formula callout card
    formula_h = Inches(0.76)
    add_card(slide, right_x, top, right_w, formula_h, fill=FORMULA_FILL, border=FORMULA_BORDER)
    tf = add_textbox(slide, right_x + Inches(0.12), top, right_w - Inches(0.24), formula_h, MSO_ANCHOR.MIDDLE, "Formula")
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    add_rich_text(p, "L_{\u03c4}(y, \u0177) = max( \u03c4(y \u2212 \u0177),  (\u03c4 \u2212 1)(y \u2212 \u0177) )", size=20, color=NAVY, bold=True)

    # Bullets card
    bullet_top = top + formula_h + Inches(0.2)
    bullet_h = row_h - formula_h - Inches(0.2)
    add_card(slide, right_x, bullet_top, right_w, bullet_h)
    tf = add_textbox(
        slide,
        right_x + Inches(0.22),
        bullet_top + Inches(0.2),
        right_w - Inches(0.44),
        bullet_h - Inches(0.32),
        MSO_ANCHOR.MIDDLE,
        "Body",
    )
    add_bullets(tf, [
        "**MSE** \u2192 conditional **mean**: one number, sensitive to outliers, no uncertainty.",
        "**Pinball Loss** \u2192 conditional **\u03c4-quantile**: asymmetric (\u03c4 = 0.9: under-prediction costs 9\u00d7 more).",
        "\u03c4 \u2208 {0.1, 0.5, 0.9} \u2192 robust **median** + **80% interval** [q\u0302_{0.1}, q\u0302_{0.9}].",
    ], size=17.5, space_after=14, line_spacing=1.15)

    # Full-width research question card
    rq_top = top + row_h + Inches(0.24)
    rq_h = Inches(1.16)
    add_card(slide, MARGIN_X, rq_top, CONTENT_W, rq_h, fill=FORMULA_FILL, border=FORMULA_BORDER)
    add_rect(slide, MARGIN_X, rq_top + Inches(0.14), Inches(0.1), rq_h - Inches(0.28), ORANGE)
    tf = add_textbox(
        slide,
        MARGIN_X + Inches(0.26),
        rq_top + Inches(0.1),
        CONTENT_W - Inches(0.46),
        rq_h - Inches(0.2),
        MSO_ANCHOR.MIDDLE,
        "Body",
    )
    p = tf.paragraphs[0]
    p.line_spacing = 1.15
    add_rich_text(
        p,
        "**Research question:** *Under what conditions does quantile regression offer advantages over "
        "traditional MSE minimization, both in point accuracy (median vs. mean) and in quantifying "
        "predictive uncertainty?*",
        size=18.5,
        color=TEXT_COLOR,
        bold_color=NAVY,
    )

    add_footer(slide, f"2 / {MAIN_SLIDES}")
    set_notes(
        slide,
        main_notes_header(2),
        """
        A model trained with MSE predicts the conditional mean: one number, sensitive to outliers, and
        silent about uncertainty. The pinball loss is asymmetric. For tau equal to 0.9, under-predicting
        costs nine times more than over-predicting, so the minimizer is the 90th percentile. With tau at
        0.1, 0.5 and 0.9 we get a robust median and an 80 percent prediction interval. Our research
        question is: under what conditions does quantile regression offer advantages over MSE minimization,
        both in point accuracy and in quantifying predictive uncertainty?
        """,
    )


def slide_3_datasets_protocol(prs: Presentation, facts: dict[str, str]) -> None:
    """Slide 3: Target distributions + concise datasets and protocol cards."""
    slide = new_slide(prs)
    add_title(slide, "Datasets & Experimental Protocol")

    img_card_top = Inches(1.18)
    img_card_h = Inches(2.92)
    add_card(slide, MARGIN_X, img_card_top, CONTENT_W, img_card_h)
    add_picture_fit(
        slide,
        FIGURES_DIR / "target_distributions.png",
        MARGIN_X + Inches(0.14),
        img_card_top + Inches(0.08),
        CONTENT_W - Inches(0.28),
        img_card_h - Inches(0.16),
    )

    cards_top = img_card_top + img_card_h + Inches(0.18)
    cards_h = Inches(2.60)
    gap = Inches(0.26)
    col_w = (CONTENT_W - gap) / 2

    # Left card: Datasets
    add_card(slide, MARGIN_X, cards_top, col_w, cards_h)
    add_card_header(slide, "Datasets", MARGIN_X + Inches(0.24), cards_top + Inches(0.12), col_w - Inches(0.48))
    tf = add_textbox(
        slide,
        MARGIN_X + Inches(0.24),
        cards_top + Inches(0.68),
        col_w - Inches(0.48),
        cards_h - Inches(0.80),
        MSO_ANCHOR.MIDDLE,
        "Body",
    )
    add_bullets(tf, [
        f"*Concrete*: **{facts['n_concrete']}** \u00b7 strength (MPa) \u00b7 near-symmetric",
        f"*Energy*: **{facts['n_energy']}** \u00b7 Heating Load `Y1` (kWh/m^{{2}}) \u00b7 bimodal",
        f"*California*: **{facts['n_california']}** \u00b7 `MedHouseVal` (`$100k`) \u00b7 skewed, capped at `5.0`",
    ], size=16.5, space_after=10, line_spacing=1.10)

    # Right card: Protocol
    rx = MARGIN_X + col_w + gap
    add_card(slide, rx, cards_top, col_w, cards_h)
    add_card_header(slide, "Protocol", rx + Inches(0.24), cards_top + Inches(0.12), col_w - Inches(0.48))
    tf = add_textbox(
        slide,
        rx + Inches(0.24),
        cards_top + Inches(0.68),
        col_w - Inches(0.48),
        cards_h - Inches(0.80),
        MSO_ANCHOR.MIDDLE,
        "Body",
    )
    add_bullets(tf, [
        "Fixed **80/20** split (`random_state=42`)",
        "`StandardScaler` inside `Pipeline` \u2192 no data leakage",
        "`Linear` \u00b7 `GBR` \u00b7 `HistGBR` \u00b7 `RF/QRF` (Meinshausen, 2006)",
        "Tuned by **5-fold** `KFold` CV on train, native loss",
    ], size=16.0, space_after=7, line_spacing=1.06)

    add_footer(slide, f"3 / {MAIN_SLIDES}")
    set_notes(
        slide,
        main_notes_header(3),
        f"""
        We chose three datasets with different regimes. Concrete strength has {facts['n_concrete']} samples,
        in megapascals, and is close to symmetric. Energy efficiency has {facts['n_energy']} buildings; we
        predict the heating load, Y1, which is bimodal. California Housing is much larger,
        {facts['n_california']} districts, right-skewed, and capped at 5.0, in units of 100 thousand dollars.
        The protocol is identical everywhere: a fixed 80/20 split, a StandardScaler inside a Pipeline so no
        test information leaks, and four model families: linear, gradient boosting, histogram gradient
        boosting, and random forests with Quantile Regression Forests. Each model is tuned with 5-fold
        cross-validation on the training set, using its own loss.
        """,
    )


def add_kpi_tile(slide, left, top, width, height, value: str, label: str, value_color: RGBColor = ORANGE) -> None:
    """Add a rounded KPI tile with a bold large metric and short description."""
    add_card(slide, left, top, width, height)
    add_rect(slide, left + Inches(0.02), top + Inches(0.18), Inches(0.08), height - Inches(0.36), value_color)
    tf = add_textbox(slide, left + Inches(0.22), top + Inches(0.12), width - Inches(0.34), Inches(0.62), MSO_ANCHOR.BOTTOM, "KPI")
    add_rich_text(tf.paragraphs[0], f"**{value}**", size=27, color=value_color, bold=True, bold_color=value_color)
    tf = add_textbox(slide, left + Inches(0.22), top + Inches(0.74), width - Inches(0.34), height - Inches(0.84), MSO_ANCHOR.TOP, "Body")
    p = tf.paragraphs[0]
    p.line_spacing = 1.08
    add_rich_text(p, label, size=16, color=TEXT_COLOR, bold_color=NAVY)


def slide_4_point_vs_tails(prs: Presentation, facts: dict[str, str]) -> None:
    """Slide 4: Point error figure paired with 3 KPI tiles and bottom takeaway."""
    slide = new_slide(prs)
    add_title(slide, "Point Accuracy vs. Tail Accuracy")

    top = Inches(1.26)
    row_h = Inches(4.78)
    img_card_w = Inches(8.0)
    add_card(slide, MARGIN_X, top, img_card_w, row_h)
    add_picture_fit(
        slide,
        FIGURES_DIR / "model_comparison_point_errors.png",
        MARGIN_X + Inches(0.1),
        top + Inches(0.1),
        img_card_w - Inches(0.2),
        row_h - Inches(0.2),
    )

    rx = MARGIN_X + img_card_w + Inches(0.26)
    rw = SLIDE_W - MARGIN_X - rx
    tile_gap = Inches(0.18)
    tile_h = (row_h - 2 * tile_gap) / 3

    add_kpi_tile(
        slide,
        rx,
        top,
        rw,
        tile_h,
        f"{facts['mse_rmse_wins']}/12",
        "MSE wins RMSE (exceptions: `HistGBR`, `QRF` on *Concrete*)",
        NAVY,
    )
    add_kpi_tile(
        slide,
        rx,
        top + tile_h + tile_gap,
        rw,
        tile_h,
        f"{facts['pinball_01_red_min']}%\u2013{facts['pinball_01_red_max']}%",
        "lower Pinball Loss at \u03c4 = 0.1 (12/12)",
        ORANGE,
    )
    add_kpi_tile(
        slide,
        rx,
        top + 2 * (tile_h + tile_gap),
        rw,
        tile_h,
        f"{facts['pinball_09_red_min']}%\u2013{facts['pinball_09_red_max']}%",
        "lower Pinball Loss at \u03c4 = 0.9 (12/12)",
        ORANGE,
    )

    banner_top = top + row_h + Inches(0.18)
    banner_h = Inches(0.64)
    add_card(slide, MARGIN_X, banner_top, CONTENT_W, banner_h, fill=FORMULA_FILL, border=FORMULA_BORDER)
    tf = add_textbox(slide, MARGIN_X + Inches(0.2), banner_top, CONTENT_W - Inches(0.4), banner_h, MSO_ANCHOR.MIDDLE, "Body")
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    add_rich_text(
        p,
        f"Median wins MAE in only **{facts['median_mae_wins']}/12** \u2192 for tails, train with the matching loss.",
        size=18,
        color=NAVY,
        bold_color=ORANGE,
    )

    add_footer(slide, f"4 / {MAIN_SLIDES}")
    set_notes(
        slide,
        main_notes_header(4),
        f"""
        First, point accuracy. The chart compares the MSE model with the median model in every family.
        As theory predicts, MSE gives the lower RMSE in {facts['mse_rmse_wins']} of the 12 cases; the two
        exceptions are both on Concrete, with HistGBR and QRF. The median wins on MAE in
        {facts['median_mae_wins']} of 12 cases, so its advantage is not universal. The tails tell a very
        different story. In all 12 cases, training for tau 0.1 cuts the lower-tail pinball loss by
        {facts['pinball_01_red_min']} to {facts['pinball_01_red_max']} percent compared with the MSE
        prediction, and training for tau 0.9 cuts the upper-tail loss by {facts['pinball_09_red_min']} to
        {facts['pinball_09_red_max']} percent. So, if you care about the tails, you need the matching loss.
        """,
    )


def slide_5_intervals(prs: Presentation, facts: dict[str, str]) -> None:
    """Slide 5: 80% prediction intervals figure + trade-off bullets + navy banner."""
    slide = new_slide(prs)
    add_title(slide, "80% Prediction Intervals: Lowest Loss \u2260 Best Coverage", size=27.5)

    top = Inches(1.26)
    row_h = Inches(4.78)
    img_card_w = Inches(8.0)
    add_card(slide, MARGIN_X, top, img_card_w, row_h)
    add_picture_fit(
        slide,
        FIGURES_DIR / "model_comparison_intervals.png",
        MARGIN_X + Inches(0.1),
        top + Inches(0.1),
        img_card_w - Inches(0.2),
        row_h - Inches(0.2),
    )

    rx = MARGIN_X + img_card_w + Inches(0.26)
    rw = SLIDE_W - MARGIN_X - rx
    add_card(slide, rx, top, rw, row_h)
    add_card_header(slide, "Key Trade-Offs", rx + Inches(0.22), top + Inches(0.16), rw - Inches(0.44))
    tf = add_textbox(
        slide,
        rx + Inches(0.22),
        top + Inches(0.78),
        rw - Inches(0.44),
        row_h - Inches(0.92),
        MSO_ANCHOR.MIDDLE,
        "Body",
    )
    add_bullets(tf, [
        f"`GBR`/`HistGBR`: lowest Pinball Loss, but PICP **{facts['boost_picp_min']}%\u2013{facts['boost_picp_max']}%** "
        "(target 80%), both tails miss",
        f"Quantile crossing up to **{facts['boost_cross_max']}%**",
        f"`QRF`: **{facts['qrf_cross_max']}%** crossing, best trade-off on *Concrete*: "
        f"**{facts['concrete_qrf_picp']}%**, MPIW **{facts['concrete_qrf_mpiw']} MPa**",
        f"`Linear`: well calibrated but wide ({facts['concrete_linear_mpiw']} MPa)",
    ], size=16.5, space_after=14, line_spacing=1.14)

    banner_top = top + row_h + Inches(0.18)
    banner_h = Inches(0.64)
    add_card(slide, MARGIN_X, banner_top, CONTENT_W, banner_h, fill=NAVY, border=NAVY)
    tf = add_textbox(slide, MARGIN_X + Inches(0.2), banner_top, CONTENT_W - Inches(0.4), banner_h, MSO_ANCHOR.MIDDLE, "Body")
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    add_rich_text(
        p,
        "**Lowest Pinball Loss \u2260 best-calibrated intervals** \u2192 check PICP + MPIW + tails.",
        size=18.5,
        color=SUBTITLE_COLOR,
        bold_color=WHITE,
    )

    add_footer(slide, f"5 / {MAIN_SLIDES}")
    set_notes(
        slide,
        main_notes_header(5),
        f"""
        Now the 80 percent intervals, the most important trade-off of the study. Tuned GBR and HistGBR
        achieve the lowest mean pinball loss, but their intervals are too narrow: coverage is only
        {facts['boost_picp_min']} to {facts['boost_picp_max']} percent, and both tails miss, not just one.
        Their quantiles also cross in up to {facts['boost_cross_max']} percent of test samples. The linear
        model is the best calibrated, but its intervals are very wide, {facts['concrete_linear_mpiw']} MPa
        on Concrete. Quantile Regression Forests never cross, by construction, and give the best trade-off
        on Concrete: {facts['concrete_qrf_picp']} percent coverage with a mean width of
        {facts['concrete_qrf_mpiw']} MPa. In short, the lowest pinball loss does not mean the best intervals.
        """,
    )


def add_mini_stat_tile(
    slide,
    left,
    top,
    width,
    height,
    model: str,
    value: str,
    fill: RGBColor,
    border: RGBColor,
    color: RGBColor,
) -> None:
    """Compact tile for censored PICP comparison on Slide 6."""
    add_card(slide, left, top, width, height, fill=fill, border=border)
    tf = add_textbox(slide, left + Inches(0.06), top + Inches(0.1), width - Inches(0.12), Inches(0.36), MSO_ANCHOR.MIDDLE, "Body")
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    add_rich_text(p, f"`{model}`", size=16, color=NAVY, bold=True, bold_color=NAVY)
    tf = add_textbox(slide, left + Inches(0.06), top + Inches(0.46), width - Inches(0.12), height - Inches(0.56), MSO_ANCHOR.MIDDLE, "KPI")
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    add_rich_text(p, f"**{value}**", size=24, color=color, bold=True, bold_color=color)


def slide_6_censoring_crossing(prs: Presentation, facts: dict[str, str]) -> None:
    """Slide 6: California censoring impact + post-hoc sorting summary."""
    slide = new_slide(prs)
    add_title(slide, "Upper Censoring in California & Quantile Crossing")

    top = Inches(1.26)
    row_h = Inches(5.55)
    img_card_w = Inches(6.95)
    add_card(slide, MARGIN_X, top, img_card_w, row_h)
    add_picture_fit(
        slide,
        FIGURES_DIR / "california_censoring_impact.png",
        MARGIN_X + Inches(0.12),
        top + Inches(0.14),
        img_card_w - Inches(0.24),
        row_h - Inches(0.28),
    )

    rx = MARGIN_X + img_card_w + Inches(0.28)
    rw = SLIDE_W - MARGIN_X - rx

    # Censored subset header
    hdr_h = Inches(0.84)
    add_card(slide, rx, top, rw, hdr_h, fill=FORMULA_FILL, border=FORMULA_BORDER)
    tf = add_textbox(slide, rx + Inches(0.14), top, rw - Inches(0.28), hdr_h, MSO_ANCHOR.MIDDLE, "Body")
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    add_rich_text(
        p,
        f"**{facts['cal_censored_n']}** censored test samples\n(`y \u2265 5.0`, {facts['cal_censored_pct']}%)",
        size=17.0,
        color=NAVY,
        bold_color=ORANGE,
    )

    # Row label
    lbl_top = top + hdr_h + Inches(0.2)
    tf = add_textbox(slide, rx, lbl_top, rw, Inches(0.36), MSO_ANCHOR.MIDDLE, "Body")
    add_rich_text(tf.paragraphs[0], "**PICP on censored samples** (target 80%)", size=16.5, color=NAVY, bold_color=NAVY)

    # 3 stat tiles
    tiles_top = lbl_top + Inches(0.42)
    tiles_h = Inches(1.26)
    t_gap = Inches(0.16)
    tw = (rw - 2 * t_gap) / 3
    add_mini_stat_tile(
        slide, rx, tiles_top, tw, tiles_h,
        "GBR", f"{facts['cal_censored_gbr_picp']}%",
        SOFT_RED_FILL, SOFT_RED_BORDER, RED_ACCENT,
    )
    add_mini_stat_tile(
        slide, rx + tw + t_gap, tiles_top, tw, tiles_h,
        "HistGBR", f"{facts['cal_censored_hgb_picp']}%",
        SOFT_RED_FILL, SOFT_RED_BORDER, RED_ACCENT,
    )
    add_mini_stat_tile(
        slide, rx + 2 * (tw + t_gap), tiles_top, tw, tiles_h,
        "QRF", f"{facts['cal_censored_qrf_picp']}%",
        SOFT_GREEN_FILL, SOFT_GREEN_BORDER, GREEN_ACCENT,
    )

    # Post-hoc sorting card
    sort_top = tiles_top + tiles_h + Inches(0.24)
    sort_h = top + row_h - sort_top
    add_card(slide, rx, sort_top, rw, sort_h)
    add_card_header(slide, "Post-hoc sorting", rx + Inches(0.24), sort_top + Inches(0.16), rw - Inches(0.48))
    tf = add_textbox(
        slide,
        rx + Inches(0.24),
        sort_top + Inches(0.76),
        rw - Inches(0.48),
        sort_h - Inches(0.9),
        MSO_ANCHOR.MIDDLE,
        "Body",
    )
    add_bullets(tf, [
        "Crossing \u2192 **0%**",
        f"Boosting PICP **+{facts['boost_sort_picp_delta_min']} to +{facts['boost_sort_picp_delta_max']} pp**",
        "Lower mean Pinball Loss in every affected case, but under-coverage remains",
    ], size=17, space_after=12, line_spacing=1.14)

    add_footer(slide, f"6 / {MAIN_SLIDES}")
    set_notes(
        slide,
        main_notes_header(6),
        f"""
        California Housing adds a special difficulty: prices are capped at 5.0. In the test set,
        {facts['cal_censored_n']} houses, {facts['cal_censored_pct']} percent, sit at that cap. On these
        censored samples, coverage collapses to {facts['cal_censored_gbr_picp']} percent for GBR and
        {facts['cal_censored_hgb_picp']} percent for HistGBR, and their upper-tail loss almost triples.
        QRF keeps {facts['cal_censored_qrf_picp']} percent coverage, because it predicts actual training
        values, including the cap itself. For crossing, a simple fix works: sorting the three quantiles of
        each sample removes all crossings. For boosting, it raised coverage by
        {facts['boost_sort_picp_delta_min']} to {facts['boost_sort_picp_delta_max']} percentage points and
        lowered the mean pinball loss in every affected case. But sorting does not fix the under-coverage.
        """,
    )


def slide_7_conclusion(prs: Presentation, facts: dict[str, str]) -> None:
    """Slide 7: Explicit answer to the research question + 3 takeaway cards."""
    slide = new_slide(prs)
    add_title(slide, "Conclusion & Practical Takeaways")

    banner_top = Inches(1.28)
    banner_h = Inches(1.22)
    add_card(slide, MARGIN_X, banner_top, CONTENT_W, banner_h, fill=NAVY, border=NAVY)
    add_rect(slide, MARGIN_X, banner_top + Inches(0.18), Inches(0.1), banner_h - Inches(0.36), ORANGE)
    tf = add_textbox(
        slide,
        MARGIN_X + Inches(0.32),
        banner_top + Inches(0.08),
        CONTENT_W - Inches(0.56),
        banner_h - Inches(0.16),
        MSO_ANCHOR.MIDDLE,
        "Body",
    )
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    p.line_spacing = 1.18
    add_rich_text(
        p,
        "Quantile regression pays off for **tails, uncertainty and robustness**.\n"
        "MSE remains best when the only goal is **RMSE**.",
        size=21,
        color=SUBTITLE_COLOR,
        bold_color=WHITE,
    )

    cards_top = banner_top + banner_h + Inches(0.32)
    cards_h = Inches(4.02)
    gap = Inches(0.24)
    col_w = (CONTENT_W - 2 * gap) / 3

    panels = [
        (
            "Quantiles win",
            GREEN_ACCENT,
            [
                "Tail Pinball Loss lower in **12/12**",
                f"Median robust to label noise (MAE {facts['median_mae_wins']}/12)",
                f"`QRF`: {facts['qrf_cross_max']}% crossing, {facts['cal_censored_qrf_picp']}% when censored",
            ],
        ),
        (
            "Trade-offs",
            ORANGE,
            [
                f"MSE: lower RMSE in **{facts['mse_rmse_wins']}/12**",
                f"Tuned boosting: PICP {facts['boost_picp_min']}%\u2013{facts['boost_picp_max']}%, "
                f"crossing up to {facts['boost_cross_max']}%",
            ],
        ),
        (
            "Recommendations",
            NAVY,
            [
                "Judge PICP + MPIW + each tail together",
                "Always apply post-hoc sorting",
                "Future: CQR & censored quantile models",
            ],
        ),
    ]

    for i, (header, accent, bullets) in enumerate(panels):
        x = MARGIN_X + i * (col_w + gap)
        add_card(slide, x, cards_top, col_w, cards_h)
        add_rect(slide, x + Inches(0.18), cards_top, col_w - Inches(0.36), Inches(0.08), accent)
        add_card_header(slide, header, x + Inches(0.24), cards_top + Inches(0.26), col_w - Inches(0.48), size=21)
        tf = add_textbox(
            slide,
            x + Inches(0.24),
            cards_top + Inches(0.96),
            col_w - Inches(0.48),
            cards_h - Inches(1.16),
            MSO_ANCHOR.TOP,
            "Body",
        )
        add_bullets(tf, bullets, size=17.5, space_after=16, line_spacing=1.18)

    add_footer(slide, f"7 / {MAIN_SLIDES}")
    set_notes(
        slide,
        main_notes_header(7),
        f"""
        So, to answer our question. Quantile regression clearly wins when the goal is the tails,
        uncertainty or robustness: it reduced tail pinball loss in all 12 cases, the median absorbed noisy
        labels better than the mean, and Quantile Regression Forests gave coherent intervals, even under
        censoring. MSE remains the right choice if the only goal is RMSE, where it won
        {facts['mse_rmse_wins']} of 12 cases. Our recommendations: always judge intervals by coverage, width
        and each tail together; always sort the quantiles after prediction; and, as future work, use
        conformalized quantile regression to recalibrate boosting intervals, and censoring-aware quantile
        models for capped targets. Thank you.
        """,
    )


def slide_a1_backup(prs: Presentation, facts: dict[str, str]) -> None:
    """Backup A1: Crossing before/after sorting + StandardScaler ablation."""
    slide = new_slide(prs)
    add_title(slide, "Backup A1 \u2014 Quantile Crossing & StandardScaler Ablation", size=26)

    top = Inches(1.28)
    row_h = Inches(5.45)
    img_card_w = Inches(7.55)
    add_card(slide, MARGIN_X, top, img_card_w, row_h)
    add_picture_fit(
        slide,
        FIGURES_DIR / "crossing_before_after_sorting.png",
        MARGIN_X + Inches(0.1),
        top + Inches(0.12),
        img_card_w - Inches(0.2),
        row_h - Inches(0.24),
    )

    rx = MARGIN_X + img_card_w + Inches(0.26)
    rw = SLIDE_W - MARGIN_X - rx
    add_card(slide, rx, top, rw, row_h)
    add_card_header(slide, "Key Diagnostics", rx + Inches(0.22), top + Inches(0.18), rw - Inches(0.44))
    tf = add_textbox(
        slide,
        rx + Inches(0.22),
        top + Inches(0.84),
        rw - Inches(0.44),
        row_h - Inches(1.0),
        MSO_ANCHOR.MIDDLE,
        "Body",
    )
    add_bullets(tf, [
        f"Raw crossing: boosting {facts['boost_cross_small_min']}%\u2013{facts['boost_cross_small_max']}% "
        f"(*Concrete*, *Energy*), {facts['boost_cross_cal_min']}%\u2013{facts['boost_cross_cal_max']}% "
        f"(*California*); `QRF` {facts['qrf_cross_max']}%",
        f"Sorting: PICP +{facts['boost_sort_picp_delta_min']} to +{facts['boost_sort_picp_delta_max']} pp",
        "`HistGBR` **strictly invariant** to `StandardScaler` on *Energy* & *California* (\u0394 = 0, identical predictions)",
        f"All 9 tree models: |\u0394 RMSE| \u2264 {facts['scaler_max_abs_delta_rmse']}, "
        f"|\u0394 mean Pinball| \u2264 {facts['scaler_max_abs_delta_pinball']}, "
        f"|\u0394 PICP| \u2264 {facts['scaler_max_abs_delta_picp']} pp",
        "Scaler kept for `Linear` consistency",
    ], size=15.5, space_after=13, line_spacing=1.14)

    add_footer(slide, "Backup A1")
    set_notes(
        slide,
        "BACKUP A1 \u2014 Q&A only (not part of the 5:00 talk)",
        f"""
        On quantile crossing: QRF extracts every quantile from one shared weighted leaf distribution, so
        crossing is structurally impossible ({facts['qrf_cross_max']}%). Boosting fits three independent
        models, so crossing reaches {facts['boost_cross_small_min']}% to {facts['boost_cross_small_max']}%
        on the smaller datasets. Post-hoc sorting removes all crossings and raises PICP by
        +{facts['boost_sort_picp_delta_min']} to +{facts['boost_sort_picp_delta_max']} pp, but boosting still
        under-covers (for example, HistGBR reaches only {facts['energy_hgb_sorted_picp']}% on Energy after
        sorting). On StandardScaler: tree splits are scale-invariant; HistGBR is strictly identical on
        Energy and California, and tiny GBR/QRF differences reflect floating-point tie-breaks.
        """,
    )


def slide_a2_backup(prs: Presentation, facts: dict[str, str]) -> None:
    """Backup A2: Concrete duplicate audit + Q&A talking points."""
    slide = new_slide(prs)
    add_title(slide, "Backup A2 \u2014 Concrete Duplicate Audit & Q&A Talking Points", size=26)

    top = Inches(1.28)
    row_h = Inches(5.45)
    gap = Inches(0.28)
    col_w = (CONTENT_W - gap) / 2

    # Left card: duplicate audit
    add_card(slide, MARGIN_X, top, col_w, row_h)
    add_card_header(slide, "Duplicate audit", MARGIN_X + Inches(0.26), top + Inches(0.2), col_w - Inches(0.52))
    tf = add_textbox(
        slide,
        MARGIN_X + Inches(0.26),
        top + Inches(0.88),
        col_w - Inches(0.52),
        row_h - Inches(1.06),
        MSO_ANCHOR.MIDDLE,
        "Body",
    )
    add_bullets(tf, [
        f"{facts['dup_excess']} excess duplicates ({facts['dup_groups']} groups); {facts['dup_split_groups']} "
        f"split groups \u2192 **{facts['dup_leaked_test_rows']} test rows** ({facts['dup_leaked_test_pct']}%)",
        f"Excluding them: |\u0394 q\u0302_{{0.5}} RMSE| \u2264 {facts['dup_max_abs_delta_q50_rmse']} MPa, "
        f"|\u0394 PICP| \u2264 {facts['dup_max_abs_delta_picp']} pp \u2192 ranking unchanged",
        f"Test rows `106`/`109` (**{facts['conflict_y_high']} MPa**) share all features with train row "
        f"`114` (**{facts['conflict_y_low']} MPa**)",
        f"`HistGBR`: mean **{facts['conflict_hgb_mse_pred']} MPa** ({facts['conflict_hgb_mse_err']}) vs. "
        f"median **{facts['conflict_hgb_q50_pred']} MPa** ({facts['conflict_hgb_q50_err']})",
    ], size=16, space_after=14, line_spacing=1.16)

    # Right card: Q&A talking points
    rx = MARGIN_X + col_w + gap
    add_card(slide, rx, top, col_w, row_h)
    add_card_header(slide, "Q&A talking points", rx + Inches(0.26), top + Inches(0.2), col_w - Inches(0.52))
    tf = add_textbox(
        slide,
        rx + Inches(0.26),
        top + Inches(0.88),
        col_w - Inches(0.52),
        row_h - Inches(1.06),
        MSO_ANCHOR.MIDDLE,
        "Body",
    )
    add_bullets(tf, [
        "**Calibration**: PICP alone hides tail asymmetry \u2192 check each tail vs. 10%.",
        "**Interval width**: MPIW is in native units; only read it together with PICP.",
        "**Cross-validation**: `KFold(5, shuffle, random_state=42)`, training set only, native loss.",
        "**Data leakage**: scaler fitted inside `Pipeline`; fixed persisted split; duplicate audit.",
        f"**Censoring**: {facts['cal_censored_n']} capped test samples; models are not censoring-aware \u2192 censored QR.",
    ], size=15.5, space_after=13, line_spacing=1.15)

    add_footer(slide, "Backup A2")
    set_notes(
        slide,
        "BACKUP A2 \u2014 Q&A only (not part of the 5:00 talk)",
        f"""
        Duplicate audit: Concrete has {facts['dup_excess']} excess exact duplicates across {facts['dup_groups']}
        groups, with only {facts['dup_leaked_test_rows']} test rows ({facts['dup_leaked_test_pct']}%)
        sharing features with the training set. Dropping them changes q50 RMSE by at most
        {facts['dup_max_abs_delta_q50_rmse']} MPa and leaves model rankings intact. Test rows 106 and 109
        ({facts['conflict_y_high']} MPa) conflict with train row 114 ({facts['conflict_y_low']} MPa):
        HistGBR's mean drops to {facts['conflict_hgb_mse_pred']} MPa while its median stays at
        {facts['conflict_hgb_q50_pred']} MPa. Quick Q&A cues: check each tail separately against 10%, read
        MPIW only with PICP in native units, tuning used 5-fold KFold on train with native loss, leakage
        is prevented via Pipeline and fixed splits, and standard models ignore the 5.0 cap in California.
        """,
    )


# --- Build & verify ---------------------------------------------------------
def build_presentation(output_path: Path = OUTPUT_PATH) -> tuple[Path, dict[str, str]]:
    """Create the loss asset, build the 9-slide deck, and save it."""
    make_loss_figure(LOSS_FIG_PATH)
    facts = load_facts()

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    slide_1_title(prs)
    slide_2_motivation(prs)
    slide_3_datasets_protocol(prs, facts)
    slide_4_point_vs_tails(prs, facts)
    slide_5_intervals(prs, facts)
    slide_6_censoring_crossing(prs, facts)
    slide_7_conclusion(prs, facts)
    slide_a1_backup(prs, facts)
    slide_a2_backup(prs, facts)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(output_path)
    return output_path, facts


def _estimate_text_height_in(tf, width_in: float) -> float:
    """Rough heuristic estimate of rendered text height in inches."""
    usable_w = max(width_in - 0.16, 0.2)
    total_h = 0.08
    for para in tf.paragraphs:
        text = "".join(r.text for r in para.runs)
        if not text:
            continue
        pt = max((r.font.size.pt for r in para.runs if r.font.size is not None), default=BODY_PT)
        line_sp = float(para.line_spacing) if isinstance(para.line_spacing, (int, float)) else 1.15
        pPr = para._p.find(qn("a:pPr"))
        indent_in = 0.28 if (pPr is not None and pPr.find(qn("a:buChar")) is not None) else 0.0
        eff_w = max(usable_w - indent_in, 0.2)
        lines = 0
        for seg in text.split("\n"):
            lines += max(1, math.ceil((len(seg) * pt * 0.50 / 72.0) / eff_w))
        space_after = para.space_after.pt if para.space_after is not None else 0.0
        total_h += lines * pt * line_sp / 72.0 + space_after / 72.0
    return total_h


def verify_presentation(path: Path = OUTPUT_PATH) -> None:
    """Run structural, typography, timing, decimal-format, and text-fit checks."""
    prs = Presentation(path)
    assert len(prs.slides) == TOTAL_SLIDES, f"Expected {TOTAL_SLIDES} slides, got {len(prs.slides)}"
    assert abs(prs.slide_width / prs.slide_height - 16 / 9) < 0.01, "Slide format is not 16:9"

    expected_pics = [0, 1, 1, 1, 1, 1, 0, 1, 0]
    decimal_comma_re = re.compile(r"\d,\d(?!\d{2})")
    header_re = re.compile(r"^TARGET (\d+):(\d{2}) \| CUMULATIVE (\d+):(\d{2}) \| Slide (\d+) of (\d+)$")

    cum_check = 0
    for idx, slide in enumerate(prs.slides, start=1):
        is_main = idx <= MAIN_SLIDES
        pics = [sh for sh in slide.shapes if sh.shape_type == 13]
        assert len(pics) == expected_pics[idx - 1], (
            f"Slide {idx}: expected {expected_pics[idx - 1]} images, got {len(pics)}"
        )
        for pic in pics:
            src_w, src_h = pic.image.size
            drift = abs((pic.width / pic.height) / (src_w / src_h) - 1)
            assert drift < 0.005, f"Slide {idx}: image aspect ratio distorted ({drift:.3%})"

        # Bounds, fonts, bullets, decimal commas, text-fit heuristic
        max_bullets = 0
        for sh in slide.shapes:
            assert sh.left >= -1000 and sh.top >= -1000, f"Slide {idx}: shape '{sh.name}' outside top/left"
            assert sh.left + sh.width <= prs.slide_width + 2000, f"Slide {idx}: shape '{sh.name}' overflows right"
            assert sh.top + sh.height <= prs.slide_height + 2000, f"Slide {idx}: shape '{sh.name}' overflows bottom"

            if not sh.has_text_frame:
                continue
            tf = sh.text_frame
            full_text = "\n".join(p.text for p in tf.paragraphs)
            m_comma = decimal_comma_re.search(full_text)
            assert m_comma is None, f"Slide {idx}: found decimal comma near {m_comma.group(0)!r} in {full_text!r}"

            if sh.name not in ("Footer", "Caption"):
                min_pt = MIN_MAIN_BODY_PT if is_main else MIN_BACKUP_BODY_PT
                for para in tf.paragraphs:
                    for run in para.runs:
                        assert run.font.size is not None and run.font.size.pt >= min_pt, (
                            f"Slide {idx}: shape '{sh.name}' font {run.font.size} below {min_pt} pt"
                        )

            box_bullets = 0
            for para in tf.paragraphs:
                pPr = para._p.find(qn("a:pPr"))
                if pPr is not None and pPr.find(qn("a:buChar")) is not None:
                    box_bullets += 1
            if is_main:
                assert box_bullets <= 4, f"Slide {idx}: {box_bullets} bullets in '{sh.name}' (max 4)"
            max_bullets = max(max_bullets, box_bullets)

            if sh.name in ("Body",):
                est_h = _estimate_text_height_in(tf, sh.width / 914400.0)
                box_h = sh.height / 914400.0
                if est_h > box_h * 1.05:
                    print(
                        f"WARNING Slide {idx} '{sh.name}': estimated text height {est_h:.2f} in > box {box_h:.2f} in"
                    )

        # Notes checks
        notes = slide.notes_slide.notes_text_frame.text.strip()
        assert notes, f"Slide {idx}: speaker notes are empty"
        assert decimal_comma_re.search(notes) is None, f"Slide {idx}: decimal comma in speaker notes"
        parts = notes.split("\n\n", 1)
        assert len(parts) == 2 and parts[1].strip(), f"Slide {idx}: notes missing header/body split"
        hdr, body = parts[0].strip(), parts[1].strip()
        words = len(body.split())

        if is_main:
            mh = header_re.match(hdr)
            assert mh, f"Slide {idx}: unexpected notes header {hdr!r}"
            t_sec = int(mh.group(1)) * 60 + int(mh.group(2))
            c_sec = int(mh.group(3)) * 60 + int(mh.group(4))
            assert t_sec == TIMINGS[idx - 1], f"Slide {idx}: header target {t_sec}s != {TIMINGS[idx - 1]}s"
            cum_check += t_sec
            assert c_sec == cum_check, f"Slide {idx}: header cumulative {c_sec}s != {cum_check}s"
            assert int(mh.group(5)) == idx and int(mh.group(6)) == MAIN_SLIDES
            lo, hi = 2.0 * t_sec, 2.5 * t_sec
            assert lo <= words <= hi, (
                f"Slide {idx}: notes body has {words} words, expected [{lo:.0f}, {hi:.0f}] for {t_sec}s"
            )
            tag = f"target={fmt_mmss(t_sec)} cum={fmt_mmss(c_sec)}"
        else:
            tag = "backup (Q&A)"

        print(f"Slide {idx:2d}: images={len(pics)}, max_bullets={max_bullets}, notes={words:3d} words, {tag}")

    assert fmt_mmss(cum_check) == "5:00", f"Expected final cumulative 5:00, got {fmt_mmss(cum_check)}"


def main() -> None:
    """Build the presentation and run verification."""
    path, _ = build_presentation()
    print(f"Saved asset: {LOSS_FIG_PATH}")
    print(f"Saved presentation: {path}")
    verify_presentation(path)
    print("Presentation verification passed.")


if __name__ == "__main__":
    main()
