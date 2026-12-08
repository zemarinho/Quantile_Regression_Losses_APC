"""Generate the 5-slide intermediate presentation (16:9) with python-pptx.

All quantitative statements are read from ``results/metrics/*.csv`` so the slides
always match the saved baseline results. Run from the project root:

    python -m src.generate_presentation
"""

from __future__ import annotations

import re
from pathlib import Path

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
OUTPUT_PATH = ROOT_DIR / "report" / "intermediate_presentation.pptx"

# --- Visual identity --------------------------------------------------------
NAVY = RGBColor(0x1B, 0x36, 0x5D)
ORANGE = RGBColor(0xD9, 0x5F, 0x02)
BACKGROUND = RGBColor(0xF7, 0xF8, 0xFA)
CARD_FILL = RGBColor(0xFF, 0xFF, 0xFF)
CARD_BORDER = RGBColor(0xDD, 0xE1, 0xE7)
FORMULA_FILL = RGBColor(0xFD, 0xF1, 0xE8)
TEXT_COLOR = RGBColor(0x2B, 0x2B, 0x2B)
MUTED = RGBColor(0x6B, 0x72, 0x80)
SUBTITLE_COLOR = RGBColor(0xDC, 0xE3, 0xEE)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT = "Calibri"
CODE_FONT = "Consolas"
BODY_PT = 17
MIN_BODY_PT = 16
TOTAL_SLIDES = 5

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
MARGIN_X = Inches(0.6)
CONTENT_W = SLIDE_W - 2 * MARGIN_X

FOOTER_TEXT = "Quantile Regression Losses vs. MSE  |  Intermediate Progress  |  Machine Learning 2026/27"

# Inline markup: **bold**, *italic*, `code`, _{subscript}, ^{superscript}
_TOKEN_RE = re.compile(r"(\*\*.+?\*\*|\*.+?\*|`.+?`|_\{.+?\}|\^\{.+?\})")


# --- Low-level helpers --------------------------------------------------------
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
            run_color = bold_color or color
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
    indent = Inches(0.28)
    pPr.set("marL", str(int(Inches(0.05) + indent * (level + 1))))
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


def add_bullets(tf, items, size: float = BODY_PT, space_after: float = 8) -> None:
    """Fill a text frame with bullet items: str or (str, level) tuples."""
    first = True
    for item in items:
        text, level = (item, 0) if isinstance(item, str) else item
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.line_spacing = 1.08
        p.space_after = Pt(space_after if level == 0 else 3)
        if level > 0:
            p.space_before = Pt(0)
        set_bullet(p, level)
        add_rich_text(p, text, size=size)


def add_card(slide, left, top, width, height, fill: RGBColor = CARD_FILL, border: RGBColor = CARD_BORDER):
    """Add a softly rounded card used as a background panel."""
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    shape.adjustments[0] = 0.04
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


def add_picture_fit(slide, path: Path, left, top, max_w, max_h, valign: str = "center"):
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
    if valign == "top":
        y = int(top)
    else:
        y = int(top + (max_h - height) / 2)
    pic = slide.shapes.add_picture(str(path), Emu(x), Emu(y), width=Emu(width), height=Emu(height))
    pic.line.color.rgb = CARD_BORDER
    pic.line.width = Pt(0.75)
    return pic


def add_footer(slide, number: int, dark: bool = False) -> None:
    """Add a discreet footer with the deck name and slide counter."""
    color = MUTED
    tf = add_textbox(slide, MARGIN_X, Inches(7.02), Inches(10), Inches(0.35), MSO_ANCHOR.MIDDLE, "Footer")
    add_rich_text(tf.paragraphs[0], FOOTER_TEXT, size=11, color=color, bold_color=None)
    tf = add_textbox(slide, SLIDE_W - MARGIN_X - Inches(1.2), Inches(7.02), Inches(1.2), Inches(0.35),
                     MSO_ANCHOR.MIDDLE, "Footer")
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    add_rich_text(p, f"{number} / {TOTAL_SLIDES}", size=11, color=ORANGE if not dark else WHITE, bold=True,
                  bold_color=None)


def new_slide(prs: Presentation):
    """Create a blank slide with the light academic background."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = BACKGROUND
    return slide


def add_title(slide, title: str) -> None:
    """Add the navy slide title with an orange accent bar underneath."""
    tf = add_textbox(slide, MARGIN_X, Inches(0.35), CONTENT_W, Inches(0.75), MSO_ANCHOR.MIDDLE, "Title")
    add_rich_text(tf.paragraphs[0], title, size=30, color=NAVY, bold=True)
    add_rect(slide, MARGIN_X + Inches(0.08), Inches(1.12), Inches(1.3), Inches(0.06), ORANGE)


def add_card_header(slide, text: str, left, top, width) -> None:
    """Add a bold section header used inside cards."""
    tf = add_textbox(slide, left, top, width, Inches(0.5), MSO_ANCHOR.MIDDLE, "CardHeader")
    add_rich_text(tf.paragraphs[0], text, size=21, color=NAVY, bold=True)
    add_rect(slide, left + Inches(0.08), top + Inches(0.5), Inches(0.6), Inches(0.045), ORANGE)


def set_notes(slide, notes: str) -> None:
    """Store the spoken script in the slide's speaker notes."""
    slide.notes_slide.notes_text_frame.text = " ".join(notes.split())


# --- Data used in the slides ---------------------------------------------------
def load_facts() -> dict:
    """Read every number shown in the slides from the saved result files."""
    metrics = pd.read_csv(METRICS_DIR / "baseline_metrics.csv").set_index("dataset_key")
    summary = pd.read_csv(METRICS_DIR / "dataset_summary.csv").set_index("dataset_key")
    preds = pd.read_csv(METRICS_DIR / "baseline_predictions.csv")

    if not (metrics["mse_rmse"] < metrics["q50_rmse"]).all() or not (metrics["mse_mae"] < metrics["q50_mae"]).all():
        raise ValueError("Slide 3 claims MSE beats tau=0.5 on RMSE and MAE everywhere; results disagree.")

    _, y_cal = load_dataset("california")
    cap_pct = 100.0 * float((y_cal >= 5.0).mean())

    cal = preds[preds["dataset_key"] == "california"].copy()
    cal["quintile"] = pd.qcut(cal["y_true"], 5, labels=False)
    cal_width = cal.groupby("quintile")["interval_width"].mean()
    cal_capped = cal[cal["y_true"] >= 5.0]

    con = preds[preds["dataset_key"] == "concrete"].copy()
    con["quintile"] = pd.qcut(con["y_true"], 5, labels=False)
    con_top = con[con["quintile"] == 4]
    con_bottom = con[con["quintile"] == 0]

    return {
        "m": metrics,
        "s": summary,
        "cap_pct": cap_pct,
        "cal_width_low": float(cal_width.iloc[0]),
        "cal_width_high": float(cal_width.iloc[-1]),
        "cal_capped_cov": 100.0 * float(cal_capped["is_covered"].mean()),
        "cal_capped_n": int(len(cal_capped)),
        "con_top_cov": 100.0 * float(con_top["is_covered"].mean()),
        "con_top_above": 100.0 * float((con_top["y_true"] > con_top["y_pred_q90"]).mean()),
        "con_bottom_cov": 100.0 * float(con_bottom["is_covered"].mean()),
        "cross_min": float(metrics["crossing_rate_pct"].min()),
        "cross_max": float(metrics["crossing_rate_pct"].max()),
    }


# --- Slides ----------------------------------------------------------------------
def slide_1_title(prs: Presentation) -> None:
    """Title slide with motivation/objective and formulation/protocol columns."""
    slide = new_slide(prs)
    add_rect(slide, 0, 0, SLIDE_W, Inches(2.25), NAVY)
    add_rect(slide, 0, Inches(2.25), SLIDE_W, Inches(0.07), ORANGE)

    tf = add_textbox(slide, MARGIN_X, Inches(0.45), CONTENT_W, Inches(0.95), MSO_ANCHOR.MIDDLE, "Title")
    add_rich_text(tf.paragraphs[0], "Quantile Regression Losses vs. Mean Squared Error", size=36,
                  color=WHITE, bold=True, bold_color=None)
    tf = add_textbox(slide, MARGIN_X, Inches(1.38), CONTENT_W, Inches(0.55), MSO_ANCHOR.MIDDLE, "Subtitle")
    add_rich_text(tf.paragraphs[0], "Intermediate Progress Presentation \u2014 Machine Learning (2026/27)",
                  size=20, color=SUBTITLE_COLOR)

    tf = add_textbox(slide, MARGIN_X, Inches(2.42), CONTENT_W, Inches(0.5), MSO_ANCHOR.MIDDLE, "Team")
    add_rich_text(
        tf.paragraphs[0],
        "**Ant\u00f3nio Fernandes** (202305582)   \u00b7   **Jos\u00e9 Marinho** (202304867)   \u00b7   "
        "**Santiago Marques** (202304598)",
        size=17,
        color=MUTED,
    )

    card_top, card_h = Inches(3.0), Inches(3.9)
    col_w = (CONTENT_W - Inches(0.3)) / 2
    left_x = MARGIN_X
    right_x = MARGIN_X + col_w + Inches(0.3)
    inner = Inches(0.25)

    # Left column: motivation & objective
    add_card(slide, left_x, card_top, col_w, card_h)
    add_card_header(slide, "Motivation & Objective", left_x + inner, card_top + Inches(0.15), col_w - 2 * inner)
    tf = add_textbox(slide, left_x + inner, card_top + Inches(0.85), col_w - 2 * inner, card_h - Inches(1.0),
                     name="Body")
    add_bullets(tf, [
        "**MSE** estimates only the conditional *mean* \u2014 sensitive to outliers and blind to "
        "heteroscedasticity.",
        "**Goal:** evaluate Pinball-Loss quantiles \u03c4 \u2208 {0.1, 0.5, 0.9}.",
        "**Robust point prediction** with the median (\u03c4 = 0.5) and **80% prediction intervals** "
        "[q\u0302_{0.1}, q\u0302_{0.9}].",
    ], space_after=12)

    # Right column: formulation & protocol
    add_card(slide, right_x, card_top, col_w, card_h)
    add_card_header(slide, "Formulation & Protocol", right_x + inner, card_top + Inches(0.15), col_w - 2 * inner)
    formula_top = card_top + Inches(0.8)
    add_card(slide, right_x + inner, formula_top, col_w - 2 * inner, Inches(0.66), fill=FORMULA_FILL,
             border=RGBColor(0xF3, 0xC9, 0xA8))
    tf = add_textbox(slide, right_x + inner, formula_top, col_w - 2 * inner, Inches(0.66), MSO_ANCHOR.MIDDLE,
                     "Formula")
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    add_rich_text(p, "L_{\u03c4}(y, \u0177) = max( \u03c4(y \u2212 \u0177),  (\u03c4 \u2212 1)(y \u2212 \u0177) )",
                  size=21, color=NAVY)
    tf = add_textbox(slide, right_x + inner, formula_top + Inches(0.78), col_w - 2 * inner, Inches(2.2),
                     name="Body")
    add_bullets(tf, [
        "Constant `GradientBoostingRegressor` architecture \u2014 only the loss changes.",
        "3 tabular datasets \u00b7 80/20 split \u00b7 leakage-free `StandardScaler`.",
        "Metrics: RMSE/MAE \u00b7 Pinball \u00b7 80% PICP \u00b7 MPIW.",
    ], space_after=6)

    add_footer(slide, 1)
    set_notes(slide, """
        Good afternoon. Our project compares quantile regression losses with the standard mean squared error.
        The motivation is simple: a model trained with MSE estimates only the conditional mean. That single
        number is sensitive to outliers and tells us nothing about how the uncertainty changes from one input
        to another, which is what we call heteroscedasticity. Quantile regression instead minimises the pinball
        loss shown on the right. Because it penalises under- and over-prediction asymmetrically, minimising it
        for a given tau gives the tau-th conditional quantile. We train three quantile models, for tau 0.1, 0.5
        and 0.9: the median gives a robust point prediction, and the 10th and 90th percentiles form an 80 percent
        prediction interval. To keep the comparison fair, the Gradient Boosting architecture is identical for
        all four models; only the loss function changes. We use three tabular datasets, an 80/20 split, scaling
        fitted only on the training data, and we evaluate point accuracy, pinball loss, coverage and interval width.
    """)


def slide_2_datasets(prs: Presentation, facts: dict) -> None:
    """Datasets and leakage-free pipeline."""
    s = facts["s"]
    slide = new_slide(prs)
    add_title(slide, "Progress So Far: Datasets & Experimental Pipeline")

    top, height = Inches(1.45), Inches(5.4)
    img_w = Inches(7.75)
    pad, caption_h = Inches(0.15), Inches(0.5)
    with Image.open(FIGURES_DIR / "target_distributions.png") as img:
        fig_ratio = img.size[0] / img.size[1]
    card_h = int((img_w - 2 * pad) / fig_ratio + 2 * pad + caption_h)
    card_top = int(top + (height - card_h) / 2)
    add_card(slide, MARGIN_X, card_top, img_w, card_h)
    pic = add_picture_fit(slide, FIGURES_DIR / "target_distributions.png", MARGIN_X + pad, card_top + pad,
                          img_w - 2 * pad, card_h - 2 * pad - caption_h, valign="top")
    tf = add_textbox(slide, MARGIN_X + pad, pic.top + pic.height + Inches(0.08), img_w - 2 * pad,
                     Inches(0.4), name="Caption")
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    add_rich_text(p, "Target distributions (histogram + KDE) with mean, median and the California cap.",
                  size=13, color=MUTED, bold_color=None)

    text_x = MARGIN_X + img_w + Inches(0.25)
    text_w = SLIDE_W - MARGIN_X - text_x
    tf = add_textbox(slide, text_x, top + Inches(0.05), text_w, height, name="Body")
    add_bullets(tf, [
        "**Modular pipeline implemented:** automated loading, 80/20 split (`random_state=42`), "
        "`StandardScaler` fit inside a `Pipeline` \u2192 zero data leakage.",
        "**Three distinct regimes:**",
        (f"*Concrete Strength* (n = {int(s.loc['concrete', 'n_samples']):,}): continuous, near-symmetric (MPa).", 1),
        (f"*Energy Efficiency* (n = {int(s.loc['energy', 'n_samples']):,}): small, bimodal heating load "
         "(kWh/m^{2}).", 1),
        (f"*California Housing* (n = {int(s.loc['california', 'n_samples']):,}): right-skewed, capped at `5.0` "
         f"({facts['cap_pct']:.1f}% of samples).", 1),
        "**Theory complete:** loss derivations and the Koenker & Bassett (1978) foundation documented.",
    ], size=MIN_BODY_PT, space_after=10)

    add_footer(slide, 2)
    set_notes(slide, f"""
        So far, we have built the complete experimental pipeline. It is modular: automated data loading, a fixed
        80/20 split with random state 42, and a StandardScaler placed inside a scikit-learn Pipeline, so the
        scaler only ever sees training data and there is no leakage into the test set. The three datasets were
        chosen to cover different regimes, and the figure shows their targets. Concrete strength, with about a
        thousand samples, is continuous and close to symmetric. Energy efficiency is our smallest dataset, and
        its heating load is clearly bimodal: there are two clusters of buildings. California Housing is much
        larger and right-skewed, and its target is artificially capped at 5, which affects
        {facts['cap_pct']:.1f} percent of the observations. That cap will matter for the upper quantile. On the
        theory side, the derivations showing that MSE leads to the conditional mean and pinball loss to the
        conditional quantile are written up, based on Koenker and Bassett, 1978.
    """)


def slide_3_baseline(prs: Presentation, facts: dict) -> None:
    """Baseline point-accuracy and interval metrics."""
    m = facts["m"]
    slide = new_slide(prs)
    add_title(slide, "Progress So Far: Baseline Results (Untuned)")

    top, img_h = Inches(1.45), Inches(2.6)
    col_w = (CONTENT_W - Inches(0.25)) / 2
    for i, name in enumerate(["point_errors_comparison.png", "picp_mpiw_comparison.png"]):
        x = MARGIN_X + i * (col_w + Inches(0.25))
        add_card(slide, x, top, col_w, img_h)
        add_picture_fit(slide, FIGURES_DIR / name, x + Inches(0.1), top + Inches(0.1), col_w - Inches(0.2),
                        img_h - Inches(0.2))

    con, ene, cal = m.loc["concrete"], m.loc["energy"], m.loc["california"]
    tf = add_textbox(slide, MARGIN_X, top + img_h + Inches(0.3), CONTENT_W, Inches(2.6), name="Body")
    add_bullets(tf, [
        f"**Point accuracy (MSE vs. \u03c4 = 0.5):** untuned MSE is slightly better on both RMSE and MAE in all "
        f"3 datasets (e.g., Concrete RMSE {con['mse_rmse']:.2f} vs. {con['q50_rmse']:.2f} MPa) \u2014 likely "
        "slower convergence of the quantile loss with default settings (100 trees).",
        f"**Interval calibration (target PICP = 80%):** *Energy* ({ene['picp_80_pct']:.1f}%) and *California* "
        f"({cal['picp_80_pct']:.1f}%) are close out-of-the-box; *Concrete* under-covers "
        f"({con['picp_80_pct']:.1f}%) \u2192 overconfident intervals.",
        f"**Sharpness (MPIW):** {con['mpiw_80']:.2f} MPa \u00b7 {ene['mpiw_80']:.2f} kWh/m^{{2}} \u00b7 "
        f"{cal['mpiw_80']:.2f} ($100k) \u2014 native units, not comparable across datasets.",
    ], size=BODY_PT, space_after=10)

    add_footer(slide, 3)
    set_notes(slide, f"""
        These are baseline results, with default hyperparameters and no tuning yet. On the left, point accuracy.
        The MSE model is slightly better than the median model on both RMSE and MAE in all three datasets, for
        example {con['mse_rmse']:.2f} versus {con['q50_rmse']:.2f} MPa of RMSE on Concrete. Our working hypothesis
        is that, with only 100 trees and the default learning rate, the quantile loss converges more slowly,
        because its gradient only carries the sign of the residual. This is a hypothesis that tuning will test.
        On the right, interval calibration, where the target coverage is 80 percent. Energy reaches
        {ene['picp_80_pct']:.1f} percent and California {cal['picp_80_pct']:.1f} percent, both close to the
        target. Concrete only reaches {con['picp_80_pct']:.1f} percent, so its intervals are too narrow, or
        overconfident. The widths are {con['mpiw_80']:.1f} MPa, {ene['mpiw_80']:.2f} kilowatt-hours per square
        metre and {cal['mpiw_80']:.2f} hundred-thousand dollars. They are in native units, so they cannot be
        compared directly across datasets.
    """)


def slide_4_intervals(prs: Presentation, facts: dict) -> None:
    """Prediction interval visualisations for California and Concrete."""
    m = facts["m"]
    slide = new_slide(prs)
    add_title(slide, "Progress So Far: 80% Prediction Intervals on Test Data")

    top, img_h = Inches(1.45), Inches(2.75)
    col_w = (CONTENT_W - Inches(0.25)) / 2
    for i, name in enumerate(["prediction_intervals_california.png", "prediction_intervals_concrete.png"]):
        x = MARGIN_X + i * (col_w + Inches(0.25))
        add_card(slide, x, top, col_w, img_h)
        add_picture_fit(slide, FIGURES_DIR / name, x + Inches(0.1), top + Inches(0.1), col_w - Inches(0.2),
                        img_h - Inches(0.2))

    tf = add_textbox(slide, MARGIN_X, top + img_h + Inches(0.35), CONTENT_W, Inches(2.3), name="Body")
    add_bullets(tf, [
        f"**Heteroscedasticity captured \u2014 California Housing:** mean interval width grows from "
        f"{facts['cal_width_low']:.2f} (cheapest 20% of test houses) to {facts['cal_width_high']:.2f} (most "
        f"expensive 20%); at the `5.0` cap only {facts['cal_capped_cov']:.0f}% of values are covered.",
        f"**Diagnostic value \u2014 Concrete Strength:** explains the {m.loc['concrete', 'picp_80_pct']:.1f}% PICP: "
        f"misses (red crosses) cluster at the extremes, especially high strengths (top-20% coverage "
        f"{facts['con_top_cov']:.0f}%, mostly above q\u0302_{{0.9}}).",
    ], size=BODY_PT, space_after=14)

    add_footer(slide, 4)
    set_notes(slide, f"""
        Here are the intervals for 60 random test points, sorted by their true value. The shaded band is the
        80 percent interval, the line is the predicted median, green dots are covered and red crosses are missed.
        On California Housing, the interval adapts to the input: across the whole test set, the average width
        grows from about {facts['cal_width_low']:.2f} for the cheapest fifth of houses to
        {facts['cal_width_high']:.2f} for the most expensive fifth. That is heteroscedasticity, something a single
        MSE prediction cannot show. However, at the cap of 5, only about {facts['cal_capped_cov']:.0f} percent of
        the capped houses are covered, because their true value is censored. On Concrete, the plot explains the
        low coverage. Misses cluster at both extremes, and especially at high strengths: in the top fifth of test
        samples only {facts['con_top_cov']:.0f} percent are covered, mostly because the 90th percentile is too low.
        Part of this pattern is expected when sorting by the true value, but it points to a clear upper-tail issue.
    """)


def slide_5_next_steps(prs: Presentation, facts: dict) -> None:
    """Remaining tasks until the final deadline as four numbered cards."""
    slide = new_slide(prs)
    add_title(slide, "Remaining Tasks Until Final Deadline")

    tasks = [
        ("Cross-Validated Hyperparameter Tuning (`KFold`)",
         "Tune `n_estimators`, `learning_rate`, `max_depth`, `min_samples_leaf`; select each model with its "
         "native loss (pinball vs. squared error) to fix *Concrete* under-coverage and \u03c4 = 0.5 convergence."),
        ("Quantile Crossing Analysis",
         f"Baseline: {facts['cross_min']:.1f}\u2013{facts['cross_max']:.1f}% of test samples cross "
         "(q\u0302_{0.1}\u00a0>\u00a0q\u0302_{0.5} or q\u0302_{0.5}\u00a0>\u00a0q\u0302_{0.9}). "
         "Compare metrics before vs. after post-hoc sorting."),
        ("Tail Calibration & Ablations",
         "Check 10% / 90% tail coverage, *California* censoring impact, scaling check (with vs. without "
         "`StandardScaler`), and review Meinshausen (2006)."),
        ("Final Synthesis & Report",
         "Cross-dataset comparison answering the research question: *when does quantile regression "
         "outperform MSE?*"),
    ]

    top = Inches(1.5)
    gap = Inches(0.25)
    card_w = (CONTENT_W - gap) / 2
    card_h = Inches(2.55)
    circle = Inches(0.55)
    for i, (title, body) in enumerate(tasks):
        row, col = divmod(i, 2)
        x = MARGIN_X + col * (card_w + gap)
        y = top + row * (card_h + gap)
        add_card(slide, x, y, card_w, card_h)

        num = slide.shapes.add_shape(MSO_SHAPE.OVAL, x + Inches(0.22), y + Inches(0.22), circle, circle)
        num.fill.solid()
        num.fill.fore_color.rgb = ORANGE
        num.line.fill.background()
        num.shadow.inherit = False
        ntf = num.text_frame
        ntf.margin_left = ntf.margin_right = ntf.margin_top = ntf.margin_bottom = 0
        ntf.vertical_anchor = MSO_ANCHOR.MIDDLE
        np_ = ntf.paragraphs[0]
        np_.alignment = PP_ALIGN.CENTER
        add_rich_text(np_, str(i + 1), size=20, color=WHITE, bold=True, bold_color=None)

        tf = add_textbox(slide, x + Inches(0.9), y + Inches(0.18), card_w - Inches(1.1), Inches(0.65),
                         MSO_ANCHOR.MIDDLE, "CardHeader")
        add_rich_text(tf.paragraphs[0], title, size=19, color=NAVY, bold=True)
        tf = add_textbox(slide, x + Inches(0.25), y + Inches(0.95), card_w - Inches(0.5), card_h - Inches(1.1),
                         name="Body")
        p = tf.paragraphs[0]
        p.line_spacing = 1.08
        add_rich_text(p, body, size=MIN_BODY_PT)

    add_footer(slide, 5)
    set_notes(slide, f"""
        Until the final deadline we have four main tasks. First, cross-validated hyperparameter tuning with
        KFold, using only the training set. We will tune the number of trees, the learning rate, the depth and
        the minimum leaf size, and each model is selected with its own loss: pinball loss for the quantile
        models and squared error for the MSE model. We expect this to fix the Concrete under-coverage and to
        show whether the median model catches up. Second, quantile crossing. We already measure it before any
        sorting, and in the baseline it affects between {facts['cross_min']:.1f} and {facts['cross_max']:.1f}
        percent of the test samples; we will compare the metrics before and after post-hoc sorting. Third, the
        calibration of each tail separately, the effect of the California cap, a check with and without scaling,
        and Meinshausen's Quantile Regression Forests as related work. Finally, we will bring everything together
        to answer our research question: when does quantile regression actually beat MSE? Thank you.
    """)


def build_presentation(output_path: Path = OUTPUT_PATH) -> Path:
    """Build and save the full 5-slide deck."""
    facts = load_facts()
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    slide_1_title(prs)
    slide_2_datasets(prs, facts)
    slide_3_baseline(prs, facts)
    slide_4_intervals(prs, facts)
    slide_5_next_steps(prs, facts)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(output_path)
    return output_path


def verify_presentation(path: Path = OUTPUT_PATH) -> None:
    """Check slide count, images (incl. aspect ratio), notes, and body font sizes."""
    prs = Presentation(path)
    assert len(prs.slides) == TOTAL_SLIDES, f"Expected {TOTAL_SLIDES} slides, got {len(prs.slides)}"
    assert abs(prs.slide_width / prs.slide_height - 16 / 9) < 0.01, "Slide format is not 16:9"

    expected_pics = [0, 1, 2, 2, 0]
    for idx, slide in enumerate(prs.slides, start=1):
        pics = [sh for sh in slide.shapes if sh.shape_type == 13]
        assert len(pics) == expected_pics[idx - 1], f"Slide {idx}: expected {expected_pics[idx - 1]} images"
        for pic in pics:
            src_w, src_h = pic.image.size
            drift = abs((pic.width / pic.height) / (src_w / src_h) - 1)
            assert drift < 0.005, f"Slide {idx}: image aspect ratio distorted ({drift:.3%})"

        notes = slide.notes_slide.notes_text_frame.text.strip()
        words = len(notes.split())
        assert words >= 100, f"Slide {idx}: speaker notes too short ({words} words)"

        n_bullets = 0
        for shape in slide.shapes:
            if not shape.has_text_frame or shape.name != "Body":
                continue
            for para in shape.text_frame.paragraphs:
                if para._p.find(f"{qn('a:pPr')}/{qn('a:buChar')}") is not None and para.level == 0:
                    pPr = para._p.find(qn("a:pPr"))
                    if pPr.get("marL") == str(int(Inches(0.05) + Inches(0.28))):
                        n_bullets += 1
                for run in para.runs:
                    assert run.font.size is not None and run.font.size.pt >= MIN_BODY_PT, (
                        f"Slide {idx}: body font below {MIN_BODY_PT} pt"
                    )
        print(f"Slide {idx}: images={len(pics)}, top-level bullets={n_bullets}, notes={words} words")


def main() -> None:
    """Generate the deck and run structural checks."""
    path = build_presentation()
    print(f"Saved presentation: {path}")
    verify_presentation(path)
    print("Presentation verification passed.")


if __name__ == "__main__":
    main()
