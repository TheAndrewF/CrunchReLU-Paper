#!/usr/bin/env python3
"""Build the Preprints.org graphical abstract for the CrunchReLU manuscript.

The numbers are read from the canonical three-seed analysis report so the
graphical abstract cannot drift from the manuscript's reported values.

Run from anywhere:

    python paper/manuscript/make_graphical_abstract.py

Output: ``paper/manuscript/graphical_abstract.png``
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
REPORT = (
    HERE.parent
    / "results"
    / "20261228_131037_analysis_20m_3seed_canonical_final"
    / "report.json"
)
OUT_PNG = HERE / "graphical_abstract.png"

# Palette
INK = "#102A43"
BODY = "#344054"
MUTED = "#667085"
RULE = "#D0D9E3"
CARD_FILL = "#F8FAFC"
CARD_EDGE = "#DCE4EC"

C_GELU = "#7B8794"
C_RELU2 = "#2E9B5F"
C_V1 = "#D1495B"
C_V2 = "#168AAD"
C_V3 = "#5B5FC7"
C_CUDA = "#344054"


def mean_std(report: dict, key: str) -> tuple[float, float]:
    block = report["groups"][key]["final_val_loss"]
    return float(block["mean"]), float(block["std"])


def f_v1(x: np.ndarray, a: float = 0.5, b: float = 0.0) -> np.ndarray:
    return np.where(
        x > 1.0,
        x,
        np.where(x >= -1.0, (1.0 + a) * x - a * x**3, b * (x + 1.0) - 1.0),
    )


def f_v2(x: np.ndarray, a: float = 0.0, b: float = 0.0) -> np.ndarray:
    c3 = a / 4.0
    c2 = (1.0 - a) / 4.0
    c1 = 0.5 - a / 4.0
    c0 = (1.0 + a) / 4.0
    p = c3 * x**3 + c2 * x**2 + c1 * x + c0
    return np.where(x > 1.0, x, np.where(x >= -1.0, p, b * (x + 1.0)))


def f_v3(x: np.ndarray, a: float = 0.0, b: float = 0.0) -> np.ndarray:
    c3 = (1.0 + a) / 4.0
    c2 = 0.5 - a / 4.0
    c1 = 0.25 - a / 4.0
    c0 = a / 4.0
    p = c3 * x**3 + c2 * x**2 + c1 * x + c0
    return np.where(x > 1.0, x**2, np.where(x >= -1.0, p, b * (x + 1.0)))


def f_gelu(x: np.ndarray) -> np.ndarray:
    from math import erf

    e = np.vectorize(erf)(x / np.sqrt(2.0))
    return 0.5 * x * (1.0 + e)


def f_relu2(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0.0, x**2, 0.0)


def add_card(
    fig: plt.Figure,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    color: str,
) -> None:
    fig.add_artist(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.012",
            transform=fig.transFigure,
            facecolor=CARD_FILL,
            edgecolor=CARD_EDGE,
            linewidth=1.0,
            zorder=0,
        )
    )
    # Colored top accent
    fig.add_artist(
        plt.Line2D(
            [x + 0.016, x + w - 0.016],
            [y + h - 0.018, y + h - 0.018],
            transform=fig.transFigure,
            color=color,
            linewidth=2.6,
            solid_capstyle="round",
            zorder=2,
        )
    )
    fig.text(
        x + 0.016,
        y + h - 0.036,
        title,
        ha="left",
        va="top",
        fontsize=16.5,
        fontweight="bold",
        color=color,
        zorder=3,
    )
    fig.text(
        x + 0.016,
        y + h - 0.092,
        body,
        ha="left",
        va="top",
        fontsize=11.8,
        color=BODY,
        linespacing=1.32,
        zorder=3,
    )


def main() -> None:
    report = json.loads(REPORT.read_text(encoding="utf-8"))

    means = {
        key: mean_std(report, key)
        for key in ("gelu", "relu2", "crunchrelu", "crunchrelu_v2", "crunchrelu_v3")
    }
    v3_relu2 = report["paired_deltas_vs_relu2"]["crunchrelu_v3"]
    v3_delta = float(v3_relu2["mean"])
    try:
        from scipy.stats import t as student_t

        tcrit = float(student_t.ppf(0.975, int(v3_relu2["n_pairs"]) - 1))
    except Exception:  # pragma: no cover - scipy fallback for n = 3 pairs
        tcrit = 4.302652729911275
    v3_margin = tcrit * float(v3_relu2["std"]) / np.sqrt(int(v3_relu2["n_pairs"]))
    v3_lo, v3_hi = v3_delta - v3_margin, v3_delta + v3_margin

    v2_gelu = report["paired_deltas_vs_gelu"]["crunchrelu_v2"]
    v2_delta = float(v2_gelu["mean"])
    v2_margin = tcrit * float(v2_gelu["std"]) / np.sqrt(int(v2_gelu["n_pairs"]))
    v2_lo, v2_hi = v2_delta - v2_margin, v2_delta + v2_margin

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 12,
            "text.color": INK,
            "axes.labelcolor": BODY,
            "xtick.color": "#475467",
            "ytick.color": "#475467",
            "axes.unicode_minus": True,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )

    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor="white")

    # ------------------------------------------------------------------
    # Header
    # ------------------------------------------------------------------
    fig.text(
        0.035,
        0.965,
        "CrunchReLU: learnable piecewise-cubic activations",
        ha="left",
        va="top",
        fontsize=30,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.035,
        0.906,
        "Controlled small-scale pretraining  ·  6.88M-parameter GPT  ·  TinyStories  ·  20M tokens  ·  3 seeds  ·  matched parameter counts",
        ha="left",
        va="top",
        fontsize=13.8,
        color="#475467",
    )
    fig.add_artist(
        plt.Line2D(
            [0.035, 0.965],
            [0.878, 0.878],
            transform=fig.transFigure,
            color=RULE,
            linewidth=1.2,
        )
    )

    # ------------------------------------------------------------------
    # Panel A: activation shapes
    # ------------------------------------------------------------------
    fig.text(
        0.045,
        0.852,
        "A · Activation shapes",
        ha="left",
        va="top",
        fontsize=19,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.045,
        0.822,
        "CrunchReLU V1 (published contract) vs smooth replacements V2 and V3",
        ha="left",
        va="top",
        fontsize=12.5,
        color=MUTED,
    )

    ax1 = fig.add_axes([0.065, 0.340, 0.425, 0.450])
    x = np.linspace(-2.2, 2.2, 2001)
    curves = [
        ("GELU", f_gelu(x), C_GELU, 2.4, "-", 3),
        ("ReLU²", f_relu2(x), C_RELU2, 3.0, "-", 4),
        ("CrunchReLU V1  (a = 0.5, b = 0)", f_v1(x), C_V1, 3.2, (0, (6, 3.2)), 8),
        ("CrunchReLU V2  (a = 0, b = 0)", f_v2(x), C_V2, 3.0, "-", 5),
        ("CrunchReLU V3  (a = 0, b = 0)", f_v3(x), C_V3, 3.2, (0, (7, 3, 1.5, 3)), 6),
    ]
    for lab, y, col, lw, ls, z in curves:
        ax1.plot(x, y, label=lab, color=col, linewidth=lw, linestyle=ls, zorder=z)

    ax1.axhline(0.0, color="#98A2B3", linewidth=1.0, zorder=1)
    ax1.axvline(0.0, color="#98A2B3", linewidth=1.0, zorder=1)
    ax1.set_xlim(-2.2, 2.2)
    ax1.set_ylim(-1.35, 4.9)
    ax1.set_xticks([-2, -1, 0, 1, 2])
    ax1.set_yticks([-1, 0, 1, 2, 3, 4])
    ax1.set_xlabel("x", fontsize=12.5, labelpad=2)
    ax1.set_ylabel("f(x)", fontsize=12.5, labelpad=2)
    ax1.tick_params(axis="both", labelsize=11.5, length=4, width=0.9)
    ax1.grid(True, which="major", color="#E6ECF2", linewidth=0.9)
    ax1.set_axisbelow(True)
    for side in ("top", "right"):
        ax1.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax1.spines[side].set_color("#B7C2CE")

    leg = ax1.legend(
        loc="upper left",
        frameon=True,
        fontsize=11.2,
        handlelength=2.8,
        borderpad=0.7,
        labelspacing=0.42,
        facecolor="white",
        edgecolor="#D9E2EC",
        framealpha=1.0,
    )
    leg.get_frame().set_linewidth(0.8)
    for t in leg.get_texts():
        t.set_color(INK)

    fig.text(
        0.045,
        0.292,
        "V1: kinked join + saturating negative branch.  V2/V3: smooth replacements (a = b = 0).",
        ha="left",
        va="top",
        fontsize=11.5,
        color="#475467",
    )

    # ------------------------------------------------------------------
    # Panel B: final validation loss
    # ------------------------------------------------------------------
    fig.text(
        0.545,
        0.852,
        "B · Final validation loss",
        ha="left",
        va="top",
        fontsize=19,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.545,
        0.822,
        "Learned V1/V2/V3 vs baselines  ·  3 seeds  ·  mean ± std  ·  lower is better",
        ha="left",
        va="top",
        fontsize=12.5,
        color=MUTED,
    )

    ax2 = fig.add_axes([0.595, 0.340, 0.360, 0.450])
    bar_specs = [
        ("crunchrelu_v3", "V3", C_V3),
        ("relu2", "ReLU²", C_RELU2),
        ("crunchrelu_v2", "V2", C_V2),
        ("gelu", "GELU", C_GELU),
        ("crunchrelu", "V1", C_V1),
    ]
    xs = np.arange(len(bar_specs))
    heights = [means[k][0] for k, _, _ in bar_specs]
    errors = [means[k][1] for k, _, _ in bar_specs]
    cols = [c for _, _, c in bar_specs]

    ax2.bar(
        xs,
        heights,
        width=0.64,
        color=cols,
        edgecolor="none",
        zorder=3,
    )
    ax2.errorbar(
        xs,
        heights,
        yerr=errors,
        fmt="none",
        ecolor=C_CUDA,
        elinewidth=1.4,
        capsize=5,
        capthick=1.4,
        zorder=4,
    )
    for xi, h, e in zip(xs, heights, errors):
        ax2.text(
            xi,
            h + e + 0.007,
            f"{h:.4f}",
            ha="center",
            va="bottom",
            fontsize=12.5,
            fontweight="bold",
            color=INK,
            zorder=5,
        )

    ax2.set_xlim(-0.6, len(bar_specs) - 0.4)
    ax2.set_ylim(2.20, 2.56)
    ax2.set_yticks([2.20, 2.30, 2.40, 2.50])
    ax2.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
    ax2.set_xticks(xs)
    ax2.set_xticklabels([lab for _, lab, _ in bar_specs], fontsize=13.0)
    ax2.set_ylabel("Final validation cross-entropy (nats/token)", fontsize=12.2, labelpad=6)
    ax2.tick_params(axis="y", labelsize=11.5, length=4, width=0.9)
    ax2.tick_params(axis="x", length=0, pad=6)
    ax2.grid(True, axis="y", color="#E6ECF2", linewidth=0.9)
    ax2.set_axisbelow(True)
    for side in ("top", "right"):
        ax2.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax2.spines[side].set_color("#B7C2CE")
    ax2.text(
        0.015,
        0.965,
        "lower is better ↓",
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=11.0,
        color=MUTED,
    )

    fig.text(
        0.545,
        0.292,
        "V3: best mean loss.  V2: statistically tied with GELU.  V1: trails both baselines.",
        ha="left",
        va="top",
        fontsize=11.5,
        color="#475467",
    )

    # ------------------------------------------------------------------
    # Bottom takeaway cards
    # ------------------------------------------------------------------
    card_y, card_h = 0.045, 0.212
    gap = 0.012
    card_w = (0.93 - 3 * gap) / 4.0
    card_xs = [0.035 + i * (card_w + gap) for i in range(4)]

    add_card(
        fig,
        card_xs[0],
        card_y,
        card_w,
        card_h,
        "V1 falls short",
        "2.5024 vs 2.3055 nats/token (GELU).\n"
        "Kinked joins and a large saturating\n"
        "negative branch—not the CUDA\n"
        "kernel—drive the deficit.",
        C_V1,
    )
    add_card(
        fig,
        card_xs[1],
        card_y,
        card_w,
        card_h,
        "V2 matches GELU",
        f"Learned: 2.3026 vs 2.3055 nats/token.\n"
        f"Paired Δ = {v2_delta:.4f}; 95% CI includes\n"
        "zero. Zero negative tail; identity\n"
        "positive tail.",
        C_V2,
    )
    add_card(
        fig,
        card_xs[2],
        card_y,
        card_w,
        card_h,
        "V3 edges ahead",
        "Learned: 2.2488 vs 2.2564 (ReLU²).\n"
        f"Paired Δ = {v3_delta:.4f}; 95% CI\n"
        f"[{v3_lo:.4f}, +{v3_hi:.4f}] includes zero.\n"
        "Best mean loss here; a small edge.",
        C_V3,
    )
    add_card(
        fig,
        card_xs[3],
        card_y,
        card_w,
        card_h,
        "Controlled, not universal",
        "6.88M parameters · 20M tokens ·\n"
        "3 seeds · TinyStories. No universal\n"
        "superiority or whole-model\n"
        "efficiency claim.",
        "#475467",
    )

    # Footer
    fig.text(
        0.035,
        0.018,
        "Code + data: github.com/TheAndrewF/CrunchReLU-Paper  ·  release v1.0.1",
        ha="left",
        va="center",
        fontsize=11.2,
        color="#475467",
    )
    fig.text(
        0.965,
        0.018,
        "Andrew Arrabal Ferreira  ·  Independent researcher",
        ha="right",
        va="center",
        fontsize=11.2,
        color="#475467",
    )

    fig.savefig(OUT_PNG, dpi=160, facecolor="white")
    plt.close(fig)

    # Convert to RGB to avoid an unnecessary alpha channel.
    try:
        from PIL import Image

        img = Image.open(OUT_PNG).convert("RGB")
        img.save(OUT_PNG, format="PNG", optimize=True)
        print(f"Wrote {OUT_PNG} ({img.width}x{img.height}, {OUT_PNG.stat().st_size} bytes)")
    except Exception:
        print(f"Wrote {OUT_PNG} ({OUT_PNG.stat().st_size} bytes)")

    # Sanity check against the canonical values used in the manuscript.
    assert round(means["gelu"][0], 4) == 2.3055
    assert round(means["relu2"][0], 4) == 2.2564
    assert round(means["crunchrelu"][0], 4) == 2.5024
    assert round(means["crunchrelu_v2"][0], 4) == 2.3026
    assert round(means["crunchrelu_v3"][0], 4) == 2.2488
    assert round(v3_delta, 4) == -0.0076
    assert round(v3_lo, 4) == -0.0164 and round(v3_hi, 4) == 0.0011


if __name__ == "__main__":
    main()
