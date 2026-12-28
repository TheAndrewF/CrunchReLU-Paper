"""Plot validation curves from LLM experiment runs (mean +/- std across seeds)."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = WORKSPACE_ROOT / "results"

COLORS = {
    "gelu": "#1f77b4",
    "silu": "#ff7f0e",
    "relu2": "#2ca02c",
    "crunchrelu": "#d62728",
    "crunchrelu_fixed": "#9467bd",
    "crunchrelu_v1_scaled": "#8c564b",
    "crunchrelu_v2": "#17becf",
    "crunchrelu_v2_fixed": "#e377c2",
    "crunchrelu_v3": "#8c564b",
    "crunchrelu_v3_fixed": "#7f7f7f",
}
MARKERS = {
    "gelu": "o",
    "silu": "s",
    "relu2": "^",
    "crunchrelu": "D",
    "crunchrelu_fixed": "v",
    "crunchrelu_v1_scaled": "P",
    "crunchrelu_v2": "X",
    "crunchrelu_v2_fixed": "*",
    "crunchrelu_v3": "d",
    "crunchrelu_v3_fixed": "h",
}


def load_eval_curves(run_dir: Path) -> dict[str, list[dict]]:
    curves: dict[str, list[dict]] = defaultdict(list)
    for sub in sorted(run_dir.iterdir()):
        if not sub.is_dir():
            continue
        summary_path = sub / "summary.json"
        eval_path = sub / "eval.csv"
        if not summary_path.exists() or not eval_path.exists():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("status") != "completed":
            continue
        act = summary["config"]["activation"]
        rows = []
        with eval_path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                rows.append(
                    {
                        "step": int(row["step"]),
                        "tokens": int(row["tokens_seen"]),
                        "val_loss": float(row["val_loss"]),
                    }
                )
        curves[act].append(rows)
    return curves


def aligned_curve(runs: list[list[dict]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    by_step: dict[int, list[tuple[int, float]]] = defaultdict(list)
    tokens_by_step: dict[int, int] = {}
    for run in runs:
        for row in run:
            by_step[row["step"]].append((row["tokens"], row["val_loss"]))
            tokens_by_step[row["step"]] = row["tokens"]
    steps = sorted(by_step)
    tokens = np.array([tokens_by_step[s] for s in steps], dtype=float)
    vals = np.array([[v for _, v in by_step[s]] for s in steps], dtype=float)
    mean = vals.mean(axis=1)
    std = vals.std(axis=1, ddof=1) if vals.shape[1] > 1 else np.zeros(len(steps))
    return tokens, mean, std


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    curves = load_eval_curves(run_dir)
    if not curves:
        raise SystemExit(f"No completed runs found in {run_dir}")

    fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=180)
    for act in sorted(curves):
        tokens, mean, std = aligned_curve(curves[act])
        color = COLORS.get(act)
        ax.plot(
            tokens / 1e6,
            mean,
            label=f"{act} (n={len(curves[act])})",
            color=color,
            marker=MARKERS.get(act, "o"),
            markersize=3.5,
            linewidth=1.8,
        )
        if len(curves[act]) > 1:
            ax.fill_between(tokens / 1e6, mean - std, mean + std, color=color, alpha=0.15)
    ax.set_xlabel("Training tokens (millions)")
    ax.set_ylabel("Validation cross-entropy loss (nats/token)")
    ax.set_title("Small-GPT validation loss by MLP activation")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    png1 = run_dir / "val_loss_curves.png"
    k = 2
    while png1.exists():
        png1 = run_dir / f"val_loss_curves_{k}.png"
        k += 1
    fig.savefig(png1)
    plt.close(fig)

    # Final validation loss bars (mean +/- std across seeds).
    acts = sorted(curves)
    means = []
    stds = []
    for act in acts:
        _, mean, std = aligned_curve(curves[act])
        means.append(float(mean[-1]))
        stds.append(float(std[-1]))
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=180)
    x = np.arange(len(acts))
    colors = [COLORS.get(a, "#7f7f7f") for a in acts]
    ax.bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{a}\n(n={len(curves[a])})" for a in acts], fontsize=8.5)
    ax.set_ylabel("Final validation loss (nats/token; lower is better)")
    ax.set_title("Final validation loss at matched tokens")
    ymin = min(m for m in means if not math.isnan(m))
    ymax = max(m for m in means if not math.isnan(m))
    pad = max(0.01, 0.15 * (ymax - ymin))
    ax.set_ylim(max(0.0, ymin - pad), ymax + pad)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    png2 = run_dir / "final_val_loss.png"
    k = 2
    while png2.exists():
        png2 = run_dir / f"final_val_loss_{k}.png"
        k += 1
    fig.savefig(png2)
    plt.close(fig)
    print(f"Wrote {png1} and {png2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
