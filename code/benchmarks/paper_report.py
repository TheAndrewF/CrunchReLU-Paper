"""Combine canonical 3-seed LLM runs across experiment directories for the paper.

Usage:
    python benchmarks/paper_report.py ^
        --run-dirs results/<main_3seed_dir> results/<v2_3seed_dir> ^
        --label 20m_3seed_canonical

The first provided run directory wins when the same (activation, seed) appears
in more than one directory; duplicate discrepancies are recorded in the JSON
report so baseline drift across experiments is visible. Outputs are written to
a fresh timestamped directory under ``results/`` (append-only).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = WORKSPACE_ROOT / "results"

CANONICAL_ORDER = [
    "gelu",
    "silu",
    "relu2",
    "crunchrelu",
    "crunchrelu_fixed",
    "crunchrelu_v1_scaled",
    "crunchrelu_v2",
    "crunchrelu_v2_fixed",
    "crunchrelu_v3",
    "crunchrelu_v3_fixed",
]

DISPLAY = {
    "gelu": "GELU",
    "silu": "SiLU",
    "relu2": "ReLU²",
    "crunchrelu": "CrunchReLU V1 (learned)",
    "crunchrelu_fixed": "CrunchReLU V1 (fixed)",
    "crunchrelu_v1_scaled": "CrunchReLU V1 ×0.4 (learned)",
    "crunchrelu_v2": "CrunchReLU V2 (learned)",
    "crunchrelu_v2_fixed": "CrunchReLU V2 (fixed)",
    "crunchrelu_v3": "CrunchReLU V3 (learned)",
    "crunchrelu_v3_fixed": "CrunchReLU V3 (fixed)",
}

PLOT_LABEL = {
    "gelu": "GELU",
    "silu": "SiLU",
    "relu2": "ReLU²",
    "crunchrelu": "V1\nlearned",
    "crunchrelu_fixed": "V1\nfixed",
    "crunchrelu_v1_scaled": "V1×0.4\nlearned",
    "crunchrelu_v2": "V2\nlearned",
    "crunchrelu_v2_fixed": "V2\nfixed",
    "crunchrelu_v3": "V3\nlearned",
    "crunchrelu_v3_fixed": "V3\nfixed",
}

COLORS = {
    "gelu": "#1f77b4",
    "silu": "#ff7f0e",
    "relu2": "#2ca02c",
    "crunchrelu": "#d62728",
    "crunchrelu_fixed": "#9467bd",
    "crunchrelu_v1_scaled": "#8c564b",
    "crunchrelu_v2": "#17becf",
    "crunchrelu_v2_fixed": "#e377c2",
    "crunchrelu_v3": "#bcbd22",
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


def _mean(vals: list[float]) -> float | None:
    return statistics.fmean(vals) if vals else None


def _std(vals: list[float]) -> float | None:
    return statistics.stdev(vals) if len(vals) > 1 else None


def _fmt(mean: float | None, std: float | None, digits: int = 5) -> str:
    if mean is None:
        return "n/a"
    if std is None:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def load_run(sub: Path, source_dir: Path) -> dict[str, Any] | None:
    summary_path = sub / "summary.json"
    eval_path = sub / "eval.csv"
    metrics_path = sub / "metrics.csv"
    if not summary_path.exists() or not eval_path.exists():
        return None
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "completed":
        return None
    cfg = summary["config"]
    curve = []
    with eval_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            curve.append(
                {
                    "step": int(row["step"]),
                    "tokens": int(row["tokens_seen"]),
                    "val_loss": float(row["val_loss"]),
                }
            )
    step_means: list[float] = []
    tok_s: list[float] = []
    if metrics_path.exists():
        with metrics_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        steady = rows[1:] if len(rows) > 1 else rows
        for row in steady:
            try:
                step_means.append(float(row["step_ms_event_mean"]))
                tok_s.append(float(row["tokens_per_sec_event"]))
            except (KeyError, TypeError, ValueError):
                continue
    crunch = summary.get("crunch_final_params") or []
    return {
        "source_run_dir": source_dir.name,
        "subdir": sub.name,
        "activation": cfg["activation"],
        "activation_label": cfg.get("activation_label"),
        "seed": cfg["seed"],
        "crunch_init_a": cfg.get("crunch_init_a"),
        "crunch_init_b": cfg.get("crunch_init_b"),
        "final_val_loss": summary["validation"]["final"]["val_loss"],
        "best_val_loss": summary["validation"]["best"]["val_loss"],
        "tokens_seen": summary["training"]["tokens_seen"],
        "wall_tokens_per_sec": summary["training"]["wall_tokens_per_sec"],
        "event_tokens_per_sec": _mean(tok_s),
        "event_step_ms": _mean(step_means),
        "peak_mem_allocated_mb": summary["training"]["peak_mem_allocated_mb"],
        "total_params": summary["parameter_counts"]["total"],
        "raw_params": summary["parameter_counts"]["raw"],
        "activation_params": summary["parameter_counts"]["activation"],
        "param_match_dummy": summary["parameter_counts"]["param_match_dummy"],
        "use_cuda_kernel": cfg.get("use_cuda_kernel"),
        "compile_model": cfg.get("compile_model"),
        "a_by_layer": [p["a"] for p in crunch],
        "b_by_layer": [p["b"] for p in crunch],
        "eval_curve": curve,
    }


def collect(run_dirs: list[Path]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    chosen: dict[tuple[str, int], dict[str, Any]] = {}
    duplicates: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        for sub in sorted(p for p in run_dir.iterdir() if p.is_dir()):
            run = load_run(sub, run_dir)
            if run is None:
                continue
            act = run["activation"]
            if act not in CANONICAL_ORDER:
                continue
            key = (act, run["seed"])
            if key in chosen:
                prev = chosen[key]
                delta = run["final_val_loss"] - prev["final_val_loss"]
                duplicates.append(
                    {
                        "activation": act,
                        "seed": run["seed"],
                        "kept": prev["subdir"],
                        "discarded": f"{run['source_run_dir']}/{run['subdir']}",
                        "delta_val_loss_discarded_minus_kept": delta,
                    }
                )
                continue
            chosen[key] = run
    runs = [chosen[k] for k in sorted(chosen, key=lambda k: (CANONICAL_ORDER.index(k[0]), k[1]))]
    return runs, duplicates


def aggregate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        groups[run["activation"]].append(run)
    groups_out: dict[str, Any] = {}
    for act in CANONICAL_ORDER:
        if act not in groups:
            continue
        items = sorted(groups[act], key=lambda r: r["seed"])
        finals = [r["final_val_loss"] for r in items]
        a_layers = [r["a_by_layer"] for r in items if r["a_by_layer"]]
        b_layers = [r["b_by_layer"] for r in items if r["b_by_layer"]]
        a_mean_by_layer = (
            np.mean(np.array(a_layers, dtype=float), axis=0).tolist()
            if a_layers
            else None
        )
        b_mean_by_layer = (
            np.mean(np.array(b_layers, dtype=float), axis=0).tolist()
            if b_layers
            else None
        )
        a_std_by_layer = (
            np.std(np.array(a_layers, dtype=float), axis=0, ddof=1).tolist()
            if len(a_layers) > 1
            else None
        )
        b_std_by_layer = (
            np.std(np.array(b_layers, dtype=float), axis=0, ddof=1).tolist()
            if len(b_layers) > 1
            else None
        )
        groups_out[act] = {
            "display": DISPLAY.get(act, act),
            "n_seeds": len(items),
            "seeds": [r["seed"] for r in items],
            "source_runs": [f"{r['source_run_dir']}/{r['subdir']}" for r in items],
            "final_val_loss": {
                "values": finals,
                "mean": _mean(finals),
                "std": _std(finals),
                "min": min(finals),
                "max": max(finals),
            },
            "best_val_loss": {
                "mean": _mean([r["best_val_loss"] for r in items]),
                "std": _std([r["best_val_loss"] for r in items]),
            },
            "event_step_ms": {
                "mean": _mean([r["event_step_ms"] for r in items if r["event_step_ms"] is not None]),
                "std": _std([r["event_step_ms"] for r in items if r["event_step_ms"] is not None]),
            },
            "event_tokens_per_sec": {
                "mean": _mean([r["event_tokens_per_sec"] for r in items if r["event_tokens_per_sec"] is not None]),
                "std": _std([r["event_tokens_per_sec"] for r in items if r["event_tokens_per_sec"] is not None]),
            },
            "wall_tokens_per_sec": {
                "mean": _mean([r["wall_tokens_per_sec"] for r in items]),
                "std": _std([r["wall_tokens_per_sec"] for r in items]),
            },
            "peak_mem_allocated_mb": {
                "mean": _mean([r["peak_mem_allocated_mb"] for r in items]),
                "std": _std([r["peak_mem_allocated_mb"] for r in items]),
            },
            "total_params": items[0]["total_params"],
            "raw_params": items[0]["raw_params"],
            "activation_params": items[0]["activation_params"],
            "param_match_dummy": items[0]["param_match_dummy"],
            "tokens_seen": items[0]["tokens_seen"],
            "use_cuda_kernel": items[0]["use_cuda_kernel"],
            "compile_model": items[0]["compile_model"],
            "learned_a_by_layer": {
                "mean": a_mean_by_layer,
                "std": a_std_by_layer,
                "per_seed": a_layers,
            }
            if a_layers
            else None,
            "learned_b_by_layer": {
                "mean": b_mean_by_layer,
                "std": b_std_by_layer,
                "per_seed": b_layers,
            }
            if b_layers
            else None,
        }

    def paired_vs(reference: str) -> dict[str, Any]:
        ref_by_seed = {r["seed"]: r for r in groups.get(reference, [])}
        out: dict[str, Any] = {}
        for act, items in groups.items():
            if act == reference:
                continue
            deltas = [
                r["final_val_loss"] - ref_by_seed[r["seed"]]["final_val_loss"]
                for r in items
                if r["seed"] in ref_by_seed
            ]
            if deltas:
                out[act] = {
                    "n_pairs": len(deltas),
                    "mean": _mean(deltas),
                    "std": _std(deltas),
                    "deltas": deltas,
                }
        return out

    return {
        "groups": groups_out,
        "paired_deltas_vs_gelu": paired_vs("gelu"),
        "paired_deltas_vs_relu2": paired_vs("relu2"),
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = ["# Combined canonical LLM report\n"]
    lines.append(f"- Created: {report['created']}")
    lines.append(f"- Source directories: {', '.join(f'`{d}`' for d in report['run_dirs'])}")
    lines.append(f"- Completed runs selected: {report['n_runs']}\n")
    lines.append(
        "| Activation | Seeds | Final val loss (mean ± std) | Δ vs GELU (mean ± std) | "
        "Δ vs ReLU² (mean ± std) | Step ms (event) | Event tok/s | Peak MB | Total params |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for act in CANONICAL_ORDER:
        g = report["groups"].get(act)
        if not g:
            continue
        fvl = g["final_val_loss"]

        def delta_str(ref: str) -> str:
            delta = report.get(f"paired_deltas_vs_{ref}", {}).get(act)
            if not delta:
                return "—"
            suffix = f" ± {delta['std']:.5f}" if delta["std"] is not None else ""
            return f"{delta['mean']:+.5f}{suffix}"

        lines.append(
            f"| {g['display']} | {g['n_seeds']} | {_fmt(fvl['mean'], fvl['std'])} | "
            f"{delta_str('gelu')} | {delta_str('relu2')} | "
            f"{_fmt(g['event_step_ms']['mean'], g['event_step_ms']['std'], 2)} | "
            f"{_fmt(g['event_tokens_per_sec']['mean'], g['event_tokens_per_sec']['std'], 0)} | "
            f"{_fmt(g['peak_mem_allocated_mb']['mean'], g['peak_mem_allocated_mb']['std'], 1)} | "
            f"{g['total_params']:,} |"
        )
    lines.append("\n## Learned activation parameters by layer (mean across seeds)\n")
    for act in CANONICAL_ORDER:
        g = report["groups"].get(act)
        if not g or not g["learned_a_by_layer"]:
            continue
        a = g["learned_a_by_layer"]["mean"]
        b = g["learned_b_by_layer"]["mean"]
        lines.append(f"- **{g['display']}**")
        lines.append(f"  - a: [{', '.join(f'{v:+.4f}' for v in a)}]")
        lines.append(f"  - b: [{', '.join(f'{v:+.4f}' for v in b)}]")
    if report["duplicates"]:
        lines.append("\n## Duplicate (activation, seed) records discarded (cross-run drift check)\n")
        lines.append("| Activation | Seed | Kept | Discarded | Δ val loss (discarded − kept) |")
        lines.append("|---|---:|---|---|---:|")
        for d in report["duplicates"]:
            lines.append(
                f"| {d['activation']} | {d['seed']} | `{d['kept']}` | `{d['discarded']}` | "
                f"{d['delta_val_loss_discarded_minus_kept']:+.5f} |"
            )
    return "\n".join(lines) + "\n"


def plot_report(report: dict[str, Any], runs: list[dict[str, Any]], out_dir: Path) -> list[Path]:
    written: list[Path] = []
    by_act_seed = {(r["activation"], r["seed"]): r for r in runs}

    fig, ax = plt.subplots(figsize=(8.4, 5.2), dpi=180)
    for act in CANONICAL_ORDER:
        g = report["groups"].get(act)
        if not g:
            continue
        items = [by_act_seed[(act, seed)] for seed in g["seeds"]]
        by_step: dict[int, list[float]] = defaultdict(list)
        tokens_by_step: dict[int, int] = {}
        for item in items:
            for point in item["eval_curve"]:
                by_step[point["step"]].append(point["val_loss"])
                tokens_by_step[point["step"]] = point["tokens"]
        steps = sorted(by_step)
        tokens = np.array([tokens_by_step[s] for s in steps], dtype=float) / 1e6
        vals = np.array([[v for v in by_step[s]] for s in steps], dtype=float)
        mean = vals.mean(axis=1)
        std = vals.std(axis=1, ddof=1) if vals.shape[1] > 1 else np.zeros(len(steps))
        ax.plot(
            tokens,
            mean,
            label=f"{DISPLAY[act]} (n={g['n_seeds']})",
            color=COLORS[act],
            marker=MARKERS[act],
            markersize=3.3,
            linewidth=1.6,
        )
        if len(items) > 1:
            ax.fill_between(tokens, mean - std, mean + std, color=COLORS[act], alpha=0.14)
    ax.set_xlabel("Training tokens (millions)")
    ax.set_ylabel("Validation cross-entropy loss (nats/token)")
    ax.set_title("Small-GPT validation loss by MLP activation (20M tokens, mean ± std over 3 seeds)")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=7.6)
    fig.tight_layout()
    p = out_dir / "val_loss_curves.png"
    fig.savefig(p)
    plt.close(fig)
    written.append(p)

    acts = [a for a in CANONICAL_ORDER if a in report["groups"]]
    means = [report["groups"][a]["final_val_loss"]["mean"] for a in acts]
    stds = [report["groups"][a]["final_val_loss"]["std"] or 0.0 for a in acts]
    fig, ax = plt.subplots(figsize=(10.0, 4.6), dpi=180)
    x = np.arange(len(acts))
    ax.bar(x, means, yerr=stds, capsize=4, color=[COLORS[a] for a in acts], alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels([PLOT_LABEL[a] for a in acts], fontsize=8.2)
    ax.set_ylabel("Final validation loss (nats/token; lower is better)")
    ax.set_title("Final validation loss at 20,004,864 tokens (mean ± std)")
    ymin = min(m - s for m, s in zip(means, stds))
    ymax = max(m + s for m, s in zip(means, stds))
    pad = max(0.01, 0.14 * (ymax - ymin))
    ax.set_ylim(max(0.0, ymin - pad), ymax + 1.8 * pad)
    ax.grid(True, axis="y", alpha=0.25)
    for xi, m, s in zip(x, means, stds):
        ax.text(
            xi,
            m + s + 0.25 * pad,
            f"{m:.4f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    fig.tight_layout()
    p = out_dir / "final_val_loss.png"
    fig.savefig(p)
    plt.close(fig)
    written.append(p)

    # Learned a, b by layer for learned variants.
    learned = [a for a in acts if report["groups"][a]["learned_a_by_layer"]]
    if learned:
        fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0), dpi=180, sharex=True)
        for act in learned:
            g = report["groups"][act]
            a_mean = np.array(g["learned_a_by_layer"]["mean"], dtype=float)
            a_std = (
                np.array(g["learned_a_by_layer"]["std"], dtype=float)
                if g["learned_a_by_layer"]["std"] is not None
                else np.zeros_like(a_mean)
            )
            b_mean = np.array(g["learned_b_by_layer"]["mean"], dtype=float)
            b_std = (
                np.array(g["learned_b_by_layer"]["std"], dtype=float)
                if g["learned_b_by_layer"]["std"] is not None
                else np.zeros_like(b_mean)
            )
            layers = np.arange(len(a_mean))
            axes[0].plot(layers, a_mean, marker=MARKERS[act], label=DISPLAY[act], color=COLORS[act])
            axes[1].plot(layers, b_mean, marker=MARKERS[act], label=DISPLAY[act], color=COLORS[act])
            if len(g["seeds"]) > 1:
                axes[0].fill_between(layers, a_mean - a_std, a_mean + a_std, color=COLORS[act], alpha=0.14)
                axes[1].fill_between(layers, b_mean - b_std, b_mean + b_std, color=COLORS[act], alpha=0.14)
        axes[0].set_ylabel("learned a (final)")
        axes[1].set_ylabel("learned b (final)")
        for ax_ in axes:
            ax_.set_xlabel("Transformer block index")
            ax_.grid(True, alpha=0.25)
            ax_.axhline(0.0, color="black", linewidth=0.6, alpha=0.4)
        axes[0].legend(frameon=False, fontsize=7.5)
        fig.suptitle("Learned CrunchReLU parameters by layer (mean ± std over 3 seeds)", fontsize=10)
        fig.tight_layout()
        p = out_dir / "learned_params_by_layer.png"
        fig.savefig(p)
        plt.close(fig)
        written.append(p)
    return written


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--label", default="canonical")
    args = parser.parse_args()

    run_dirs = [p.resolve() for p in args.run_dirs]
    for d in run_dirs:
        if not d.exists():
            raise SystemExit(f"Run directory not found: {d}")
    runs, duplicates = collect(run_dirs)
    if not runs:
        raise SystemExit("No completed canonical runs found.")
    agg = aggregate(runs)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_label = re.sub(r"[^a-zA-Z0-9_-]+", "_", args.label).strip("_") or "canonical"
    out_dir = args.results_dir / f"{stamp}_analysis_{safe_label}"
    suffix = 1
    while out_dir.exists():
        out_dir = args.results_dir / f"{stamp}_analysis_{safe_label}_{suffix:02d}"
        suffix += 1
    out_dir.mkdir(parents=True, exist_ok=False)

    report = {
        "created": datetime.now().isoformat(),
        "run_dirs": [str(d) for d in run_dirs],
        "n_runs": len(runs),
        "groups": agg["groups"],
        "paired_deltas_vs_gelu": agg["paired_deltas_vs_gelu"],
        "paired_deltas_vs_relu2": agg["paired_deltas_vs_relu2"],
        "duplicates": duplicates,
        "selected_runs": [
            {
                "activation": r["activation"],
                "seed": r["seed"],
                "source": f"{r['source_run_dir']}/{r['subdir']}",
                "final_val_loss": r["final_val_loss"],
            }
            for r in runs
        ],
    }
    plots = plot_report(report, runs, out_dir)
    report["plots"] = [str(p) for p in plots]
    md = render_markdown(report)
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(md)
    print(f"Wrote report to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
