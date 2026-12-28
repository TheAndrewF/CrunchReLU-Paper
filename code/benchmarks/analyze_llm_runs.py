"""Aggregate completed LLM training runs into mean +/- std summaries.

Reads subdirectories of a timestamped experiment directory, extracts each
``summary.json``, groups by activation, and writes a new ``aggregate.json`` and
``aggregate.md`` inside that experiment directory (with a numeric suffix if an
aggregate already exists, so earlier analysis artifacts are never overwritten).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = WORKSPACE_ROOT / "results"


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _std(values: list[float]) -> float | None:
    return statistics.stdev(values) if len(values) > 1 else None


def _read_metrics(metrics_path: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    if not metrics_path.exists():
        return rows
    with metrics_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            parsed: dict[str, float] = {}
            for k, v in row.items():
                try:
                    parsed[k] = float(v)
                except (TypeError, ValueError):
                    continue
            rows.append(parsed)
    return rows


def collect_runs(run_dir: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for sub in sorted(run_dir.iterdir()):
        if not sub.is_dir():
            continue
        summary_path = sub / "summary.json"
        if not summary_path.exists():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("status") != "completed":
            runs.append(
                {
                    "subdir": sub.name,
                    "status": summary.get("status", "unknown"),
                    "error": summary.get("error"),
                }
            )
            continue
        cfg = summary["config"]
        metrics = _read_metrics(sub / "metrics.csv")
        # Exclude the first log interval (warmup / lazy CUDA/optimizer init).
        steady = metrics[1:] if len(metrics) > 1 else metrics
        step_ms_means = [r["step_ms_event_mean"] for r in steady if "step_ms_event_mean" in r]
        tok_s = [r["tokens_per_sec_event"] for r in steady if "tokens_per_sec_event" in r]
        crunch = summary.get("crunch_final_params") or []
        a_vals = [p["a"] for p in crunch]
        b_vals = [p["b"] for p in crunch]
        runs.append(
            {
                "subdir": sub.name,
                "status": "completed",
                "activation": cfg["activation"],
                "activation_label": summary.get("config", {}).get("activation_label"),
                "seed": cfg["seed"],
                "crunch_init_a": cfg.get("crunch_init_a"),
                "crunch_init_b": cfg.get("crunch_init_b"),
                "final_val_loss": summary["validation"]["final"]["val_loss"],
                "best_val_loss": summary["validation"]["best"]["val_loss"],
                "initial_val_loss": summary["validation"]["initial"]["val_loss"],
                "final_train_loss": summary["training"]["final_train_loss_interval"],
                "tokens_seen": summary["training"]["tokens_seen"],
                "total_wall_s": summary["training"]["total_wall_s"],
                "wall_tokens_per_sec": summary["training"]["wall_tokens_per_sec"],
                "event_step_ms_mean": _mean(step_ms_means),
                "event_tokens_per_sec_mean": _mean(tok_s),
                "peak_mem_allocated_mb": summary["training"]["peak_mem_allocated_mb"],
                "peak_mem_reserved_mb": summary["training"]["peak_mem_reserved_mb"],
                "total_params": summary["parameter_counts"]["total"],
                "raw_params": summary["parameter_counts"]["raw"],
                "activation_params": summary["parameter_counts"]["activation"],
                "param_match_dummy": summary["parameter_counts"]["param_match_dummy"],
                "crunch_a_mean": _mean(a_vals),
                "crunch_a_min": min(a_vals) if a_vals else None,
                "crunch_a_max": max(a_vals) if a_vals else None,
                "crunch_b_mean": _mean(b_vals),
                "crunch_b_min": min(b_vals) if b_vals else None,
                "crunch_b_max": max(b_vals) if b_vals else None,
                "crunch_final_params": crunch,
                "lr": cfg.get("lr"),
                "max_tokens": cfg.get("max_tokens"),
                "batch_size": cfg.get("batch_size"),
                "block_size": cfg.get("block_size"),
                "compile_model": cfg.get("compile_model"),
                "use_cuda_kernel": cfg.get("use_cuda_kernel"),
            }
        )
    return runs


def aggregate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    completed = [r for r in runs if r["status"] == "completed"]
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in completed:
        groups[r["activation"]].append(r)

    summary_groups: dict[str, Any] = {}
    for act, items in groups.items():
        items_sorted = sorted(items, key=lambda r: r["seed"])
        group = {
            "n_seeds": len(items_sorted),
            "seeds": [r["seed"] for r in items_sorted],
            "final_val_loss": {
                "values": [r["final_val_loss"] for r in items_sorted],
                "mean": _mean([r["final_val_loss"] for r in items_sorted]),
                "std": _std([r["final_val_loss"] for r in items_sorted]),
                "min": min(r["final_val_loss"] for r in items_sorted),
                "max": max(r["final_val_loss"] for r in items_sorted),
            },
            "best_val_loss": {
                "mean": _mean([r["best_val_loss"] for r in items_sorted]),
                "std": _std([r["best_val_loss"] for r in items_sorted]),
            },
            "wall_tokens_per_sec": {
                "mean": _mean([r["wall_tokens_per_sec"] for r in items_sorted]),
                "std": _std([r["wall_tokens_per_sec"] for r in items_sorted]),
            },
            "event_tokens_per_sec": {
                "mean": _mean([r["event_tokens_per_sec_mean"] for r in items_sorted if r["event_tokens_per_sec_mean"] is not None]),
                "std": _std([r["event_tokens_per_sec_mean"] for r in items_sorted if r["event_tokens_per_sec_mean"] is not None]),
            },
            "event_step_ms": {
                "mean": _mean([r["event_step_ms_mean"] for r in items_sorted if r["event_step_ms_mean"] is not None]),
                "std": _std([r["event_step_ms_mean"] for r in items_sorted if r["event_step_ms_mean"] is not None]),
            },
            "peak_mem_allocated_mb": {
                "mean": _mean([r["peak_mem_allocated_mb"] for r in items_sorted]),
                "std": _std([r["peak_mem_allocated_mb"] for r in items_sorted]),
            },
            "total_params": items_sorted[0]["total_params"],
            "raw_params": items_sorted[0]["raw_params"],
            "activation_params": items_sorted[0]["activation_params"],
            "param_match_dummy": items_sorted[0]["param_match_dummy"],
            "tokens_seen": items_sorted[0]["tokens_seen"],
            "crunch_a_mean": items_sorted[0]["crunch_a_mean"],
            "crunch_b_mean": items_sorted[0]["crunch_b_mean"],
            "crunch_a_range": [items_sorted[0]["crunch_a_min"], items_sorted[0]["crunch_a_max"]]
            if items_sorted[0]["crunch_a_mean"] is not None
            else None,
            "crunch_b_range": [items_sorted[0]["crunch_b_min"], items_sorted[0]["crunch_b_max"]]
            if items_sorted[0]["crunch_b_mean"] is not None
            else None,
        }
        summary_groups[act] = group

    # Paired differences vs GELU where both share a seed.
    paired: dict[str, Any] = {}
    gelu_by_seed = {r["seed"]: r for r in groups.get("gelu", [])}
    for act, items in groups.items():
        if act == "gelu":
            continue
        deltas = []
        for r in items:
            if r["seed"] in gelu_by_seed:
                deltas.append(r["final_val_loss"] - gelu_by_seed[r["seed"]]["final_val_loss"])
        if deltas:
            paired[act] = {
                "n_pairs": len(deltas),
                "delta_vs_gelu_mean": _mean(deltas),
                "delta_vs_gelu_std": _std(deltas),
                "deltas": deltas,
            }

    return {
        "created": datetime.now().isoformat(),
        "n_completed": len(completed),
        "n_failed": len(runs) - len(completed),
        "groups": summary_groups,
        "paired_deltas_vs_gelu": paired,
        "runs": completed,
        "failed_runs": [r for r in runs if r["status"] != "completed"],
    }


def _fmt(mean: float | None, std: float | None, digits: int = 5) -> str:
    if mean is None:
        return "n/a"
    if std is None:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def render_markdown(agg: dict[str, Any], run_dir: Path) -> str:
    lines: list[str] = []
    lines.append(f"# LLM run aggregate\n")
    lines.append(f"- Source run: `{run_dir}`")
    lines.append(f"- Created: {agg['created']}")
    lines.append(f"- Completed runs: {agg['n_completed']}, failed: {agg['n_failed']}\n")
    lines.append(
        "| Activation | Seeds | Final val loss (mean ± std) | Best val loss | "
        "Event tok/s | Wall tok/s | Step ms (event) | Peak MB | Total params | a mean | b mean |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    def order_key(item):
        act = item[0]
        preferred = [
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
        return (preferred.index(act) if act in preferred else 99, act)

    for act, g in sorted(agg["groups"].items(), key=order_key):
        fvl = g["final_val_loss"]
        bvl = g["best_val_loss"]
        et = g["event_tokens_per_sec"]
        wt = g["wall_tokens_per_sec"]
        st = g["event_step_ms"]
        pm = g["peak_mem_allocated_mb"]
        a_mean = f"{g['crunch_a_mean']:.4f}" if g["crunch_a_mean"] is not None else "—"
        b_mean = f"{g['crunch_b_mean']:.4f}" if g["crunch_b_mean"] is not None else "—"
        lines.append(
            f"| {act} | {g['n_seeds']} | {_fmt(fvl['mean'], fvl['std'])} | "
            f"{_fmt(bvl['mean'], bvl['std'])} | {_fmt(et['mean'], et['std'], 0)} | "
            f"{_fmt(wt['mean'], wt['std'], 0)} | {_fmt(st['mean'], st['std'], 2)} | "
            f"{_fmt(pm['mean'], pm['std'], 1)} | {g['total_params']:,} | {a_mean} | {b_mean} |"
        )
    if agg["paired_deltas_vs_gelu"]:
        lines.append("\n## Paired final val-loss deltas vs GELU (negative = lower/better)\n")
        lines.append("| Activation | Pairs | Mean Δ (std) | Per-seed Δ |")
        lines.append("|---|---:|---:|---|")
        for act, info in sorted(agg["paired_deltas_vs_gelu"].items()):
            deltas = ", ".join(f"{d:+.5f}" for d in info["deltas"])
            lines.append(
                f"| {act} | {info['n_pairs']} | {info['delta_vs_gelu_mean']:+.5f} "
                f"({info['delta_vs_gelu_std'] if info['delta_vs_gelu_std'] is not None else 0.0:.5f}) | {deltas} |"
            )
    return "\n".join(lines) + "\n"


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Timestamped experiment directory under results/.")
    parser.add_argument("--no-write", action="store_true", help="Print markdown/JSON stats only.")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    if not run_dir.exists():
        raise SystemExit(f"Run directory not found: {run_dir}")
    runs = collect_runs(run_dir)
    agg = aggregate(runs)
    md = render_markdown(agg, run_dir)
    print(md)
    if not args.no_write:
        json_path = run_dir / "aggregate.json"
        md_path = run_dir / "aggregate.md"
        k = 1
        while json_path.exists() or md_path.exists():
            k += 1
            json_path = run_dir / f"aggregate_{k}.json"
            md_path = run_dir / f"aggregate_{k}.md"
        json_path.write_text(json.dumps(agg, indent=2), encoding="utf-8")
        md_path.write_text(md, encoding="utf-8")
        print(f"Wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
