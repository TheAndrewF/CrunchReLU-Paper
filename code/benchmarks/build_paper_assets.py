"""Build manuscript tables and figures from append-only benchmark outputs.

Usage:
    python benchmarks/build_paper_assets.py ^
        --report-dir results/<analysis_report_dir> ^
        --shape-dir results/<activation_shapes_dir> ^
        --out paper/manuscript/generated
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS = WORKSPACE_ROOT / "results"

LATEX_DISPLAY = {
    "gelu": "GELU",
    "silu": "SiLU",
    "relu2": r"ReLU$^2$",
    "crunchrelu": "CrunchReLU V1 (learned)",
    "crunchrelu_fixed": "CrunchReLU V1 (fixed)",
    "crunchrelu_v1_scaled": r"CrunchReLU V1$\times$0.4 (learned)",
    "crunchrelu_v2": "CrunchReLU V2 (learned)",
    "crunchrelu_v2_fixed": "CrunchReLU V2 (fixed)",
    "crunchrelu_v3": "CrunchReLU V3 (learned)",
    "crunchrelu_v3_fixed": "CrunchReLU V3 (fixed)",
}

LATEX_SHORT = {
    "gelu": "GELU",
    "silu": "SiLU",
    "relu2": r"ReLU$^2$",
    "crunchrelu": "V1 (learned)",
    "crunchrelu_fixed": "V1 (fixed)",
    "crunchrelu_v1_scaled": r"V1$\times$0.4 (learned)",
    "crunchrelu_v2": "V2 (learned)",
    "crunchrelu_v2_fixed": "V2 (fixed)",
    "crunchrelu_v3": "V3 (learned)",
    "crunchrelu_v3_fixed": "V3 (fixed)",
}

ORDER = [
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


def fmt_mean_std(mean: float | None, std: float | None, digits: int = 4) -> str:
    if mean is None:
        return "--"
    if std is None:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} $\\pm$ {std:.{digits}f}"


def fmt_delta(entry: dict[str, Any] | None, digits: int = 4) -> str:
    if not entry:
        return "--"
    val = entry["mean"]
    std = entry.get("std")
    sign = "+" if val >= 0 else ""
    if std is None:
        return f"{sign}{val:.{digits}f}"
    return f"{sign}{val:.{digits}f} $\\pm$ {std:.{digits}f}"


def write_main_table(report: dict[str, Any], out: Path, run_dir_name: str) -> None:
    rows_tex = []
    rows_md = [
        "| Activation | Val loss | Δ vs GELU | Δ vs ReLU² | ms/step | Peak MB |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for act in ORDER:
        group = report["groups"].get(act)
        if not group:
            continue
        fvl = group["final_val_loss"]
        d_gelu = report["paired_deltas_vs_gelu"].get(act)
        d_relu = report.get("paired_deltas_vs_relu2", {}).get(act)
        mean_std = fmt_mean_std(fvl["mean"], fvl["std"])
        dg = fmt_delta(d_gelu)
        dr = fmt_delta(d_relu)
        ms = group["event_step_ms"]
        mem = group["peak_mem_allocated_mb"]
        rows_tex.append(
            f"{LATEX_SHORT[act]} & {mean_std} & {dg} & {dr} & "
            f"{ms['mean']:.2f} & {mem['mean']:.1f} \\\\"
        )
        rows_md.append(
            f"| {group['display']} (n={group['n_seeds']}) | {mean_std.replace('$\\pm$', '±')} | "
            f"{dg.replace('$\\pm$', '±')} | {dr.replace('$\\pm$', '±')} | "
            f"{ms['mean']:.2f} | {mem['mean']:.1f} |"
        )

    tex = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Activation & Final val loss & $\Delta$ vs GELU & $\Delta$ vs ReLU$^2$ & ms/step & Peak MB \\",
        r"\midrule",
        *rows_tex,
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{Matched 20M-token GPT pretraining results (mean $\pm$ sample std over 3 seeds). "
        rf"Lower loss is better; deltas are paired by seed. V1/V2/V3 abbreviate CrunchReLU variants, "
        rf"and V1$\times$0.4 is the scaled control. Source report: "
        rf"\texttt{{{run_dir_name.replace('_', chr(92) + '_')}}}/.}}",
        r"\label{tab:main-results}",
        r"\end{table}",
        "",
    ]
    (out / "main_results.tex").write_text("\n".join(tex), encoding="utf-8", newline="\n")
    (out / "main_results.md").write_text("\n".join(rows_md) + "\n", encoding="utf-8", newline="\n")


def write_per_seed_table(report: dict[str, Any], out: Path) -> None:
    rows = ["| Activation | Seed 1337 | Seed 1338 | Seed 1339 | Mean ± std |", "|---|---:|---:|---:|---:|"]
    tex_rows = []
    for act in ORDER:
        group = report["groups"].get(act)
        if not group:
            continue
        vals = group["final_val_loss"]["values"]
        seed_to_val = dict(zip(group["seeds"], vals))
        mean_std = fmt_mean_std(group["final_val_loss"]["mean"], group["final_val_loss"]["std"])
        cells = [f"{seed_to_val[s]:.5f}" if s in seed_to_val else "--" for s in (1337, 1338, 1339)]
        rows.append(
            f"| {group['display']} | {cells[0]} | {cells[1]} | {cells[2]} | {mean_std.replace('$\\pm$', '±')} |"
        )
        tex_rows.append(
            f"{LATEX_SHORT[act]} & {cells[0]} & {cells[1]} & {cells[2]} & {mean_std} \\\\"
        )
    tex = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Activation & Seed 1337 & Seed 1338 & Seed 1339 & Mean $\pm$ std \\",
        r"\midrule",
        *tex_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Per-seed final validation loss in nats per token (lower is better). "
        r"V1/V2/V3 abbreviate CrunchReLU variants.}",
        r"\label{tab:per-seed}",
        r"\end{table}",
        "",
    ]
    (out / "per_seed_results.tex").write_text("\n".join(tex), encoding="utf-8", newline="\n")
    (out / "per_seed_results.md").write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")


def write_learned_params_table(report: dict[str, Any], out: Path) -> None:
    lines_md = []
    tex_rows = []
    for act in ORDER:
        group = report["groups"].get(act)
        if not group or not group.get("learned_a_by_layer"):
            continue
        a = group["learned_a_by_layer"]["mean"]
        b = group["learned_b_by_layer"]["mean"]
        lines_md.append(
            f"- **{group['display']}**\n"
            f"  - a: [{', '.join(f'{v:+.3f}' for v in a)}]\n"
            f"  - b: [{', '.join(f'{v:+.3f}' for v in b)}]"
        )
        tex_rows.append(
            f"{LATEX_SHORT[act]} ($a$) & " + " & ".join(f"{v:+.2f}" for v in a) + r" \\"
        )
        tex_rows.append(
            r"\quad ($b$) & " + " & ".join(f"{v:+.2f}" for v in b) + r" \\"
        )
        tex_rows.append(r"\addlinespace")
    if tex_rows and tex_rows[-1] == r"\addlinespace":
        tex_rows.pop()
    tex = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Learned parameter & L0 & L1 & L2 & L3 & L4 & L5 \\",
        r"\midrule",
        *tex_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Final learned activation parameters by transformer block (mean over 3 seeds). "
        r"Both \texttt{a} and \texttt{b} are initialized at the value shown in the variant name "
        r"(V1, V1$\times$0.4: $a_0=0.5,b_0=0$; V2/V3: $a_0=0,b_0=0$).}",
        r"\label{tab:learned-params}",
        r"\end{table}",
        "",
    ]
    (out / "learned_params.tex").write_text("\n".join(tex), encoding="utf-8", newline="\n")
    (out / "learned_params.md").write_text("\n".join(lines_md) + "\n", encoding="utf-8", newline="\n")


def latest_verify_summary(results_root: Path, label: str) -> Path:
    matches = sorted(results_root.glob(f"*_verify_{label}/summary.json"))
    if not matches:
        raise FileNotFoundError(f"No verification summary found for {label} under {results_root}")
    return matches[-1]


def write_verification_table(verify_specs: list[tuple[str, str, Path]], out: Path) -> None:
    rows_md = [
        "| Activation | Gate | bf16 eager fwd+bwd (ms) | vs GELU | bf16 compile fwd+bwd (ms) | vs GELU |",
        "|---|---|---:|---:|---:|---:|",
    ]
    tex_rows = []
    for label, display, path in verify_specs:
        summary = json.loads(path.read_text(encoding="utf-8"))
        checks = summary["verification_checks"][label]
        passed = all(c["passed"] for c in checks)
        bench = summary["benchmarks"]

        def lookup(act: str, mode: str) -> float:
            for rec in bench:
                if (
                    rec["activation"] == act
                    and rec["mode"] == mode
                    and rec["dtype"] == "bfloat16"
                    and rec["phase"] == "fwd_bwd"
                ):
                    return float(rec["median_ms"])
            raise KeyError((act, mode))

        gelu_eager = lookup("GELU", "eager")
        gelu_compile = lookup("GELU", "compile")
        e = lookup(label, "eager")
        c = lookup(label, "compile")
        rows_md.append(
            f"| {display} | {'PASS' if passed else 'FAIL'} | {e:.3f} | {e / gelu_eager:.2f}x | "
            f"{c:.3f} | {c / gelu_compile:.2f}x |"
        )
        tex_rows.append(
            f"{display} & {'PASS' if passed else 'FAIL'} & {e:.3f} & {e / gelu_eager:.2f}$\\times$ & "
            f"{c:.3f} & {c / gelu_compile:.2f}$\\times$ \\\\"
        )
    tex = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Activation & Gate & Eager ms & vs GELU & Compile ms & vs GELU \\",
        r"\midrule",
        *tex_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Verification gate status and isolated bf16 forward+backward median latency "
        r"(shape $16\times256\times1024$, 25 warmup, 100 timed iterations, CUDA events). "
        r"Gate = gradcheck (fp64), range finiteness (fp32/bf16 over $[-100,100]$), and "
        r"\texttt{torch.compile(fullgraph=True)} forward/backward match in fp32/bf16. "
        r"Ratios use GELU measured in the same verification run; isolated latencies vary across runs. "
        r"Compile numbers are isolated activation latency, not full-model training step time.}",
        r"\label{tab:verification}",
        r"\end{table}",
        "",
    ]
    (out / "verification.tex").write_text("\n".join(tex), encoding="utf-8", newline="\n")
    (out / "verification.md").write_text("\n".join(rows_md) + "\n", encoding="utf-8", newline="\n")


def write_ablations_table(out: Path, results_root: Path) -> None:
    specs = [
        ("Pilot, GELU", "20261228_103024_llm_pilot_20m_1seed", "gelu_seed1337"),
        ("Pilot, CrunchReLU V1 (learned)", "20261228_103024_llm_pilot_20m_1seed", "crunchrelu_a0.5_b0_seed1337"),
        ("Pilot, CrunchReLU V1 (fixed)", "20261228_103024_llm_pilot_20m_1seed", "crunchrelu_fixed_a0.5_b0_seed1337"),
        ("Pilot, ReLU²", "20261228_103024_llm_pilot_20m_1seed", "relu2_seed1337"),
        ("V1 no CUDA kernel (pure PyTorch)", "20261228_103727_ablation_crunch_no_kernel", "crunchrelu_a0.5_b0_seed1337"),
        ("V1 init b=1.0", "20261228_103936_ablation_crunch_b1", "crunchrelu_a0.5_b1_seed1337"),
        ("V1 init b=0.1", "20261228_104110_ablation_crunch_b01", "crunchrelu_a0.5_b0.1_seed1337"),
        ("V2 learned (single seed)", "20261228_111407_llm_20m_v2_3seed", "crunchrelu_v2_a0_b0_seed1337"),
        ("V2 fixed (single-seed rerun)", "20261228_111026_llm_20m_v2_fixed_rerun_1seed", "crunchrelu_v2_fixed_a0_b0_seed1337"),
        ("V3 learned (single seed)", "20261228_113331_llm_20m_v3_screen_1seed", "crunchrelu_v3_a0_b0_seed1337"),
        ("V3 fixed (single seed)", "20261228_113331_llm_20m_v3_screen_1seed", "crunchrelu_v3_fixed_a0_b0_seed1337"),
    ]
    rows_md = ["| Run | Final val loss |", "|---|---:|"]
    tex_rows = []
    for label, run_name, sub in specs:
        summary_path = results_root / run_name / sub / "summary.json"
        if not summary_path.exists():
            rows_md.append(f"| {label} | n/a |")
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        val = summary["validation"]["final"]["val_loss"]
        rows_md.append(f"| {label} | {val:.5f} |")
        tex_rows.append(f"{label.replace('ReLU²', 'ReLU$^2$')} & {val:.5f} \\\\")
    tex = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lc}",
        r"\toprule",
        r"Run & Final val loss \\",
        r"\midrule",
        *tex_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Single-seed pilot and diagnostic ablations (seed 1337, 20M tokens unless noted). "
        r"The interrupted V2-fixed attempt is excluded; the completed rerun is reported.}",
        r"\label{tab:ablations}",
        r"\end{table}",
        "",
    ]
    (out / "ablations.tex").write_text("\n".join(tex), encoding="utf-8", newline="\n")
    (out / "ablations.md").write_text("\n".join(rows_md) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--shape-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=WORKSPACE_ROOT / "paper" / "manuscript" / "generated")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    report_dir = args.report_dir.resolve()
    report = json.loads((report_dir / "report.json").read_text(encoding="utf-8"))
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    figures = out / "figures"
    figures.mkdir(exist_ok=True)

    write_main_table(report, out, report_dir.name)
    write_per_seed_table(report, out)
    write_learned_params_table(report, out)

    verify_specs = [
        (
            "CubicCrunchReLU",
            "CrunchReLU V1",
            latest_verify_summary(DEFAULT_RESULTS, "CubicCrunchReLU"),
        ),
        (
            "CrunchReLUV2",
            "CrunchReLU V2",
            latest_verify_summary(DEFAULT_RESULTS, "CrunchReLUV2"),
        ),
        (
            "ScaledCrunchReLUV1",
            r"CrunchReLU V1$\times$0.4",
            latest_verify_summary(DEFAULT_RESULTS, "ScaledCrunchReLUV1"),
        ),
        (
            "CrunchReLUV3",
            "CrunchReLU V3",
            latest_verify_summary(DEFAULT_RESULTS, "CrunchReLUV3"),
        ),
    ]
    write_verification_table([spec for spec in verify_specs if spec[2].exists()], out)
    write_ablations_table(out, DEFAULT_RESULTS)

    for name in ("val_loss_curves.png", "final_val_loss.png", "learned_params_by_layer.png"):
        src = report_dir / name
        if src.exists():
            shutil.copy2(src, figures / name)
    for name in ("activation_shapes.png", "activation_derivatives.png"):
        src = args.shape_dir / name
        if src.exists():
            shutil.copy2(src, figures / name)

    meta = {
        "report_dir": report_dir.name,
        "shape_dir": args.shape_dir.name,
        "n_runs": report["n_runs"],
        "run_dirs": report["run_dirs"],
    }
    (out / "sources.json").write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")
    print(f"Wrote paper assets to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
