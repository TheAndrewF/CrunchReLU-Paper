"""Build tables, figures, and a small data summary for the fused-kernel paper.

The script reads only from the public experiment repository copy
(``CrunchReLU-Experiments/results``) and writes generated LaTeX tables and
figures into ``paper_fused_kernels/manuscript/``.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
if HERE.name == "manuscript":
    PAPER_DIR = HERE.parent
    WORKSPACE = PAPER_DIR.parent
else:
    # Archived copy in CrunchReLU-Paper/fused_kernels/: sibling experiment repo.
    PAPER_DIR = HERE
    WORKSPACE = HERE.parent.parent
RESULTS = WORKSPACE / "CrunchReLU-Experiments" / "results"
GEN = HERE / "generated"
FIG = HERE / "figures"
GEN.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

# Two-sided 95% Student-t critical values t_{0.975, df} for small df.
# The 20M/100M comparisons use three paired seeds (df=2); the 500M
# suite uses seven paired seeds (df=6) except for V2, which retains three.
TCRIT_95 = {
    1: 12.706204736432095,
    2: 4.302652729911275,
    3: 3.182446305284263,
    4: 2.7764451051977987,
    5: 2.5705818366147395,
    6: 2.4469118511449692,
    7: 2.3646242510102993,
    8: 2.3060041352041654,
    9: 2.2621571627409915,
    10: 2.228138851986273,
    11: 2.200985160082949,
    12: 2.1788128296634177,
    13: 2.1603686564610127,
    14: 2.1447866879169273,
    15: 2.131449545559323,
    16: 2.1199052992210112,
    17: 2.1098155778331806,
    18: 2.10092204024096,
    19: 2.093024054408263,
    20: 2.0859634472658364,
    21: 2.079613844727662,
    22: 2.0738730679040147,
    23: 2.0686576104190406,
    24: 2.0638985616280205,
    25: 2.059538552753294,
    26: 2.055529438642871,
    27: 2.0518305164802833,
    28: 2.048407141795244,
    29: 2.045229642132703,
    30: 2.0422724563012373,
}

PATHS = {
    "verify_v2": RESULTS / "fused/20261229_140843_verify_CrunchReLUV2",
    "verify_v3": RESULTS / "fused/20261229_140949_verify_CrunchReLUV3",
    "probe_pure": RESULTS / "non-fused/20261229_141240_probe_21m_scale_pure_torch",
    "probe_fused": RESULTS / "fused/20261229_141126_probe_21m_scale_fused_kernel",
    "r20_pure": RESULTS / "non-fused/20261228_131037_analysis_20m_3seed_canonical_final",
    "r20_fused": RESULTS / "fused/20261229_145413_analysis_20m_3seed_fused_kernel_canonical",
    "r100_pure": RESULTS / "non-fused/20261229_140007_analysis_100m_3seed_canonical_final",
    "r100_fused": RESULTS / "fused/20261229_175041_analysis_100m_3seed_fused_kernel_canonical",
    "r500_fused": RESULTS / "fused/20270101_103855_analysis_500m_21m_7seed_modal_linux_canonical",
}

DISPLAY = {
    "gelu": "GELU",
    "silu": "SiLU",
    "relu2": "ReLU\u00b2",
    "swiglu": "SwiGLU (gated MLP)",
    "crunchrelu": "V1 (learned)",
    "crunchrelu_fixed": "V1 (fixed)",
    "crunchrelu_v1_scaled": "V1\u00d70.4 (learned)",
    "crunchrelu_v2": "V2 (learned)",
    "crunchrelu_v2_fixed": "V2 (fixed, pure PyTorch)",
    "crunchrelu_v3": "V3 (learned)",
    "crunchrelu_v3_fixed": "V3 (fixed, pure PyTorch)",
}
CORE = ["gelu", "relu2", "crunchrelu", "crunchrelu_v2", "crunchrelu_v3"]
PROBE_KEYS = ["gelu", "relu2", "crunchrelu_v2", "crunchrelu_v3"]
PROBE_DIRS = {
    "gelu": "gelu_seed1337",
    "relu2": "relu2_seed1337",
    "crunchrelu_v2": "crunchrelu_v2_a0_b0_seed1337",
    "crunchrelu_v3": "crunchrelu_v3_a0_b0_seed1337",
}
COLORS = {
    "gelu": "#6b6b6b",
    "relu2": "#2ca02c",
    "swiglu": "#8c6bb1",
    "crunchrelu": "#9467bd",
    "crunchrelu_v1_scaled": "#8c564b",
    "crunchrelu_v2": "#1f77b4",
    "crunchrelu_v3": "#d95f02",
}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def fnum(x, digits=2):
    return f"{x:.{digits}f}"


def fcomma(x, digits=0):
    return f"{x:,.{digits}f}"


def fsign(x, digits=5):
    return f"{x:+.{digits}f}"


MINUS = "\u2212"
PM = " \u00b1 "
DELTA = "\u0394"


def fsigned(x, digits=5):
    """Signed decimal with a Unicode minus sign for text-mode tables."""
    return fsign(x, digits).replace("-", MINUS)


def fci(lo, hi, digits=5):
    return f"[{fsigned(lo, digits)}, {fsigned(hi, digits)}]"


def fpm(m, s, digits):
    return f"{m:.{digits}f}{PM}{s:.{digits}f}"


def fpms(m, s, digits):
    return f"{fsigned(m, digits)}{PM}{s:.{digits}f}"


def paired_stats(deltas):
    n = len(deltas)
    if n < 2:
        raise ValueError("Paired intervals require at least two pairs.")
    df = n - 1
    if df not in TCRIT_95:
        raise ValueError(f"No stored t critical value for df={df}.")
    m = statistics.fmean(deltas)
    sd = statistics.stdev(deltas)
    half = TCRIT_95[df] * sd / math.sqrt(n)
    return {
        "n_pairs": n,
        "mean": m,
        "std": sd,
        "ci95_low": m - half,
        "ci95_high": m + half,
        "ci95_excludes_zero": (m - half) > 0 or (m + half) < 0,
    }


def paired_between_groups(report, first, second):
    """Paired final-val-loss difference between two reported groups.

    Seeds are matched by value so groups with different seed counts (for
    example 7-seed V3 versus 3-seed V2) are compared only where both exist.
    """
    first_group = report["groups"][first]
    second_group = report["groups"][second]
    first_by_seed = dict(
        zip(first_group["seeds"], first_group["final_val_loss"]["values"])
    )
    second_by_seed = dict(
        zip(second_group["seeds"], second_group["final_val_loss"]["values"])
    )
    seeds = sorted(set(first_by_seed) & set(second_by_seed))
    deltas = [first_by_seed[seed] - second_by_seed[seed] for seed in seeds]
    out = paired_stats(deltas)
    out["seeds"] = seeds
    out["deltas"] = deltas
    return out


def write_tex(name: str, text: str):
    (GEN / name).write_text(text, encoding="utf-8", newline="\n")


def load_probe(base: Path):
    out = {}
    for key, sub in PROBE_DIRS.items():
        d = base / sub
        summary = load_json(d / "summary.json")
        with (d / "metrics.csv").open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        steady = rows[1:] if len(rows) > 1 else rows
        step = statistics.fmean(float(r["step_ms_event_mean"]) for r in steady)
        tps = statistics.fmean(float(r["tokens_per_sec_event"]) for r in steady)
        out[key] = {
            "loss": summary["validation"]["final"]["val_loss"],
            "wall_s": summary["training"]["total_wall_s"],
            "wall_tps": summary["training"]["wall_tokens_per_sec"],
            "step_ms": step,
            "event_tps": tps,
            "peak_mb": summary["training"]["peak_mem_allocated_mb"],
        }
    return out


def build_verification_table():
    rows = []
    for run, key, display in [
        ("verify_v2", "CrunchReLUV2", "CrunchReLU V2"),
        ("verify_v3", "CrunchReLUV3", "CrunchReLU V3"),
    ]:
        d = load_json(PATHS[run] / "summary.json")
        checks = {c["name"]: c["passed"] for c in d["verification_checks"][key]}
        wanted = [
            "gradcheck_float64",
            "range_finiteness_float32",
            "range_finiteness_bfloat16",
            "torch_compile_fullgraph_float32",
            "torch_compile_fullgraph_bfloat16",
        ]
        cells = [r"\texttt{Pass}" if checks.get(w) else r"\texttt{FAIL}" for w in wanted]
        rows.append(f"{display} & " + " & ".join(cells) + r" \\")
    tex = r"""\begin{table}[t]
\centering
\small
\caption{Verification gate results for the fused V2 and V3 paths. Each entry is the outcome of the corresponding check. Float64 gradcheck uses the pure-PyTorch fallback. The fp32 and bf16 range-finiteness checks exercise the eager CUDA path for V2/V3. The full-graph compile checks run the compiled fallback and compare it with eager execution (fused for V2/V3) in the same dtype.}
\label{tab:verification}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccccc}
\toprule
 & & \multicolumn{2}{c}{Range finiteness} & \multicolumn{2}{c}{Full-graph compile} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Variant & Gradcheck fp64 & fp32 & bf16 & fp32 & bf16 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write_tex("verification.tex", tex)


def build_isolated_table():
    all_rows = []
    for run, target, gate_label in [
        ("verify_v2", "CrunchReLUV2", "V2 gate"),
        ("verify_v3", "CrunchReLUV3", "V3 gate"),
    ]:
        d = load_json(PATHS[run] / "summary.json")
        benches = d["benchmarks"]
        lookup = {}
        for b in benches:
            if b["dtype"] == "bfloat16":
                lookup[(b["activation"], b["phase"], b["mode"])] = b
        gelu_sum = lookup[("GELU", "fwd_bwd", "eager")]["median_ms"]
        gelu_comp = lookup[("GELU", "fwd_bwd", "compile")]["median_ms"]
        for act, label in [("GELU", "GELU"), ("SiLU", "SiLU"), (target, gate_label.replace(" gate", ""))]:
            if act == target:
                label = "CrunchReLU " + ("V2" if act == "CrunchReLUV2" else "V3")
            fwd = lookup[(act, "fwd", "eager")]["median_ms"]
            fwd_bwd = lookup[(act, "fwd_bwd", "eager")]["median_ms"]
            comp = lookup[(act, "fwd_bwd", "compile")]["median_ms"]
            all_rows.append(
                f"{gate_label} & {label} & {fwd:.3f} & {fwd_bwd:.3f} & "
                f"{fwd_bwd / gelu_sum:.2f}\u00d7 & {comp:.3f} & {comp / gelu_comp:.2f}\u00d7 \\\\"
            )
    tex = r"""\begin{table}[t]
\centering
\small
\caption{Isolated activation latency in bfloat16 on a 64×512×2048 tensor, measured with warmup and CUDA events. ``Eager fwd+bwd'' uses the Triton path for V2/V3; ``compile fwd+bwd'' uses \texttt{torch.compile(fullgraph=True)}, which traces the pure-PyTorch fallback. Ratios compare median latency with the same run's GELU measurement. The two gate runs have separate GELU anchors, so ratios are comparable within, not across, runs.}
\label{tab:isolated}
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{llccccc}
\toprule
 & & Eager & Eager & Ratio vs & Compile & Ratio vs \\
Gate run & Activation & fwd (ms) & fwd+bwd (ms) & GELU & fwd+bwd (ms) & GELU \\
\midrule
""" + "\n".join(all_rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write_tex("isolated.tex", tex)


def build_probe_table(probe_pure, probe_fused):
    rows = []
    for key in PROBE_KEYS:
        for path_label, data in [("Kernel disabled", probe_pure[key]), ("Kernel enabled", probe_fused[key])]:
            rows.append(
                f"{DISPLAY[key]} & {path_label} & {data['wall_s']:.2f} & {data['step_ms']:.2f} & "
                f"{data['event_tps']:,.0f} & {data['peak_mb']:.1f} & {data['loss']:.5f} \\\\"
            )
    tex = r"""\begin{table}[t]
\centering
\small
\caption{Matched 1M-token probe (seed 1337, 20,946,836-parameter GPT, 123 steps, 1,007,616 tokens seen). ``Kernel disabled'' and ``Kernel enabled'' refer to the harness flag; the flag changes only V2/V3, which run in pure PyTorch when disabled and through the fused Triton path when enabled. GELU and ReLU² are unaffected controls. Step time and event throughput use the steady-state logged interval; wall time covers the full run. The control rows are independent reruns and therefore also expose ordinary run-to-run variation.}
\label{tab:probe}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llrrrrr}
\toprule
Activation & Execution & Wall (s) & Step (ms) & Event tok/s & Peak (MB) & Final val loss \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write_tex("probe.tex", tex)


def build_20m_table():
    r = load_json(PATHS["r20_fused"] / "report.json")
    rows = []
    for key in [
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
    ]:
        g = r["groups"][key]
        loss = g["final_val_loss"]
        step = g["event_step_ms"]
        peak = g["peak_mem_allocated_mb"]
        if key == "gelu":
            delta = "--"
        else:
            d = r["paired_deltas_vs_gelu"][key]
            delta = fpms(d["mean"], d["std"], 5)
        rows.append(
            f"{DISPLAY[key]} & {fpm(loss['mean'], loss['std'], 5)} & {delta} & "
            f"{fpm(step['mean'], step['std'], 2)} & "
            f"{fpm(peak['mean'], peak['std'], 1)} \\\\"
        )
    tex = r"""\begin{table}[t]
\centering
\footnotesize
\caption{Fused-kernel 20M-token 3-seed suite (6,884,620-parameter GPT, 30 completed runs, seeds 1337--1339; mean ± sample std). Learned V2 and V3 use the new fused Triton path. All other activations use their pre-existing execution paths; the fixed V2/V3 controls remain pure PyTorch and are marked accordingly. Lower loss is better.}
\label{tab:fused-20m}
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lrrrr}
\toprule
Activation & Final val loss & Δ vs GELU & Step (ms) & Peak (MB) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write_tex("fused_20m.tex", tex)


def build_100m_table(r100_pure, r100_fused):
    rows = []
    for key in CORE:
        p = r100_pure["groups"][key]
        f = r100_fused["groups"][key]
        lp, lf = p["final_val_loss"]["mean"], f["final_val_loss"]["mean"]
        sp, sf = p["event_step_ms"]["mean"], f["event_step_ms"]["mean"]
        mp, mf = p["peak_mem_allocated_mb"]["mean"], f["peak_mem_allocated_mb"]["mean"]
        rows.append(
            f"{DISPLAY[key]} & {lp:.4f} & {lf:.4f} & {sp:.2f} & {sf:.2f} & "
            f"{mp:.1f} & {mf:.1f} & {fsigned(lf - lp, 4)} \\\\"
        )
    tex = r"""\begin{table}[t]
\centering
\small
\caption{100M-token 3-seed comparison between the original non-fused track and the fused-kernel track (20,946,836-parameter GPT, 100,007,936 tokens seen, seeds 1337--1339). Entries are means over three seeds; the last column is fused minus non-fused final validation loss. For GELU, ReLU², and V1 the two columns are independent reruns of pre-existing execution paths; V1 uses its package CUDA path in both archived tracks, not the new fused V2/V3 kernels. For V2 and V3 the rerun changes the execution path.}
\label{tab:fused-100m}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccccccc}
\toprule
 & \multicolumn{2}{c}{Val loss} & \multicolumn{2}{c}{Step (ms)} & \multicolumn{2}{c}{Peak (MB)} & Δ loss \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-8}
Activation & non-fused & fused & non-fused & fused & non-fused & fused & fused − non-fused \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write_tex("fused_100m.tex", tex)


def build_500m_table(r500):
    labels = {
        "gelu": "GELU",
        "relu2": "ReLU²",
        "swiglu": "SwiGLU (gated MLP)",
        "crunchrelu_v2": "V2 (learned, fused)",
        "crunchrelu_v3": "V3 (learned, fused)",
    }
    rows = []
    for key in ["gelu", "relu2", "swiglu", "crunchrelu_v2", "crunchrelu_v3"]:
        g = r500["groups"][key]
        loss = g["final_val_loss"]
        step = g["event_step_ms"]
        peak = g["peak_mem_allocated_mb"]
        if key == "gelu":
            delta = "--"
        else:
            d = r500["paired_deltas_vs_gelu"][key]
            delta = fpms(d["mean"], d["std"], 5)
        rows.append(
            f"{labels[key]} & {g['n_seeds']} & {fpm(loss['mean'], loss['std'], 5)} & {delta} & "
            f"{fpm(step['mean'], step['std'], 2)} & "
            f"{fpm(peak['mean'], peak['std'], 1)} \\\\"
        )
    tex = r"""\begin{table}[t]
\centering
\footnotesize
\caption{500M-token suite on Modal L40S (20,946,836-parameter GPT, 500,006,912 tokens processed; mean ± sample std). GELU, ReLU², SwiGLU, and V3 use seven seeds (1337--1343); V2 uses three seeds (1337--1339). Learned V2 and V3 use the fused Triton path; GELU and ReLU² use the standard two-matrix MLP. SwiGLU is a parameter-matched gated-MLP architectural baseline (hidden width 1024, three projections), not a pointwise activation. Δ vs GELU is the paired per-seed mean ± std over matching seeds. The TinyStories train split contains 467,079,077 unique tokens; the harness samples contiguous chunks with replacement, so the 500M budget is not a single pass over 500M unique tokens. Absolute timings are specific to this GPU/stack and are not comparable to the RTX 5060 Ti runs.}
\label{tab:fused-500m}
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lrrrrr}
\toprule
Activation & Seeds & Final val loss & Δ vs GELU & Step (ms) & Peak (MB) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write_tex("fused_500m.tex", tex)


def build_paired_500m_table(r500):
    comparisons = [
        ("relu2_minus_gelu", "ReLU² − GELU", paired_between_groups(r500, "relu2", "gelu")),
        ("swiglu_minus_gelu", "SwiGLU − GELU", paired_between_groups(r500, "swiglu", "gelu")),
        ("swiglu_minus_relu2", "SwiGLU − ReLU²", paired_between_groups(r500, "swiglu", "relu2")),
        ("v2_minus_gelu", "V2 (learned) − GELU", paired_between_groups(r500, "crunchrelu_v2", "gelu")),
        ("v2_minus_relu2", "V2 (learned) − ReLU²", paired_between_groups(r500, "crunchrelu_v2", "relu2")),
        ("v3_minus_swiglu", "V3 (learned) − SwiGLU", paired_between_groups(r500, "crunchrelu_v3", "swiglu")),
        ("v3_minus_gelu", "V3 (learned) − GELU", paired_between_groups(r500, "crunchrelu_v3", "gelu")),
        ("v3_minus_relu2", "V3 (learned) − ReLU²", paired_between_groups(r500, "crunchrelu_v3", "relu2")),
    ]
    rows = []
    for _key, label, d in comparisons:
        rows.append(
            f"{label} & {d['n_pairs']} & {fpms(d['mean'], d['std'], 5)} & "
            f"{fci(d['ci95_low'], d['ci95_high'])} & "
            f"{'Yes' if d['ci95_excludes_zero'] else 'No'} \\\\"
        )
    tex = r"""\begin{table}[t]
\centering
\small
\caption{Paired final-validation-loss comparisons within the 500M-token L40S suite, with two-sided 95\% Student-\textit{t} intervals. Seven paired seeds (1337--1343) are used except for comparisons involving V2, which use its three seeds (1337--1339). Negative values favor the first-named method. SwiGLU is a parameter-matched gated-MLP architectural baseline, not a pointwise activation. Under the pre-declared decision rule (primary V3−SwiGLU; secondary V3−GELU and V3−ReLU²; superiority requires a negative mean difference and a 95\% interval excluding zero), all three V3 differences are negative and exclude zero, while the SwiGLU, GELU, and ReLU² pairwise intervals include zero. This is a scoped result for this suite, not a universal ranking.}
\label{tab:paired-500m}
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lrrcc}
\toprule
Comparison & Pairs & Δ mean ± std & 95\% CI & Excludes 0 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write_tex("paired_500m.tex", tex)
    return {key: d for key, _label, d in comparisons}


def build_path_delta_table(r20_pure, r20_fused, r100_pure, r100_fused):
    rows = []
    for budget, pure, fused in [("20M", r20_pure, r20_fused), ("100M", r100_pure, r100_fused)]:
        for key in CORE:
            vp = pure["groups"][key]["final_val_loss"]["values"]
            vf = fused["groups"][key]["final_val_loss"]["values"]
            d = paired_stats([a - b for a, b in zip(vf, vp)])
            rows.append(
                f"{budget} & {DISPLAY[key]} & {pure['groups'][key]['final_val_loss']['mean']:.5f} & "
                f"{fused['groups'][key]['final_val_loss']['mean']:.5f} & "
                f"{fsigned(d['mean'], 5)} & {fci(d['ci95_low'], d['ci95_high'])} \\\\"
            )
    tex = r"""\begin{table}[t]
\centering
\small
\caption{Paired fused-minus-original final validation-loss differences for the five core activations, with two-sided 95\% Student-\textit{t} intervals over three paired seeds. ``Original'' is the non-fused track, which uses pure PyTorch for V2/V3 and pre-existing paths for the other activations (including V1's package CUDA path); ``fused'' is the kernel-track rerun. Tracks are compared only by seed. These are path-stability checks, not evidence that one path learns a better activation.}
\label{tab:path-deltas}
\setlength{\tabcolsep}{5pt}
\begin{tabular}{llrrrc}
\toprule
Budget & Activation & Original loss & Fused loss & Δ & 95\% CI \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write_tex("path_deltas.tex", tex)


def build_paired_fused_table(r20_fused, r100_fused):
    rows = []
    for budget, r in [("20M", r20_fused), ("100M", r100_fused)]:
        for key in ["crunchrelu_v2", "crunchrelu_v3"]:
            for base, label, table_key in [
                ("gelu", "GELU", "paired_deltas_vs_gelu"),
                ("relu2", "ReLU²", "paired_deltas_vs_relu2"),
            ]:
                d = r[table_key][key]
                comp = f"{DISPLAY[key]} − {label}".replace(" (learned)", "")
                rows.append(
                    f"{budget} & {comp} & {fpms(d['mean'], d['std'], 5)} & "
                    f"{fci(d['ci95_low'], d['ci95_high'])} & "
                    f"{'Yes' if d['ci95_excludes_zero'] else 'No'} \\\\"
                )
    tex = r"""\begin{table}[t]
\centering
\small
\caption{Paired final-validation-loss comparisons within the fused-kernel tracks, with two-sided 95\% Student-\textit{t} intervals over three seeds. Negative values favor the CrunchReLU variant. The borderline V3 intervals differ between the 20M and 100M settings and should not be read as a universal activation ranking.}
\label{tab:paired-fused}
\setlength{\tabcolsep}{5pt}
\begin{tabular}{llrcc}
\toprule
Budget & Comparison & Δ mean ± std & 95\% CI & Excludes 0 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write_tex("paired_fused.tex", tex)


def build_per_seed_100m_table(r100_pure, r100_fused):
    rows = []
    for key in CORE:
        gp = r100_pure["groups"][key]
        gf = r100_fused["groups"][key]
        for seed, vp, vf in zip(gp["seeds"], gp["final_val_loss"]["values"], gf["final_val_loss"]["values"]):
            rows.append(f"{DISPLAY[key]} & {seed} & {vp:.5f} & {vf:.5f} & {fsigned(vf - vp, 5)} \\\\")
    tex = r"""\begin{table}[H]
\centering
\small
\caption{Per-seed final validation losses for the 100M-token comparison. The difference is fused minus non-fused.}
\label{tab:per-seed-100m}
\setlength{\tabcolsep}{6pt}
\begin{tabular}{lrrrr}
\toprule
Activation & Seed & Non-fused loss & Fused loss & Δ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write_tex("per_seed_100m.tex", tex)


def _activation_curves():
    x = np.linspace(-3.0, 3.0, 1601)
    xc = np.clip(x, -1.0, 1.0)

    def v2(x, a=0.0, b=0.0):
        c3, c2, c1, c0 = a / 4.0, (1.0 - a) / 4.0, 0.5 - a / 4.0, (1.0 + a) / 4.0
        mid = ((c3 * xc + c2) * xc + c1) * xc + c0
        return np.where(x > 1.0, x, np.where(x < -1.0, b * (x + 1.0), mid))

    def v3(x, a=0.0, b=0.0):
        c3, c2, c1, c0 = (1.0 + a) / 4.0, 0.5 - a / 4.0, 0.25 - a / 4.0, a / 4.0
        mid = ((c3 * xc + c2) * xc + c1) * xc + c0
        return np.where(x > 1.0, x * x, np.where(x < -1.0, b * (x + 1.0), mid))

    def v2d(x, a=0.0, b=0.0):
        mid = 0.75 * a * x * x + 0.5 * (1.0 - a) * x + (0.5 - 0.25 * a)
        return np.where(x > 1.0, 1.0, np.where(x < -1.0, b, mid))

    def v3d(x, a=0.0, b=0.0):
        mid = 0.75 * (1.0 + a) * x * x + (1.0 - 0.5 * a) * x + (0.25 - 0.25 * a)
        return np.where(x > 1.0, 2.0 * x, np.where(x < -1.0, b, mid))

    gelu = 0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))
    gelud = 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0))) + x * np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
    relu2 = np.where(x > 0, x * x, 0.0)
    relu2d = np.where(x > 0, 2.0 * x, 0.0)
    return x, gelu, gelud, relu2, relu2d, v2(x), v2d(x), v3(x), v3d(x)


def build_activation_figure():
    x, gelu, gelud, relu2, relu2d, y2, d2, y3, d3 = _activation_curves()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.75), constrained_layout=True)
    ax = axes[0]
    ax.plot(x, gelu, color="#6b6b6b", lw=1.8, label="GELU")
    ax.plot(x, relu2, color="#2ca02c", lw=1.8, label=r"ReLU$^2$")
    ax.plot(x, y2, color=COLORS["crunchrelu_v2"], lw=2.0, label="CrunchReLU V2")
    ax.plot(x, y3, color=COLORS["crunchrelu_v3"], lw=2.0, label="CrunchReLU V3")
    ax.axvline(-1, color="0.75", lw=0.8, ls="--")
    ax.axvline(1, color="0.75", lw=0.8, ls="--")
    ax.axhline(0, color="0.85", lw=0.8)
    ax.set_xlim(-3, 3)
    ax.set_ylim(-0.7, 4.5)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$f(x)$")
    ax.set_title("Activation values at default $(a,b)=(0,0)$", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax.grid(alpha=0.2)

    ax = axes[1]
    ax.plot(x, gelud, color="#6b6b6b", lw=1.8, label="GELU")
    ax.plot(x, relu2d, color="#2ca02c", lw=1.8, label=r"ReLU$^2$")
    ax.plot(x, d2, color=COLORS["crunchrelu_v2"], lw=2.0, label="CrunchReLU V2")
    ax.plot(x, d3, color=COLORS["crunchrelu_v3"], lw=2.0, label="CrunchReLU V3")
    ax.axvline(-1, color="0.75", lw=0.8, ls="--")
    ax.axvline(1, color="0.75", lw=0.8, ls="--")
    ax.axhline(0, color="0.85", lw=0.8)
    ax.set_xlim(-3, 3)
    ax.set_ylim(-1.5, 4.5)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$f'(x)$")
    ax.set_title("Derivatives at default $(a,b)=(0,0)$", fontsize=10)
    ax.grid(alpha=0.2)
    fig.savefig(FIG / "activation_functions.png", dpi=300)
    plt.close(fig)


def build_efficiency_100m_figure(r100_pure, r100_fused):
    keys = CORE
    labels = ["GELU", r"ReLU$^2$", "V1", "V2", "V3"]
    x = np.arange(len(keys))
    width = 0.36
    step_p = [r100_pure["groups"][k]["event_step_ms"]["mean"] for k in keys]
    step_f = [r100_fused["groups"][k]["event_step_ms"]["mean"] for k in keys]
    mem_p = [r100_pure["groups"][k]["peak_mem_allocated_mb"]["mean"] for k in keys]
    mem_f = [r100_fused["groups"][k]["peak_mem_allocated_mb"]["mean"] for k in keys]

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), constrained_layout=True)
    ax = axes[0]
    ax.bar(x - width / 2, step_p, width, color="#c9d6e8", edgecolor="#6d85a8", label="Non-fused 100M")
    ax.bar(x + width / 2, step_f, width, color="#2b6cb0", edgecolor="#1b4c82", label="Fused-kernel 100M")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Step time (ms)")
    ax.set_title("Step time at 100M tokens", fontsize=10)
    ax.set_ylim(0, 125)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    for i in (3, 4):
        ax.text(x[i] + width / 2, max(step_p[i], step_f[i]) + 3.0, f"{step_p[i]/step_f[i]:.2f}$\\times$", ha="center", fontsize=7.5, color="#1b4c82")

    ax = axes[1]
    ax.bar(x - width / 2, mem_p, width, color="#ead9c4", edgecolor="#a68a64", label="Non-fused 100M")
    ax.bar(x + width / 2, mem_f, width, color="#c97b2c", edgecolor="#8d5316", label="Fused-kernel 100M")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Peak allocated memory (MB)")
    ax.set_title("Peak memory at 100M tokens", fontsize=10)
    ax.set_ylim(0, 4100)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.savefig(FIG / "efficiency_100m.png", dpi=300)
    plt.close(fig)


def build_efficiency_500m_figure(r500):
    keys = ["gelu", "relu2", "swiglu", "crunchrelu_v2", "crunchrelu_v3"]
    labels = ["GELU", r"ReLU$^2$", "SwiGLU\n(gated)", "V2\n(fused)", "V3\n(fused)"]
    colors = [
        COLORS["gelu"],
        COLORS["relu2"],
        COLORS["swiglu"],
        COLORS["crunchrelu_v2"],
        COLORS["crunchrelu_v3"],
    ]
    step = [r500["groups"][k]["event_step_ms"]["mean"] for k in keys]
    step_sd = [r500["groups"][k]["event_step_ms"]["std"] for k in keys]
    mem = [r500["groups"][k]["peak_mem_allocated_mb"]["mean"] for k in keys]
    mem_sd = [r500["groups"][k]["peak_mem_allocated_mb"]["std"] for k in keys]
    x = np.arange(len(keys))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), constrained_layout=True)
    panels = [
        (axes[0], step, step_sd, "Step time (ms)", "Step time at 500M tokens (L40S)", 28.0, "{:.2f}"),
        (axes[1], mem, mem_sd, "Peak allocated memory (MB)", "Peak memory at 500M tokens (L40S)", 3000.0, "{:,.1f}"),
    ]
    for ax, means, sds, ylabel, title, ymax, fmt in panels:
        bars = ax.bar(
            x,
            means,
            0.62,
            yerr=sds,
            capsize=2.5,
            color=colors,
            edgecolor="#333333",
            linewidth=0.5,
        )
        bars[2].set_hatch("//")
        for i, m in enumerate(means):
            ax.text(x[i], means[i] + sds[i] + ymax * 0.025, fmt.format(m), ha="center", va="bottom", fontsize=7.2)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.6)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, ymax)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.savefig(FIG / "efficiency_500m.png", dpi=300)
    plt.close(fig)


def build_efficiency_scaling_figure(probe_pure, probe_fused, r20_pure, r20_fused, r100_pure, r100_fused):
    budgets = ["1M\nprobe", "20M\n3 seeds", "100M\n3 seeds"]
    speedups = {
        "V2": [
            probe_pure["crunchrelu_v2"]["step_ms"] / probe_fused["crunchrelu_v2"]["step_ms"],
            r20_pure["groups"]["crunchrelu_v2"]["event_step_ms"]["mean"] / r20_fused["groups"]["crunchrelu_v2"]["event_step_ms"]["mean"],
            r100_pure["groups"]["crunchrelu_v2"]["event_step_ms"]["mean"] / r100_fused["groups"]["crunchrelu_v2"]["event_step_ms"]["mean"],
        ],
        "V3": [
            probe_pure["crunchrelu_v3"]["step_ms"] / probe_fused["crunchrelu_v3"]["step_ms"],
            r20_pure["groups"]["crunchrelu_v3"]["event_step_ms"]["mean"] / r20_fused["groups"]["crunchrelu_v3"]["event_step_ms"]["mean"],
            r100_pure["groups"]["crunchrelu_v3"]["event_step_ms"]["mean"] / r100_fused["groups"]["crunchrelu_v3"]["event_step_ms"]["mean"],
        ],
    }
    mem = {
        "V2 non-fused": [
            probe_pure["crunchrelu_v2"]["peak_mb"] / 1024,
            r20_pure["groups"]["crunchrelu_v2"]["peak_mem_allocated_mb"]["mean"] / 1024,
            r100_pure["groups"]["crunchrelu_v2"]["peak_mem_allocated_mb"]["mean"] / 1024,
        ],
        "V2 fused": [
            probe_fused["crunchrelu_v2"]["peak_mb"] / 1024,
            r20_fused["groups"]["crunchrelu_v2"]["peak_mem_allocated_mb"]["mean"] / 1024,
            r100_fused["groups"]["crunchrelu_v2"]["peak_mem_allocated_mb"]["mean"] / 1024,
        ],
        "V3 non-fused": [
            probe_pure["crunchrelu_v3"]["peak_mb"] / 1024,
            r20_pure["groups"]["crunchrelu_v3"]["peak_mem_allocated_mb"]["mean"] / 1024,
            r100_pure["groups"]["crunchrelu_v3"]["peak_mem_allocated_mb"]["mean"] / 1024,
        ],
        "V3 fused": [
            probe_fused["crunchrelu_v3"]["peak_mb"] / 1024,
            r20_fused["groups"]["crunchrelu_v3"]["peak_mem_allocated_mb"]["mean"] / 1024,
            r100_fused["groups"]["crunchrelu_v3"]["peak_mem_allocated_mb"]["mean"] / 1024,
        ],
    }
    x = np.arange(len(budgets))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.85), constrained_layout=True)
    ax = axes[0]
    ax.bar(x - width / 2, speedups["V2"], width, color=COLORS["crunchrelu_v2"], label="V2")
    ax.bar(x + width / 2, speedups["V3"], width, color=COLORS["crunchrelu_v3"], label="V3")
    ax.axhline(1.0, color="0.4", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(budgets)
    ax.set_ylabel("Step-time speedup (×)")
    ax.set_ylim(0, 3.0)
    ax.set_title("Step-time speedup", fontsize=10)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", ncol=2)
    for i in range(len(budgets)):
        ax.text(x[i] - width / 2, speedups["V2"][i] + 0.06, f"{speedups['V2'][i]:.2f}", ha="center", fontsize=6.8)
        ax.text(x[i] + width / 2, speedups["V3"][i] + 0.06, f"{speedups['V3'][i]:.2f}", ha="center", fontsize=6.8)

    ax = axes[1]
    styles = {
        "V2 non-fused": (COLORS["crunchrelu_v2"], "--", "o"),
        "V2 fused": (COLORS["crunchrelu_v2"], "-", "o"),
        "V3 non-fused": (COLORS["crunchrelu_v3"], "--", "s"),
        "V3 fused": (COLORS["crunchrelu_v3"], "-", "s"),
    }
    for label, vals in mem.items():
        color, ls, marker = styles[label]
        ax.plot(x, vals, color=color, ls=ls, marker=marker, ms=4, lw=1.5, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(budgets)
    ax.set_ylabel("Peak allocated memory (GB)")
    ax.set_ylim(0, 3.7)
    ax.set_title("Peak allocated memory", fontsize=10)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(fontsize=6.5, frameon=False, ncol=2, loc="lower left")
    fig.savefig(FIG / "efficiency_scaling.png", dpi=300)
    plt.close(fig)


def build_loss_stability_figure(r20_pure, r20_fused, r100_pure, r100_fused):
    panels = [
        ("20M-token suite", r20_pure, r20_fused, (-0.025, 0.025), 0.0025),
        ("100M-token suite", r100_pure, r100_fused, (-0.010, 0.010), 0.001),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8), constrained_layout=True)
    for ax, (title, pure, fused, xlim, tick) in zip(axes, panels):
        labels = ["GELU", r"ReLU$^2$", "V1", "V2", "V3"]
        y = np.arange(len(CORE))[::-1]
        for yi, key in zip(y, CORE):
            vp = pure["groups"][key]["final_val_loss"]["values"]
            vf = fused["groups"][key]["final_val_loss"]["values"]
            deltas = [a - b for a, b in zip(vf, vp)]
            d = paired_stats(deltas)
            color = COLORS.get(key, "#7a7a7a")
            ax.scatter(deltas, [yi] * len(deltas), s=14, color=color, alpha=0.35, zorder=2)
            ax.errorbar(d["mean"], yi, xerr=[[d["mean"] - d["ci95_low"]], [d["ci95_high"] - d["mean"]]], fmt="D", color=color, ecolor=color, ms=4.5, lw=1.2, capsize=2.5, zorder=3)
        ax.axvline(0, color="0.3", lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_xlim(*xlim)
        ax.set_xlabel(r"Fused $-$ non-fused final val loss (nats/token)")
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", alpha=0.2)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.3f}" if abs(v) >= tick / 2 else "0"))
    fig.savefig(FIG / "loss_stability.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


CURVE_DISPLAY = {
    "gelu": "GELU",
    "silu": "SiLU",
    "relu2": "ReLU\u00b2",
    "swiglu": "SwiGLU (gated MLP)",
    "crunchrelu": "CrunchReLU V1 (learned)",
    "crunchrelu_fixed": "CrunchReLU V1 (fixed)",
    "crunchrelu_v1_scaled": "CrunchReLU V1 \u00d70.4 (learned)",
    "crunchrelu_v2": "CrunchReLU V2 (learned)",
    "crunchrelu_v2_fixed": "CrunchReLU V2 (fixed)",
    "crunchrelu_v3": "CrunchReLU V3 (learned)",
    "crunchrelu_v3_fixed": "CrunchReLU V3 (fixed)",
}
CURVE_COLORS = {
    "gelu": "#1f77b4",
    "silu": "#ff7f0e",
    "relu2": "#2ca02c",
    "swiglu": "#c5b0d5",
    "crunchrelu": "#d62728",
    "crunchrelu_fixed": "#9467bd",
    "crunchrelu_v1_scaled": "#8c564b",
    "crunchrelu_v2": "#17becf",
    "crunchrelu_v2_fixed": "#e377c2",
    "crunchrelu_v3": "#bcbd22",
    "crunchrelu_v3_fixed": "#7f7f7f",
}
CURVE_MARKERS = {
    "gelu": "o",
    "silu": "s",
    "relu2": "^",
    "swiglu": "p",
    "crunchrelu": "D",
    "crunchrelu_fixed": "v",
    "crunchrelu_v1_scaled": "P",
    "crunchrelu_v2": "X",
    "crunchrelu_v2_fixed": "*",
    "crunchrelu_v3": "d",
    "crunchrelu_v3_fixed": "h",
}


def build_val_loss_curve_figure(report_dir, out_name):
    """Validation-loss curves with a compact framed legend inside the axes."""
    report = load_json(report_dir / "report.json")
    base = report_dir.parent
    groups = report["groups"]
    n_seeds_max = max(g["n_seeds"] for g in groups.values())
    final_tokens = max(g["tokens_seen"] for g in groups.values())
    fig, ax = plt.subplots(figsize=(8.4, 5.2), dpi=180)
    for act in CURVE_DISPLAY:
        g = groups.get(act)
        if not g:
            continue
        by_step = {}
        tokens_by_step = {}
        for rel in g["source_runs"]:
            summary = load_json(base / rel / "summary.json")
            for point in summary["validation"]["history"]:
                by_step.setdefault(point["step"], []).append(point["val_loss"])
                tokens_by_step[point["step"]] = point["tokens_seen"]
        steps = [s for s in sorted(by_step) if len(by_step[s]) == g["n_seeds"]]
        tokens = np.array([tokens_by_step[s] for s in steps], dtype=float) / 1e6
        vals = np.array([by_step[s] for s in steps], dtype=float)
        mean = vals.mean(axis=1)
        std = vals.std(axis=1, ddof=1) if vals.shape[1] > 1 else np.zeros(len(steps))
        ax.plot(
            tokens,
            mean,
            label=f"{CURVE_DISPLAY[act]} (n={g['n_seeds']})",
            color=CURVE_COLORS[act],
            marker=CURVE_MARKERS[act],
            markersize=3.3,
            linewidth=1.6,
        )
        if vals.shape[1] > 1:
            ax.fill_between(tokens, mean - std, mean + std, color=CURVE_COLORS[act], alpha=0.14)
    ax.set_xlabel("Training tokens (millions)")
    ax.set_ylabel("Validation cross-entropy loss (nats/token)")
    ax.set_title(
        "Small-GPT validation loss by MLP activation "
        f"({final_tokens:,} tokens, mean \u00b1 std over {n_seeds_max} seeds)"
    )
    ax.grid(True, alpha=0.25)
    ax.legend(
        frameon=True,
        framealpha=0.92,
        edgecolor="0.82",
        fontsize=6.9,
        loc="upper right",
        borderaxespad=0.5,
        labelspacing=0.32,
        handlelength=1.9,
    )
    fig.tight_layout()
    fig.savefig(FIG / out_name)
    plt.close(fig)


def copy_report_plots(r20_fused, r100_fused, r500_fused):
    copies = [
        (r100_fused / "val_loss_curves.png", "val_loss_curves_100m_fused.png"),
        (r100_fused / "learned_params_by_layer.png", "learned_params_100m_fused.png"),
    ]
    for src, dst in copies:
        if src.exists():
            shutil.copyfile(src, FIG / dst)
    build_val_loss_curve_figure(r500_fused, "val_loss_curves_500m_fused.png")
    build_val_loss_curve_figure(r20_fused, "val_loss_curves_20m_fused.png")


def main():
    verify_v2 = load_json(PATHS["verify_v2"] / "summary.json")
    verify_v3 = load_json(PATHS["verify_v3"] / "summary.json")
    probe_pure = load_probe(PATHS["probe_pure"])
    probe_fused = load_probe(PATHS["probe_fused"])
    r20_pure = load_json(PATHS["r20_pure"] / "report.json")
    r20_fused = load_json(PATHS["r20_fused"] / "report.json")
    r100_pure = load_json(PATHS["r100_pure"] / "report.json")
    r100_fused = load_json(PATHS["r100_fused"] / "report.json")
    r500_fused = load_json(PATHS["r500_fused"] / "report.json")

    build_verification_table()
    build_isolated_table()
    build_probe_table(probe_pure, probe_fused)
    build_20m_table()
    build_100m_table(r100_pure, r100_fused)
    build_500m_table(r500_fused)
    build_path_delta_table(r20_pure, r20_fused, r100_pure, r100_fused)
    build_paired_fused_table(r20_fused, r100_fused)
    paired_500m = build_paired_500m_table(r500_fused)
    build_per_seed_100m_table(r100_pure, r100_fused)

    build_activation_figure()
    build_efficiency_100m_figure(r100_pure, r100_fused)
    build_efficiency_500m_figure(r500_fused)
    build_efficiency_scaling_figure(probe_pure, probe_fused, r20_pure, r20_fused, r100_pure, r100_fused)
    build_loss_stability_figure(r20_pure, r20_fused, r100_pure, r100_fused)
    copy_report_plots(PATHS["r20_fused"], PATHS["r100_fused"], PATHS["r500_fused"])

    data_summary = {
        "probe_pure": probe_pure,
        "probe_fused": probe_fused,
        "r20_fused_groups": {
            k: {
                "loss_mean": v["final_val_loss"]["mean"],
                "loss_std": v["final_val_loss"]["std"],
                "step_ms_mean": v["event_step_ms"]["mean"],
                "peak_mb_mean": v["peak_mem_allocated_mb"]["mean"],
            }
            for k, v in r20_fused["groups"].items()
        },
        "r100_pure_groups": {
            k: {
                "loss_mean": v["final_val_loss"]["mean"],
                "loss_std": v["final_val_loss"]["std"],
                "step_ms_mean": v["event_step_ms"]["mean"],
                "peak_mb_mean": v["peak_mem_allocated_mb"]["mean"],
            }
            for k, v in r100_pure["groups"].items()
        },
        "r100_fused_groups": {
            k: {
                "loss_mean": v["final_val_loss"]["mean"],
                "loss_std": v["final_val_loss"]["std"],
                "step_ms_mean": v["event_step_ms"]["mean"],
                "peak_mb_mean": v["peak_mem_allocated_mb"]["mean"],
            }
            for k, v in r100_fused["groups"].items()
        },
        "r500_fused_n_runs": r500_fused.get("n_runs"),
        "r500_fused_groups": {
            k: {
                "n_seeds": v["n_seeds"],
                "seeds": v["seeds"],
                "loss_mean": v["final_val_loss"]["mean"],
                "loss_std": v["final_val_loss"]["std"],
                "step_ms_mean": v["event_step_ms"]["mean"],
                "peak_mb_mean": v["peak_mem_allocated_mb"]["mean"],
            }
            for k, v in r500_fused["groups"].items()
        },
        "r500_paired_comparisons": paired_500m,
        "r500_paired_vs_gelu": r500_fused["paired_deltas_vs_gelu"],
        "r500_paired_vs_relu2": r500_fused["paired_deltas_vs_relu2"],
    }
    (PAPER_DIR / "assets_summary.json").write_text(json.dumps(data_summary, indent=2), encoding="utf-8", newline="\n")
    print("Generated tables in", GEN)
    print("Generated figures in", FIG)


if __name__ == "__main__":
    main()
