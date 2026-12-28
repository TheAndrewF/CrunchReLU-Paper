"""Fill generated tables and V3 results into the Markdown and LaTeX manuscripts.

Run after ``benchmarks/build_paper_assets.py`` has produced ``generated/``:

    python paper/manuscript/fill_from_report.py --report-dir results/<analysis_dir>

The handwritten Markdown source is ``paper_template.md``; this script writes
``paper.md`` with the canonical report values and generated tables filled in.
The LaTeX source ``main.tex`` is updated in place (its prose uses macros for
the report-dependent numbers and table inputs from ``generated/``).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent


def signed(value: float, digits: int = 4) -> str:
    return f"{value:+.{digits}f}"


def paired(a_values: list[float], b_values: list[float]) -> tuple[float, float]:
    if len(a_values) != len(b_values):
        raise ValueError("paired arrays differ in length")
    deltas = [a - b for a, b in zip(a_values, b_values)]
    return statistics.fmean(deltas), statistics.stdev(deltas)


def latex_escape_texttt(text: str) -> str:
    return text.replace("\\", r"\textbackslash{}").replace("_", r"\_")


def latex_breakable_texttt(text: str) -> str:
    escaped = latex_escape_texttt(text).replace(r"\_", r"\_\allowbreak ")
    return rf"\texttt{{{escaped}}}"


def set_macro(tex: str, name: str, value: str) -> str:
    pattern = re.compile(rf"^\\newcommand{{\\{re.escape(name)}}}{{.*}}$", re.MULTILINE)
    line = f"\\newcommand{{\\{name}}}{{{value}}}"
    updated, count = pattern.subn(lambda _match: line, tex)
    if count != 1:
        raise RuntimeError(f"Expected one definition of macro {name}, found {count}")
    return updated


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()

    report_dir = args.report_dir.resolve()
    report = json.loads((report_dir / "report.json").read_text(encoding="utf-8"))
    groups = report["groups"]
    v3 = groups["crunchrelu_v3"]
    v3f = groups["crunchrelu_v3_fixed"]
    d_relu = report["paired_deltas_vs_relu2"]["crunchrelu_v3"]
    d_relu_fixed = report["paired_deltas_vs_relu2"]["crunchrelu_v3_fixed"]
    d_gelu = report["paired_deltas_vs_gelu"]["crunchrelu_v3"]
    lf_mean, lf_std = paired(
        v3["final_val_loss"]["values"], v3f["final_val_loss"]["values"]
    )

    report_dir_name = report_dir.name
    run_names = [Path(path).name for path in report.get("run_dirs", [])]
    run_sources_md = "\n".join(f"- `results/{name}/`" for name in run_names)
    sources_tex = ", ".join(
        latex_breakable_texttt(name) for name in run_names
    )

    vals = {
        "V3_LEARNED_MEAN": f"{v3['final_val_loss']['mean']:.4f}",
        "V3_LEARNED_STD": f"{v3['final_val_loss']['std']:.4f}",
        "V3_FIXED_MEAN": f"{v3f['final_val_loss']['mean']:.4f}",
        "V3_FIXED_STD": f"{v3f['final_val_loss']['std']:.4f}",
        "V3_DELTA_RELU_LEARNED": signed(d_relu["mean"]),
        "V3_DELTA_RELU_STD": f"{d_relu['std']:.4f}",
        "V3_DELTA_RELU_FIXED": signed(d_relu_fixed["mean"]),
        "V3_DELTA_RELU_STD_FIXED": f"{d_relu_fixed['std']:.4f}",
        "V3_DELTA_GELU_LEARNED": signed(d_gelu["mean"]),
        "V3_DELTA_GELU_STD": f"{d_gelu['std']:.4f}",
        "V3_LEARNED_VS_FIXED_MEAN": signed(lf_mean),
        "V3_LEARNED_VS_FIXED_STD": f"{lf_std:.4f}",
        "V3_STEP_MS": (
            f"{v3['event_step_ms']['mean']:.2f} ± {v3['event_step_ms']['std']:.2f}"
        ),
        "V3_PEAK_MB": (
            f"{v3['peak_mem_allocated_mb']['mean']:.1f} ± "
            f"{v3['peak_mem_allocated_mb']['std']:.1f}"
        ),
        "CANONICAL_REPORT_DIR": report_dir_name,
        "RUN_SOURCES": run_sources_md,
    }

    template_path = HERE / "paper_template.md"
    md = template_path.read_text(encoding="utf-8")
    for key, value in vals.items():
        md = md.replace("{{" + key + "}}", value)
    table_map = {
        "{{VERIFICATION_TABLE}}": "verification.md",
        "{{ABLATIONS_TABLE}}": "ablations.md",
        "{{MAIN_RESULTS_TABLE}}": "main_results.md",
        "{{LEARNED_PARAMS_TABLE}}": "learned_params.md",
        "{{PER_SEED_TABLE}}": "per_seed_results.md",
    }
    for marker, filename in table_map.items():
        if marker in md:
            table = (HERE / "generated" / filename).read_text(encoding="utf-8").strip()
            md = md.replace(marker, table)
    leftovers = sorted(set(re.findall(r"\{\{[^{}]+\}\}", md)))
    if leftovers:
        raise RuntimeError(f"Unfilled Markdown placeholders: {leftovers}")
    md_path = HERE / "paper.md"
    md_path.write_text(md, encoding="utf-8", newline="\n")

    tex_path = HERE / "main.tex"
    tex = tex_path.read_text(encoding="utf-8")
    tex_macros = {
        "VthreeLearnedMean": vals["V3_LEARNED_MEAN"],
        "VthreeLearnedStd": vals["V3_LEARNED_STD"],
        "VthreeFixedMean": vals["V3_FIXED_MEAN"],
        "VthreeFixedStd": vals["V3_FIXED_STD"],
        "VthreeDeltaReLULearned": vals["V3_DELTA_RELU_LEARNED"],
        "VthreeDeltaReLUStd": vals["V3_DELTA_RELU_STD"],
        "VthreeDeltaReLUFixed": vals["V3_DELTA_RELU_FIXED"],
        "VthreeDeltaReLUStdFixed": vals["V3_DELTA_RELU_STD_FIXED"],
        "VthreeLearnedVsFixedMean": vals["V3_LEARNED_VS_FIXED_MEAN"],
        "VthreeLearnedVsFixedStd": vals["V3_LEARNED_VS_FIXED_STD"],
        "VthreeDeltaGELULearned": vals["V3_DELTA_GELU_LEARNED"],
        "VthreeDeltaGELUStd": vals["V3_DELTA_GELU_STD"],
        "VthreeStepMs": (
            f"{v3['event_step_ms']['mean']:.2f} $\\pm$ "
            f"{v3['event_step_ms']['std']:.2f}"
        ),
        "VthreePeakMB": (
            f"{v3['peak_mem_allocated_mb']['mean']:.1f} $\\pm$ "
            f"{v3['peak_mem_allocated_mb']['std']:.1f}"
        ),
        "CanonicalReportDir": latex_breakable_texttt(report_dir_name),
        "ReportSources": sources_tex,
    }
    for name, value in tex_macros.items():
        tex = set_macro(tex, name, value)
    tex_path.write_text(tex, encoding="utf-8", newline="\n")

    print("Filled Markdown and LaTeX V3 numbers/tables.")
    print(f"Report dir:  {report_dir_name}")
    print(f"V3 learned:  {vals['V3_LEARNED_MEAN']} ± {vals['V3_LEARNED_STD']}")
    print(f"V3 fixed:    {vals['V3_FIXED_MEAN']} ± {vals['V3_FIXED_STD']}")
    print(
        f"V3-ReLU2:    {vals['V3_DELTA_RELU_LEARNED']} ± "
        f"{vals['V3_DELTA_RELU_STD']}"
    )
    print(
        f"V3-GELU:     {vals['V3_DELTA_GELU_LEARNED']} ± "
        f"{vals['V3_DELTA_GELU_STD']}"
    )
    print(
        f"V3 learn-fix:{vals['V3_LEARNED_VS_FIXED_MEAN']} ± "
        f"{vals['V3_LEARNED_VS_FIXED_STD']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
