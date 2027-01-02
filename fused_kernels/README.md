# Fused Triton-kernel manuscript (`v2.2.4`)

Manuscript source for *Fused Triton Kernels for Learnable Piecewise-Cubic
Activations in Small-Scale Language Model Pretraining* by Andrew Arrabal
Ferreira. This is a separate work from the original CrunchReLU manuscript in
the parent repository; the original files and the `v1.0.0` / `v1.0.1`
releases are left unchanged.

## Contents

- `main.tex`, `references.tex` — LaTeX source
- `main.pdf` — compiled 19-page manuscript PDF
- `generated/*.tex` — generated tables included by `main.tex`
- `figures/*.png` — figures referenced by `main.tex`
- `make_assets.py` — rebuilds the generated tables/figures from the sibling
  experiment repository's `results/` tree
- `assets_summary.json` — summary values used by `make_assets.py`
- `paper_fused_kernels_tex_source.zip` — self-contained source bundle (source,
  figures, generated tables, script, summary, PDF, README)

## Build

From this directory:

```text
tectonic main.tex
```

or run `pdflatex main.tex` twice.

## Revision and provenance

Revision `v2.2.4` is a final typography and appendix-layout polish on top of `v2.2.3`: numeric table cells use spaced `mean ± std` formatting, the two validation-curve figures in Appendix B are regenerated with compact framed legends fully inside the axes, and their display widths are reduced so the appendix figures no longer crowd their pages. The appendix sentence order now follows the figure numbering. Tables and figure values are unchanged. No results or claims changed.

Revision `v2.2.3` fixes math-font and generated-table consistency on top of `v2.2.2`: the preamble now uses `fontspec` plus `unicode-math` with the TeX Gyre Termes Math OpenType math font (removing the legacy Type1 `mathptmx` math fonts), generated tables use text-mode Times New Roman numerals with Unicode `±`, `−`, `×`, and `²` symbols and consistently aligned columns, prose uses text-mode ReLU² and Student-*t* annotations, and a figure axis/title label was clarified. No results or claims changed.

Revision `v2.2.2` sets the manuscript text in Times New Roman via `fontspec` (with `mathptmx` Times-style math at the time; the source falls back to TeX Gyre Termes if Times New Roman is unavailable) and adjusts a few line-break-sensitive paragraphs for the new font metrics. No results or claims changed.

Revision `v2.2.1` is a layout and reference-metadata revision of `v2.2.0`; it makes no changes to results or claims. It suppresses the page number on page 1, adds a List of Figures with entries formatted as ``Figure N, ...'', adds DOIs to the reference list (with an explicit no-DOI note and official URL for the ICML 2010 ReLU paper), fixes appendix float placement so figures appear before the back matter, and resolves an overfull line.

Revision `v2.2.0` expands the 500M-token suite on a Modal NVIDIA L40S GPU from
three to seven seeds for GELU, ReLU², SwiGLU, and V3 (seeds 1337–1343) while
V2 remains at three seeds (1337–1339), giving 31 runs in the canonical report.
The extra seeds 1340–1343 were added to the suite introduced in `v2.1.0`,
together with a pre-declared paired decision rule: the primary comparison is
V3−SwiGLU final validation loss, with V3−GELU and V3−ReLU² as secondary
comparisons, and superiority requires a negative mean difference with a
two-sided 95% paired Student-*t* interval excluding zero. The seven-seed result
is a scoped V3 advantage in this 21M GPT / TinyStories / 500M-token / L40S
setting, not universal activation superiority.

The suite is analyzed only within itself: it uses a different GPU/software stack
from the RTX 5060 Ti runs, has no non-fused arm, and samples from the
467,079,077 unique TinyStories training tokens with replacement to reach the
500,006,912-token budget. SwiGLU is reported as a parameter-matched gated-FFN
architectural baseline, not as a pointwise activation. The `v2.1.0` revision is
unchanged and retains the initial three-seed 500M suite.

Experiment code and append-only results are in
`TheAndrewF/CrunchReLU-Experiments` at commit `3c29a7b` (tag `exp-500m-7seed`);
the initial three-seed 500M snapshot remains at commit `29e30d3` (tag
`exp-500m`). Funding: This research was supported by an Emergent Ventures grant
(grant number #94733) from the Mercatus Center at George Mason University.

The `v2.0.0` manuscript and artifact are archived on Zenodo at
<https://doi.org/10.5281/zenodo.25792217>. Revision `v2.1.0` (initial three-seed
500M suite) is available from `TheAndrewF/CrunchReLU-Paper` under tag
`v2.1.0`, revision `v2.2.0` (expanded seven-seed 500M suite) under tag
`v2.2.0`, revision `v2.2.1` (layout and reference-DOI revision) under tag
`v2.2.1`, revision `v2.2.2` (Times New Roman typography) under tag
`v2.2.2`, revision `v2.2.3` (OpenType math and table consistency) under tag
`v2.2.3`, and revision `v2.2.4` (appendix layout and table spacing polish) under tag
`v2.2.4`; a new Zenodo version for `v2.2.0`/`v2.2.1`/`v2.2.2`/`v2.2.3`/`v2.2.4` has not yet been deposited.
