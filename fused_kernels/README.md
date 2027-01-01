# Fused Triton-kernel manuscript (`v2.1.0`)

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

Revision `v2.1.0` adds the 500M-token, three-seed suite on a Modal NVIDIA L40S
GPU (seeds 1337–1339), including a parameter-matched SwiGLU gated-MLP
architectural baseline. The suite is analyzed only within itself: it uses a
different GPU/software stack from the RTX 5060 Ti runs, has no non-fused arm,
and samples from the 467,079,077 unique TinyStories training tokens with
replacement to reach the 500,006,912-token budget. SwiGLU is reported as a
gated-FFN baseline, not as a pointwise activation.

Experiment code and append-only results are in
`TheAndrewF/CrunchReLU-Experiments` at commit `29e30d3` (tag `exp-500m`).
Funding: This research was supported by an Emergent Ventures grant (grant
number #94733) from the Mercatus Center at George Mason University.

The `v2.0.0` manuscript and artifact are archived on Zenodo at
<https://doi.org/10.5281/zenodo.25792217>. The `v2.1.0` revision is available
from `TheAndrewF/CrunchReLU-Paper` under tag `v2.1.0`; a new Zenodo version
for `v2.1.0` has not yet been deposited.
