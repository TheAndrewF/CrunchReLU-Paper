# Fused Triton-kernel manuscript (`v2.0.0`)

Manuscript source for *Fused Triton Kernels for Learnable Piecewise-Cubic
Activations in Small-Scale Language Model Pretraining* by Andrew Arrabal
Ferreira. This is a separate work from the original CrunchReLU manuscript in
the parent repository; the original files and the `v1.0.0` / `v1.0.1`
releases are left unchanged.

## Contents

- `main.tex`, `references.tex` ? LaTeX source
- `main.pdf` ? compiled 15-page manuscript PDF
- `generated/*.tex` ? generated tables included by `main.tex`
- `figures/*.png` ? figures referenced by `main.tex`
- `make_assets.py` ? rebuilds the generated tables/figures from the sibling
  experiment repository's `results/` tree
- `assets_summary.json` ? summary values read by `make_assets.py`
- `paper_fused_kernels_tex_source.zip` ? self-contained Zenodo-ready source
  bundle (source, figures, generated tables, script, summary, PDF, README)

## Build

From this directory:

```text
tectonic main.tex
```

or run `pdflatex main.tex` twice.

## Provenance and status

Experiment code and append-only results are in
`TheAndrewF/CrunchReLU-Experiments` at commit `e446644`. Funding: this
research was supported by an Emergent Ventures grant (grant number #94733)
from the Mercatus Center at George Mason University. A Zenodo deposit is being
prepared for the manuscript and artifact; no DOI or posting is claimed in this
snapshot.
