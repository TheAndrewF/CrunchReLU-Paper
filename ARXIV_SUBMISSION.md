# arXiv submission notes

**Status: frozen `v1.0.1` notes; not submitted.** This file records the arXiv
metadata and local checks for the frozen `v1.0.1` artifact release. Submitting
requires the author's arXiv account and, for a first submission in some
categories, arXiv's endorsement process. The current `main` branch carries
later Preprints.org metadata edits (corresponding email, keywords, Methods
AI-use disclosure, Author Contributions, Funding, and Conflicts of Interest);
see `PREPRINTS_SUBMISSION.md`. Build a fresh source archive before an arXiv
submission of the current `main` manuscript.

## Submission metadata

- **Title:** CrunchReLU: A Controlled Study of Learnable Piecewise-Cubic
  Activations in Small-Scale Language Model Pretraining
- **Author:** Andrew Arrabal Ferreira (Independent researcher;
  <https://github.com/TheAndrewF>)
- **Primary category:** `cs.LG` (Machine Learning)
- **Suggested cross-list:** `cs.CL` (Computation and Language)
- **License:** CC BY 4.0 (recommended for the manuscript; the code and data
  carry their own licenses, see `LICENSES.md`)
- **Comments:** 12 pages, 4 figures, 5 tables. Code, data, and all raw runs:
  <https://github.com/TheAndrewF/CrunchReLU-Paper> (release `v1.0.1`).
- **Source bundle:** `manuscript/arxiv_source_v1.0.1.tar.gz` is the frozen
  12-file bundle for release `v1.0.1`: `main.tex`, `references.tex`, the five
  `generated/*.tex` table inputs, and the five `generated/figures/*.png`
  images. It matches the `v1.0.1` release, not the later Preprints.org edits on
  `main`. For the current `main` manuscript, upload the current `main.tex`,
  `references.tex`, and `generated/` preserving relative paths (or rebuild a
  versioned bundle for a new release). `manuscript/main.pdf` is the locally
  compiled reference PDF (12 pages).

## Abstract (plain text for the arXiv form)

Learnable activation functions promise to adapt nonlinearity to the task, but credible claims require matched parameter counts, data order, optimization, and hardware timing. We present a controlled study of CrunchReLU, a family of learnable piecewise-cubic activations, in 20M-token pretraining of a 6.88M-parameter GPT-style language model on byte-level BPE TinyStories. The published V1 function is clearly worse than standard baselines: 2.5024 ± 0.0052 final validation cross-entropy versus 2.3055 ± 0.0008 for GELU and 2.2564 ± 0.0081 for ReLU² (mean ± sample std over three seeds). Ablations rule out the fused Triton CUDA kernel and output amplitude as causes; a local analysis identifies kinked cubic joins and a large saturating negative branch instead. We derive two smooth replacements. V2 uses a zero negative tail and identity positive tail, obtaining 2.3026 ± 0.0049, statistically indistinguishable from GELU. V3 uses a quadratic positive tail and a cubic middle branch matching ReLU² in value and slope at x=1; it attains 2.2488 ± 0.0108 (learned) and 2.2525 ± 0.0107 (fixed). All three V3 learned seeds finish below ReLU², but the three-seed 95% interval includes zero, so we report a small, consistent edge rather than a decisive win. Overall, V2 matches GELU and V3 achieves the best validation loss in this benchmark—better than GELU and slightly ahead of ReLU²—but only in this small-scale, three-seed setting and without a clear efficiency advantage; this is not evidence of universal or easy superiority. Learned parameters show consistent layer-wise drift, fixed smooth defaults are worse on every seed, and all candidates pass gradient, stability, and full-graph compilation checks. We release code, data cache, every timestamped run, and a SHA-256 manifest.

## Pre-submission checklist completed locally

- [x] Current `main.tex` compiles cleanly with Tectonic 0.17.0: 12 pages, zero
      LaTeX warnings, no unresolved references or citations.
- [x] LaTeX source uses only standard packages (`amsmath`, `amssymb`,
      `graphicx`, `booktabs`, `hyperref`, `microtype`, `xcolor`, `geometry`,
      `fontenc`) and contains no non-ASCII bytes.
- [x] No leftover `{{...}}` placeholders in the Markdown or LaTeX manuscript.
- [x] All `\input` files and `\includegraphics` assets for the frozen `v1.0.1`
      bundle are included in `arxiv_source_v1.0.1.tar.gz`; the current
      `main.tex` uses the same inputs plus the Preprints.org metadata and
      declaration edits on `main`.
- [x] Author name, title, and PDF metadata (`pdftitle`, `pdfauthor`) are set
      to Andrew Arrabal Ferreira.
- [x] Numeric claims in the abstract and conclusion match the canonical
      report `results/20261228_131037_analysis_20m_3seed_canonical_final/`.
- [x] Code and Data Availability section includes the public repository URL
      and release `v1.0.1`.
- [x] Conservative claims are preserved: V3 beats GELU by 0.0567 nats, but the
      paired V3-learned − ReLU² 95% interval (`[-0.01642, +0.00113]`) includes
      zero; no whole-model efficiency claim is made.
- [x] Artifact manifest: `MANIFEST.sha256` verified with zero mismatches.
- [x] Public repository and release `v1.0.1` exist at
      <https://github.com/TheAndrewF/CrunchReLU-Paper>.

## Remaining manual steps (author only)

1. Sign in to arXiv and start a new submission (if the category requires
   endorsement, request it first).
2. For the frozen `v1.0.1` release, upload
   `manuscript/arxiv_source_v1.0.1.tar.gz`; for the current `main` manuscript,
   upload current `main.tex`, `references.tex`, and `generated/` preserving
   relative paths, or rebuild a versioned bundle for a new release.
3. Compare the arXiv-generated PDF against `manuscript/main.pdf` for figure
   placement, table widths, and references.
4. Paste the title, author, comments, and plain-text abstract above; select
   `cs.LG` with `cs.CL` cross-list and the CC BY 4.0 license.
5. Complete arXiv moderation/submission, then add the arXiv identifier here
   and in `CITATION.cff` and rebuild the artifact snapshot.

Do not describe the paper as published, submitted, or assigned an arXiv
identifier until those steps actually complete.
