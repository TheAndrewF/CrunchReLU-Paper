# Preprints.org submission package

**Status: submitted to Preprints.org on 2026-12-29; pending Preprints.org
check.** The author completed the submission. No preprint URL or DOI has been
assigned yet, and the manuscript has not been posted or peer reviewed. Do not
describe it as published, live, accepted, or peer reviewed until Preprints.org
actually posts it. The manuscript points to the stable artifact release
`v1.0.1`; no separate artifact release is created for this package. No preprint
has been posted on Preprints.org, arXiv, or any journal, and no journal
submission has been made.

## What Preprints.org accepts (checked 2026-12-29)

Source: <https://www.preprints.org/instructions_for_authors> and
<https://www.preprints.org/help-center/submission-guidelines>.

- **Manuscript format:** Microsoft Word or LaTeX. Any style is allowed;
  Preprints.org's template is recommended but not required. For LaTeX, every
  file needed to recreate the PDF must be included in a `.zip` or similar
  archive.
- **PDF:** The written instructions list Word and LaTeX, not PDF, as accepted
  manuscript formats, and say preprints are posted as PDF. The live submission
  form has a required **Manuscript File** field that accepts ZIP, DOC, DOCX, or
  TEX (not PDF), plus a separate optional **PDF Version** field that accepts PDF.
  Upload `manuscript/preprints_source.zip` in Manuscript File and
  `manuscript/main.pdf` in PDF Version.
- **First page:** must contain the title, author list, abstract, keywords,
  corresponding author contact details, and affiliations for all authors.
- **Bibliography and structure:** comprehensive bibliography and the structure
  of a research article (introduction, methods, results, discussion).
- **AI use:** tools such as LLMs cannot be authors, and their use must be
  documented in the Methods section (or a suitable alternative part).
- **Conflicts of interest:** a separate "Conflicts of Interest" section must
  appear just before the reference list.
- **Data and code:** all data must be made available where there are no legal
  or confidentiality constraints; external repositories may be linked.
- **License:** all preprints are posted under Creative Commons CC BY 4.0.
- **Screening:** editorial screening normally takes up to 24 hours on working
  days; it is not peer review. Once a DOI is registered, the preprint cannot be
  completely removed.
- **Graphical abstract:** recommended but optional. The form accepts PNG, JPG,
  JPEG, WEBP, or TIFF up to 20 MB; a screenshot of the textual abstract does not
  qualify. A purpose-made PNG is supplied at `manuscript/graphical_abstract.png`
  (2560×1440, about 326 KB), generated from the canonical report by
  `manuscript/make_graphical_abstract.py`.

The manuscript uses a standard `article` class rather than the MDPI/Preprints
template because the instructions explicitly allow any style. It now includes
the first-page requirements, the required declarations, and the AI-use
disclosure.

## Metadata for the submission form

- **Title:** CrunchReLU: A Controlled Study of Learnable Piecewise-Cubic
  Activations in Small-Scale Language Model Pretraining
- **Article type:** Article
- **Author:** Andrew Arrabal Ferreira
- **Affiliation:** Independent researcher (no institutional affiliation)
- **Corresponding author:** Andrew Arrabal Ferreira
- **Corresponding email:** <ultraandrew2011@gmail.com>
- **Author links:** <https://github.com/TheAndrewF>
- **ORCID:** not provided (optional)
- **Subject area:** Computer Science and Mathematics → Artificial Intelligence
  and Machine Learning
- **Keywords:** activation functions; learnable activations; CrunchReLU;
  language model pretraining; TinyStories; reproducibility
- **License:** Creative Commons CC BY 4.0 (required by Preprints.org)
- **Code and data:** <https://github.com/TheAndrewF/CrunchReLU-Paper> — release
  `v1.0.1`, <https://github.com/TheAndrewF/CrunchReLU-Paper/releases/tag/v1.0.1>
- **Manuscript length:** 12 pages, 4 figures, 5 tables
- **Prior posting:** none before this Preprints.org submission; no journal
  submission is pending

### Upload fields (live form, checked 2026-12-29)

| Form field | Required? | What to put |
|---|---|---|
| **Manuscript File** | Yes | `manuscript/preprints_source.zip` (ZIP, DOC, DOCX, or TEX only; PDF is not accepted here). |
| **PDF Version** | No | `manuscript/main.pdf` (PDF only, up to 200 MB). |
| **Graphic Abstract** | No | `manuscript/graphical_abstract.png` — purpose-made 2560×1440 PNG (about 326 KB); do not use a screenshot of the abstract. |
| **Figures and Tables** | No | Leave empty; all 4 figures and 5 tables are embedded in `main.pdf` and included in the source archive. |
| **Supplementary File** | No | Leave empty; do not upload the whole reproducibility artifact. |
| **Supplementary Files** (URL) | No | `https://github.com/TheAndrewF/CrunchReLU-Paper/releases/tag/v1.0.1` |
| **Supplementary Caption** | With URL | `Code and data, release v1.0.1` (29 characters; the field limit is 30). |

The optional fields can be left blank. If a second external link is wanted, add
`https://github.com/TheAndrewF/CrunchReLU-Paper` with the caption
`Project repository` (18 characters).

### Abstract (plain text for the form)

Learnable activation functions promise to adapt nonlinearity to the task, but credible claims require matched parameter counts, data order, optimization, and hardware timing. We present a controlled study of CrunchReLU, a family of learnable piecewise-cubic activations, in 20M-token pretraining of a 6.88M-parameter GPT-style language model on byte-level BPE TinyStories. The published V1 function is clearly worse than standard baselines: 2.5024 ± 0.0052 final validation cross-entropy versus 2.3055 ± 0.0008 for GELU and 2.2564 ± 0.0081 for ReLU² (mean ± sample std over three seeds). Ablations rule out the fused Triton CUDA kernel and output amplitude as causes; a local analysis identifies kinked cubic joins and a large saturating negative branch instead. We derive two smooth replacements. V2 uses a zero negative tail and identity positive tail, obtaining 2.3026 ± 0.0049, statistically indistinguishable from GELU. V3 uses a quadratic positive tail and a cubic middle branch matching ReLU² in value and slope at x=1; it attains 2.2488 ± 0.0108 (learned) and 2.2525 ± 0.0107 (fixed). All three V3 learned seeds finish below ReLU², but the three-seed 95% interval includes zero, so we report a small, consistent edge rather than a decisive win. Overall, V2 matches GELU and V3 achieves the best validation loss in this benchmark—better than GELU and slightly ahead of ReLU²—but only in this small-scale, three-seed setting and without a clear efficiency advantage; this is not evidence of universal or easy superiority. Learned parameters show consistent layer-wise drift, fixed smooth defaults are worse on every seed, and all candidates pass gradient, stability, and full-graph compilation checks. We release code, data cache, every timestamped run, and a SHA-256 manifest.

## Declarations included in the manuscript

- **Author Contributions:** Conceptualization, methodology, software,
  validation, formal analysis, investigation, data curation, visualization,
  and project administration: Andrew Arrabal Ferreira. Writing—original draft
  preparation and writing—review and editing: Andrew Arrabal Ferreira. The
  author has read and agreed to the submitted version of the manuscript.
- **Funding:** This research received no external funding.
- **Conflicts of Interest:** The author declares no conflicts of interest.
- **Use of AI tools (Methods, Section 3.6):** Generative AI and AI-assisted
  coding tools, including OpenCode coding agents, were used for software
  implementation, experiment orchestration, data-analysis scripting, and
  drafting and editing of the manuscript and artifact documentation. The
  author reviewed the outputs, checked the reported numerical results against
  the canonical analysis report, and takes full responsibility for the
  manuscript, code, and data.
- **Code and Data Availability:** the complete reproducibility artifact is
  public at <https://github.com/TheAndrewF/CrunchReLU-Paper> under release
  `v1.0.1`.

## Files for upload

| Purpose | File | Notes |
|---|---|---|
| Manuscript File (required) | `manuscript/preprints_source.zip` | LaTeX source archive: 12 source files with `main.tex` at archive root (`references.tex`, five generated table `.tex` inputs, and five figure `.png` files). No PDF inside. This field accepts ZIP, DOC, DOCX, or TEX, not PDF. |
| PDF Version (optional) | `manuscript/main.pdf` | Authoritative LaTeX-compiled PDF; 12 pages, 4 figures, 5 tables; Tectonic 0.17.0; zero LaTeX warnings. Use this, not `paper.pdf`. |
| Source of record (for inspection only) | `manuscript/main.tex` | Uses only standard packages; no `.bib` file is needed because references are inline in `references.tex`. |
| Graphic Abstract (optional) | `manuscript/graphical_abstract.png` | Purpose-made PNG (2560×1440, about 326 KB) generated from the canonical report; not a screenshot of the textual abstract. |
| External code/data link | `https://github.com/TheAndrewF/CrunchReLU-Paper/releases/tag/v1.0.1` | Paste under **Supplementary Files** with caption `Code and data, release v1.0.1`; do not upload the whole artifact unless the editor asks. |

`manuscript/paper.pdf` is a 13-page convenience HTML rendering and must not be
submitted as the manuscript. `manuscript/arxiv_source_v1.0.1.tar.gz` is the
frozen `v1.0.1` arXiv source bundle; it predates the Preprints.org metadata
edits and is not a substitute for `preprints_source.zip`.

## Upload steps and fields (completed by the author)

The mapping below records what was submitted on 2026-12-29. The author must
still complete any follow-up requested by Preprints.org during checking.

1. Open <https://preprints.org/user/submission/new> and log in with an MDPI or
   Preprints.org account, or register if needed.
2. Enter the title, abstract, keywords, author name, affiliation
   (`Independent researcher`), corresponding email, and subject area from the
   metadata above. Select article type **Article**. ORCID is optional.
3. In **Manuscript File** (required; ZIP, DOC, DOCX, or TEX only), upload
   `manuscript/preprints_source.zip` (do not extract it).
4. In **PDF Version** (optional; PDF only), upload `manuscript/main.pdf`.
5. In **Graphic Abstract**, upload `manuscript/graphical_abstract.png` (PNG,
   2560×1440, about 326 KB). Leave **Figures and Tables** and **Supplementary
   File** empty: all 4 figures and 5 tables are embedded in the PDF and source
   archive, and the code/data are linked externally rather than uploaded.
6. In **Supplementary Files** (URL), paste
   <https://github.com/TheAndrewF/CrunchReLU-Paper/releases/tag/v1.0.1>. In
   **Supplementary Caption**, enter `Code and data, release v1.0.1` (29
   characters; limit 30).
7. Confirm the CC BY 4.0 license and the Preprints.org policy statements
   (perpetual non-exclusive distribution license, right to grant it, and
   awareness that the preprint cannot be completely removed once posted).
8. Submitted on 2026-12-29. The submission is pending Preprints.org checking;
   watch for screening email. Screening is normally within one working day;
   editors may ask for source files, a graphical abstract, or minor
   corrections.
9. When the preprint is live, record the Preprints.org URL and DOI here and in
   `CITATION.cff`, `README.md`, and `manuscript/main.tex` in a **new** patch
   release; do not rewrite any published release.

## Pre-submission checks completed locally

- [x] `main.tex` compiles with Tectonic 0.17.0: 12 pages, zero LaTeX warnings,
      no unresolved references or citations.
- [x] First page contains title, author, affiliation, corresponding email,
      abstract, and keywords.
- [x] Methods section contains the "Use of AI tools" subsection.
- [x] Conflicts of Interest section is placed immediately before the
      references; Author Contributions and Funding statements precede it.
- [x] Code and Data Availability section links the public release `v1.0.1`.
- [x] Numeric claims, figures, and tables match the canonical report
      `results/20261228_131037_analysis_20m_3seed_canonical_final/`.
- [x] Conservative verdict preserved: V3's three-seed paired 95% interval
      versus ReLU² (`[-0.01642, +0.00113]`) includes zero; no whole-model
      efficiency claim is made.
- [x] `preprints_source.zip` contains every `\input` file and figure;
      a fresh extraction compiles to 12 pages with zero warnings.
- [x] `manuscript/graphical_abstract.png` is a purpose-made 2560×1440 RGB PNG
      generated from the canonical report; it is not a screenshot of the
      textual abstract.
- [x] LaTeX source archive contains no `main.pdf` and no absolute paths.
- [x] `MANIFEST.sha256` verifies with zero mismatches.
