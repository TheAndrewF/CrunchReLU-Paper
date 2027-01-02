# CrunchReLU Research Artifact

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25792217.svg)](https://doi.org/10.5281/zenodo.25792217)

Public repository: <https://github.com/TheAndrewF/CrunchReLU-Paper> (release
`v1.0.1`).

Self-contained, structured snapshot of **all benchmark code, data, outputs,
figures, environment metadata, and manuscript sources** for the CrunchReLU
study. The stable release snapshot was refreshed on 2026-12-28 from the live
workspace (`results/` is append-only); current `main` additionally contains the
Preprints.org-ready manuscript package prepared on 2026-12-29 without creating
a new artifact release. The workspace root remains the source of truth.

`MANIFEST.sha256` tracks every file in this snapshot (see the manifest for the
authoritative count). The snapshot contains 26 timestamped run directories, 58
completed run subdirectories, and one interrupted run retained for provenance.
The canonical three-seed analysis selects 30 completed runs (ten activation
configurations across three seeds).

## Fused Triton-kernel manuscript (`v2.2.4`; `v2.2.3`, `v2.2.2`, `v2.2.1`, `v2.2.0`, `v2.1.0` and `v2.0.0` available)

This repository also hosts the separate follow-up manuscript *Fused Triton
Kernels for Learnable Piecewise-Cubic Activations in Small-Scale Language Model
Pretraining* under [`fused_kernels/`](fused_kernels/). Revision `v2.2.0`
expands the separate 500M-token Modal L40S suite introduced in `v2.1.0` to
seven seeds for GELU, ReLU², SwiGLU, and V3 (seeds 1337–1343) while V2 remains
at three seeds (seeds 1337–1339), giving 31 runs in the canonical report. The
added seeds 1340–1343, together with a pre-declared paired decision rule, yield
a scoped V3 advantage in the 21M GPT / TinyStories / 500M-token / L40S setting,
not universal activation superiority. The suite includes a parameter-matched
SwiGLU gated-MLP architectural baseline. Revision `v2.2.1` is a layout and reference-metadata revision of `v2.2.0` with no result or claim changes: page 1 has no printed page number, the manuscript includes a List of Figures with entries formatted as ``Figure N, ...'', every reference carries a DOI (or an explicit no-DOI note with the official URL for the ICML 2010 ReLU paper), and appendix float placement is fixed so figures appear before the back matter. Revision `v2.2.2` sets the manuscript text in Times New Roman (Times-style math, 19 pages) with no result or claim changes. Revision `v2.2.3` keeps the 19-page Times New Roman layout while replacing legacy Type1 math with OpenType `unicode-math` (TeX Gyre Termes Math), regenerating the tables with text-mode Times New Roman numerals and Unicode symbols, and using text-mode ReLU² and Student-*t* annotations; no result or claim changes. Revision `v2.2.4` is an appendix-layout and table-spacing polish on top of `v2.2.3`: numeric cells use spaced `mean ± std` formatting, and the two Appendix B validation-curve figures are regenerated with compact framed legends and reduced display widths; no result or claim changes. This is a distinct work from the
original CrunchReLU manuscript documented below; the original manuscript files,
Preprints.org materials, and the `v1.0.0` / `v1.0.1` releases are unchanged.

- LaTeX source and compiled PDF: `fused_kernels/main.tex`, `fused_kernels/main.pdf`
- Generated tables and figures: `fused_kernels/generated/`, `fused_kernels/figures/`
- Source bundle including the 500M suite: `fused_kernels/paper_fused_kernels_tex_source.zip`
- Details and build instructions: `fused_kernels/README.md`

The `v2.0.0` manuscript and artifact are archived on Zenodo:
<https://doi.org/10.5281/zenodo.25792217>. Revision `v2.1.0` (initial
three-seed 500M suite) is available from this repository under tag `v2.1.0`,
revision `v2.2.0` (expanded seven-seed 500M suite) under tag `v2.2.0`, and
revision `v2.2.1` (layout and reference-DOI revision) under tag `v2.2.1`,
revision `v2.2.2` (Times New Roman typography) under tag `v2.2.2`, and
revision `v2.2.3` (OpenType math and table consistency) under tag `v2.2.3`, and
revision `v2.2.4` (appendix layout and table spacing polish) under tag `v2.2.4`; a new
Zenodo version for `v2.2.0`/`v2.2.1`/`v2.2.2`/`v2.2.3`/`v2.2.4` has not yet been deposited.

**Publication status:** the reproducibility artifact is published at
<https://github.com/TheAndrewF/CrunchReLU-Paper> under release `v1.0.1`. Current
`main` contains the Preprints.org-ready manuscript (see
`PREPRINTS_SUBMISSION.md`, `manuscript/main.pdf`, and
`manuscript/preprints_source.zip`) pointing to release `v1.0.1`; no new artifact
release was created for it. The frozen arXiv notes and `v1.0.1` source bundle
are retained in `ARXIV_SUBMISSION.md` and
`manuscript/arxiv_source_v1.0.1.tar.gz`, but they predate the Preprints.org
metadata edits on `main`. The author submitted the manuscript to Preprints.org
on 2026-12-29; it is pending Preprints.org checking and is **not yet posted**
(no preprint URL or DOI yet). No preprint has been posted on Preprints.org,
arXiv, or any journal, no journal submission has been made, and no new PyPI
release was performed.

**Licenses:** code and experiment outputs are MIT (`LICENSE`), the manuscript
and its figures are CC BY 4.0 (`LICENSE-CC-BY-4.0.txt`), and the TinyStories
token cache is CDLA-Sharing-1.0 (`data/LICENSE`). See `LICENSES.md` for the
scope table and attribution, and `CITATION.cff` for citation metadata.

## Manuscript and key outputs

| Item | Path |
|---|---|
| LaTeX manuscript (source of record) | `manuscript/main.tex` |
| Compiled LaTeX PDF (12 pages; submission PDF) | `manuscript/main.pdf` |
| Markdown manuscript for local reading | `manuscript/paper.md` |
| Rendered HTML / PDF (13 pages, MathJax) | `manuscript/paper.html`, `manuscript/paper.pdf` |
| Generated tables and copied figures | `manuscript/generated/` |
| Canonical 30-run analysis report | `results/20261228_131037_analysis_20m_3seed_canonical_final/` |
| Canonical report JSON | `results/20261228_131037_analysis_20m_3seed_canonical_final/report.json` |
| Activation-shape analysis | `results/20261228_113936_analysis_activation_shapes/` |
| Latest V1 verification run | `results/20261228_115717_verify_CubicCrunchReLU/` |
| V2, scaled-V1, and V3 verification runs | `results/20261228_110130_verify_CrunchReLUV2/`, `results/20261228_110209_verify_ScaledCrunchReLUV1/`, `results/20261228_113251_verify_CrunchReLUV3/` |
| Preprints.org metadata and checklist | `PREPRINTS_SUBMISSION.md` |
| Preprints.org LaTeX source bundle (12 files) | `manuscript/preprints_source.zip` |
| Preprints.org graphical abstract (PNG, 2560×1440) | `manuscript/graphical_abstract.png` |
| arXiv metadata and checklist (frozen `v1.0.1`) | `ARXIV_SUBMISSION.md` |
| arXiv source bundle (12 files; frozen `v1.0.1`) | `manuscript/arxiv_source_v1.0.1.tar.gz` |
| Citation metadata | `CITATION.cff` |
| License scope and texts | `LICENSES.md`, `LICENSE`, `LICENSE-CC-BY-4.0.txt`, `data/LICENSE` |

### Final canonical result

Final validation cross-entropy (nats/token, mean ± sample std over seeds 1337,
1338, 1339; 20,004,864 tokens). Lower is better.

| Activation | Final val loss | Δ vs GELU | Δ vs ReLU² | ms/step | Peak MB |
|---|---:|---:|---:|---:|---:|
| GELU | 2.3055 ± 0.0008 | — | +0.0491 ± 0.0074 | 23.03 | 1369.5 |
| SiLU | 2.4207 ± 0.0046 | +0.1152 ± 0.0044 | +0.1642 ± 0.0101 | 23.09 | 1369.5 |
| ReLU² | 2.2564 ± 0.0081 | -0.0491 ± 0.0074 | — | 30.82 | 1561.5 |
| CrunchReLU V1 (learned) | 2.5024 ± 0.0052 | +0.1969 ± 0.0060 | +0.2460 ± 0.0130 | 25.89 | 1369.5 |
| CrunchReLU V1 (fixed) | 2.5652 ± 0.0080 | +0.2597 ± 0.0073 | +0.3088 ± 0.0005 | 32.46 | 1369.5 |
| CrunchReLU V1 ×0.4 (learned) | 2.4709 ± 0.0024 | +0.1654 ± 0.0029 | +0.2145 ± 0.0102 | 26.18 | 1369.5 |
| CrunchReLU V2 (learned) | 2.3026 ± 0.0049 | -0.0029 ± 0.0044 | +0.0462 ± 0.0086 | 42.97 | 1849.5 |
| CrunchReLU V2 (fixed) | 2.3106 ± 0.0076 | +0.0051 ± 0.0072 | +0.0542 ± 0.0100 | 39.86 | 1753.5 |
| CrunchReLU V3 (learned) | 2.2488 ± 0.0108 | -0.0567 ± 0.0101 | -0.0076 ± 0.0035 | 45.29 | 1849.5 |
| CrunchReLU V3 (fixed) | 2.2525 ± 0.0107 | -0.0531 ± 0.0099 | -0.0040 ± 0.0037 | 42.49 | 1753.5 |

**Overall verdict:** CrunchReLU V2 matches GELU, and V3 achieves the best validation loss in this benchmark—lower than GELU and slightly ahead of ReLU²—but only in this small-scale, three-seed setting and without a clear efficiency advantage. This is a competitive activation result in one controlled setting, not evidence of universal or easy superiority across scales and hardware.

Conservative interpretation:

- **V1 is clearly worse** than GELU, SiLU, and ReLU². The deficit is not caused
  by the CUDA kernel or output amplitude; it follows from the cubic's kinked
  joins and large saturating negative branch.
- **V2 matches GELU** within seed noise. Learned V2 improves on fixed V2 on all
  three seeds, but its paired interval versus GELU spans zero.
- **V3 is lower than ReLU² on all three seeds**, but the three-seed 95% paired
  *t* interval for V3 learned − ReLU² is `[-0.01642, +0.00113]`, which includes
  zero. The paper therefore claims a small, consistent edge in this setting,
  not a decisive win. Learned V3 is better than fixed V3 on all three seeds.
- Isolated `torch.compile` latency is an activation-only diagnostic; the main
  LLM benchmark uses eager execution. Do not read Table 1 as whole-model
  training efficiency.

## Layout

| Path | Contents |
|---|---|
| `manuscript/` | Paper/preprint source, compiled PDFs, bibliography, generated tables/figures, and build scripts. See `manuscript/README.md`. |
| `code/activations/` | `crunchrelu.py` (published V1 wrapper), `crunchrelu_variants.py` (V2, V3, and scaled-V1 control), and `cubic_polyrelu.py` (preserved PolyReLU-era legacy file, not used in CrunchReLU runs). |
| `code/models/` | `prepare_data.py` (deterministic TinyStories BPE cache builder), `gpt.py` (matched GPT + activation registry, including V3), `train_llm.py` (matched training harness). |
| `code/benchmarks/` | `verify_activation.py` (verification gate + isolated timing), `analyze_llm_runs.py`, `plot_llm_runs.py`, `paper_report.py` (canonical cross-directory aggregation), `plot_activation_shapes.py`, `build_paper_assets.py`. |
| `code/polycrunch-0.4.0/` | Source snapshot, metadata, and wheel of `polycrunch==0.4.0`, the public package contract benchmarked here. |
| `code/AGENTS.md` | Research workspace rules: verification gate, matched baselines, strict CUDA-event timing, append-only `results/`. |
| `data/tinystories_bpe8k/` | Exact tokenized data cache (`train.bin`, `val.bin`), tokenizer, and `metadata.json` with hashes/counts. |
| `results/` | Copy of all 26 timestamped workspace run directories: verification gates, smoke tests, probes, pilot, ablations, 3-seed main/V2/V3 runs, activation-shape analysis, and canonical reports. Text files are normalized to LF in this artifact for cross-platform manifest checks; the live workspace copies are untouched. |
| `results_index.json` | Machine-readable index of every run subdirectory with status (`completed`, `failed`, `incomplete`) and final validation loss. |
| `figures/` | Mirror of generated PNG plots organized by source run directory. |
| `environment/` | Python/PyTorch/CUDA/Triton/GPU versions, `pip freeze`, and public repository revisions. |
| `PREPRINTS_SUBMISSION.md` | Preprints.org metadata, accepted-format notes, plain-text abstract, completed local checks, and remaining author-only upload steps. |
| `ARXIV_SUBMISSION.md` | Frozen `v1.0.1` arXiv metadata, plain-text abstract, completed local checks, and remaining author-only submission steps; predates the Preprints.org metadata edits on `main`. |
| `CITATION.cff` | CFF 1.2.0 citation metadata for the artifact and manuscript. |
| `LICENSE`, `LICENSE-CC-BY-4.0.txt`, `LICENSES.md`, `data/LICENSE` | MIT code license, CC BY 4.0 manuscript text, license scope/attribution table, and CDLA-Sharing-1.0 text for the TinyStories-derived cache. |
| `.gitignore`, `.gitattributes` | Git hygiene and forced LF line endings/binary handling so the SHA-256 manifest verifies after checkout on any platform. |
| `MANIFEST.sha256` | SHA-256 digest of every file in this artifact folder except the manifest itself. |
| `sync_artifact.py` | Idempotent snapshot script that refreshes code, results, figures, and environment, then rewrites `results_index.json` and `MANIFEST.sha256`. |

## Results notes and provenance

- All comparisons use the same 6.88M-parameter GPT, TinyStories BPE-8k cache,
  seeds, batch size, optimizer schedule, and 20M-token budget (2442 steps).
- Total parameter counts are matched exactly at 6,884,620. Learned variants
  have 12 activation scalars; parameter-free and fixed variants carry an
  unused, zero-initialized 12-parameter `param_match_dummy`.
- Learned CrunchReLU variants save final per-layer `a, b` values in each run's
  `summary.json` under `crunch_final_params`.
- `results/20261228_110257_llm_20m_v2_screen_1seed/crunchrelu_v2_fixed_a0_b0_seed1337/`
  is an interrupted run with no `summary.json`. It is retained and marked
  `incomplete` in `results_index.json`; the authoritative completed rerun is
  `results/20261228_111026_llm_20m_v2_fixed_rerun_1seed/`. All reported means
  exclude the interrupted attempt.
- Baseline duplicates run inside the V2 and V3 experiment directories are
  recorded as drift checks in the canonical report; the first directory in the
  report argument list supplies the kept baseline seed. No run directory was
  overwritten or edited.
- The V1 isolated latency varies between verification runs (2.45× GELU in the
  earlier run and 2.90× in the latest run). The manuscript reports the latest
  run and notes the run-to-run timing noise; the verification gate itself
  passes in both runs.
- `results/20261228_113211_analysis_20m_3seed_canonical` and
  `results/20261228_115745_analysis_20m_3seed_canonical_v2` are earlier
  snapshots of the canonical report without V3. The final paper uses
  `results/20261228_131037_analysis_20m_3seed_canonical_final`.

## Reproduction

### Environment

The recorded runs used Windows 11, an NVIDIA RTX 5060 Ti 16 GB GPU, a Ryzen 7
5700X CPU, 32 GB RAM, Python 3.12.0, PyTorch `2.12.0.dev20260408+cu128`,
`triton-windows==3.9.0`, and `polycrunch==0.4.0`. The full package freeze is in
`environment/pip-freeze.txt`; key versions and the GPU are in
`environment/environment.json`. At minimum, install a CUDA build of PyTorch,
NumPy, Matplotlib, the data-preparation packages (`datasets`, `tokenizers`,
`transformers`), and the bundled `polycrunch` wheel:

```powershell
python -m pip install numpy matplotlib datasets tokenizers transformers
python -m pip install code\polycrunch-0.4.0\dist\polycrunch-0.4.0-py3-none-any.whl
```

On Windows, `triton-windows` is needed for the fused CUDA kernel and timing
path. Closest reproduction uses the exact versions in `environment/`.

### Reproduce from this public repository

The scripts resolve `activations/`, `models/`, `benchmarks/`, `data/`, and
`results/` relative to the code root. In this artifact they live under
`code/`, so stage a scratch workspace rather than modifying the hashed
`results/` directory:

```powershell
$work = Join-Path $env:TEMP "crunchrelu-repro"
if (Test-Path $work) { Remove-Item -Recurse -Force $work }
New-Item -ItemType Directory $work | Out-Null
Copy-Item -Recurse code\* $work
New-Item -ItemType Directory (Join-Path $work "data") | Out-Null
Copy-Item -Recurse data\tinystories_bpe8k (Join-Path $work "data")
New-Item -ItemType Directory (Join-Path $work "results") | Out-Null
Copy-Item -Recurse results\* (Join-Path $work "results")   # optional: recorded runs for re-analysis
Set-Location $work
```

Bash/macOS/Linux equivalent:

```bash
work=/tmp/crunchrelu-repro; rm -rf "$work"; mkdir -p "$work/data" "$work/results"
cp -R code/. "$work/"; cp -R data/tinystories_bpe8k "$work/data/"; cp -R results/. "$work/results/"
cd "$work"
```

From `$work`, run the verification gate (it creates a fresh timestamped
directory under `$work/results/`):

```powershell
python benchmarks\verify_activation.py --target activations.crunchrelu:CrunchReLU --name CubicCrunchReLU --shape 16 256 1024 --warmup 25 --iters 100
```

Re-analyze the recorded runs from `$work` (with `results/` copied as above):

```powershell
python benchmarks\plot_activation_shapes.py
python benchmarks\paper_report.py --run-dirs results\20261228_104256_llm_20m_3seed_main results\20261228_111407_llm_20m_v2_3seed results\20261228_113814_llm_20m_v3_3seed --label 20m_3seed_canonical_final
# Use the new timestamped directory names printed by those two commands:
python benchmarks\build_paper_assets.py --report-dir results\<new_report_dir> --shape-dir results\<new_shape_dir> --out <empty_output_dir>
```

`build_paper_assets.py` selects the newest `*_verify_<name>` directory for the
verification table; running the optional verification gate above therefore
updates that table's timing row (and is expected to differ slightly). The core
loss tables are unaffected. The new report/tables can be compared with the recorded canonical report
`results/20261228_131037_analysis_20m_3seed_canonical_final/` and the assets in
`manuscript/generated/`. Every command is append-only: it creates a new
timestamped directory and never rewrites a recorded run.

### Full dataset-to-paper pipeline (author workspace layout)

From the workspace root with `models/`, `benchmarks/`, and `paper/` at top
level (the layout used to produce the recorded runs; each training/analysis
command creates a fresh timestamped directory, so substitute the new directory
names in later steps):

```powershell
# 1. Rebuild the token cache (optional; the exact cache is included and hashed)
python models/prepare_data.py --out-dir data/tinystories_bpe8k

# 2. Activation verification gates
#    gradcheck in fp64, range finiteness in fp32/bf16, fullgraph compile, isolated timing
python benchmarks/verify_activation.py --target activations.crunchrelu:CrunchReLU --name CubicCrunchReLU --shape 16 256 1024 --warmup 25 --iters 100
python benchmarks/verify_activation.py --target activations.crunchrelu_variants:CrunchReLUV2 --name CrunchReLUV2 --shape 16 256 1024 --warmup 25 --iters 100
python benchmarks/verify_activation.py --target activations.crunchrelu_variants:ScaledCrunchReLUV1 --name ScaledCrunchReLUV1 --shape 16 256 1024 --warmup 25 --iters 100
python benchmarks/verify_activation.py --target activations.crunchrelu_variants:CrunchReLUV3 --name CrunchReLUV3 --shape 16 256 1024 --warmup 25 --iters 100

# 3. Matched 3-seed LLM runs (main, V2, V3 experiment directories)
python models/train_llm.py --activations gelu silu relu2 crunchrelu crunchrelu_fixed --seeds 1337 1338 1339 --run-label llm_20m_3seed_main --max-tokens 20000000 --eval-interval 250 --log-interval 100 --eval-batches 32 --val-batch-size 32
python models/train_llm.py --activations crunchrelu_v1_scaled crunchrelu_v2 crunchrelu_v2_fixed gelu --seeds 1337 1338 1339 --run-label llm_20m_v2_3seed --max-tokens 20000000 --eval-interval 250 --log-interval 1000 --eval-batches 32 --val-batch-size 32
python models/train_llm.py --activations crunchrelu_v3 crunchrelu_v3_fixed gelu relu2 --seeds 1337 1338 1339 --run-label llm_20m_v3_3seed --max-tokens 20000000 --eval-interval 250 --log-interval 1000 --eval-batches 32 --val-batch-size 32

# 4. Canonical cross-directory report and activation-shape figure (new timestamped dirs)
python benchmarks/plot_activation_shapes.py
python benchmarks/paper_report.py --run-dirs results/20261228_104256_llm_20m_3seed_main results/20261228_111407_llm_20m_v2_3seed results/20261228_113814_llm_20m_v3_3seed --label 20m_3seed_canonical_final

# 5. Build manuscript tables/figures and fill the manuscript
python benchmarks/build_paper_assets.py --report-dir results/20261228_131037_analysis_20m_3seed_canonical_final --shape-dir results/20261228_113936_analysis_activation_shapes --out paper/manuscript/generated
python paper/manuscript/fill_from_report.py --report-dir results/20261228_131037_analysis_20m_3seed_canonical_final

# 6. Render local Markdown -> MathJax HTML/PDF (needs markdown, pymdown-extensions, Edge/Chrome)
python paper/manuscript/render_paper.py --pdf

# 7. Compile the LaTeX source of record (Tectonic 0.17.0 was used; any TeX engine works)
Push-Location paper/manuscript
tectonic main.tex
Pop-Location

# 8. Build the deterministic Preprints.org source bundle
#    (the v1.0.1 arXiv bundle is frozen and is not regenerated from current main)
python paper/manuscript/make_preprints_bundle.py

# 9. Refresh this artifact snapshot, index, and SHA-256 manifest
python paper/sync_artifact.py
```

The final LaTeX build completed with no LaTeX warnings and produced the
12-page `manuscript/main.pdf`. The Markdown renderer uses MathJax from a CDN
and Microsoft Edge headless print-to-PDF for `manuscript/paper.pdf`; it is a
convenience rendering of the same content, while `main.tex` / `main.pdf` are
the submission-oriented source and output.

## Reproducibility limits

- **Byte-checked artifact:** every file is listed in `MANIFEST.sha256`, and all
  text files in the artifact use LF line endings so the hashes survive a git
  checkout on Windows, Linux, or macOS.
- **Structurally reproducible:** all code, the exact token cache, seeds,
  configurations, per-run summaries, analysis scripts, and the SHA-256
  manifest are included. `MANIFEST.sha256` verifies byte integrity.
- **Not bit-for-bit deterministic:** GPU reductions and drivers introduce
  run-to-run drift. Repeated baseline runs differed by up to about `0.0025`
  nats; the V3 single-seed screen differed from the corresponding three-seed
  seed by `0.0039` (learned) and `0.0045` (fixed) nats; isolated V1 timing
  varied between `2.45x` and `2.90x` GELU on identical code. The small
  V3-vs-ReLU² edge (`0.0076` nats; paired 95% interval
  `[-0.01642, +0.00113]` includes zero) should be treated as unresolved; the
  V1 deficit (`~0.20` nats) and V3-vs-GELU gain (`~0.057` nats) are much
  larger than observed drift.
- **Hardware and software sensitive:** step time and peak memory are specific
  to the recorded RTX 5060 Ti / Windows / dev-PyTorch stack; other setups will
  differ, especially for timings.
- **No independent clean-room rerun yet:** the artifact is complete, but no
  third party has rerun the full pipeline on a fresh machine.
