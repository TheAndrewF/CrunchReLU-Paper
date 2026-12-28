# Licenses and attribution

This repository combines several kinds of material. Different licenses apply
to different parts, as summarized below.

| Material | Location | License |
|---|---|---|
| Benchmark code, training and analysis scripts, and experiment outputs | `code/` (except the bundled package snapshot), `results/`, `figures/`, `environment/`, `sync_artifact.py` | MIT; see `LICENSE` |
| Bundled `polycrunch` 0.4.0 source and wheel snapshot | `code/polycrunch-0.4.0/` | MIT; see `code/polycrunch-0.4.0/LICENSE` |
| Manuscript text, tables, and generated manuscript figures | `manuscript/` (including `manuscript/generated/figures/`) | Creative Commons Attribution 4.0 International (CC BY 4.0); see `LICENSE-CC-BY-4.0.txt` |
| Tokenized TinyStories data cache and tokenizer | `data/tinystories_bpe8k/` | Community Data License Agreement - Sharing - Version 1.0 (CDLA-Sharing-1.0); see `data/LICENSE` and `data/README.md` |

## Attribution

- The tokenized data cache is derived from the TinyStories dataset by Ronen
  Eldan and Yuanzhi Li (2023), arXiv:2305.07759, distributed on Hugging Face as
  `roneneldan/TinyStories` under CDLA-Sharing-1.0. The `data/` directory
  includes the license text and provenance notes.
- The bundled `polycrunch` 0.4.0 snapshot is the public package referenced by
  the manuscript's V1 baseline; its own `LICENSE` and `PROVENANCE.md` are
  retained inside `code/polycrunch-0.4.0/`.
- No license is granted by the author for third-party names, trademarks, or
  material not authored by the author.

## Suggested citation

See `CITATION.cff` in the repository root. For the dataset, cite:

> R. Eldan and Y. Li. TinyStories: How small can language models be and still
> speak coherent English? arXiv:2305.07759, 2023.
