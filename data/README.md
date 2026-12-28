# TinyStories BPE-8k token cache

This directory contains the exact deterministic token cache used by every
benchmark run in the study. It is a self-contained snapshot, not a download
script that may drift.

| File | Role |
|---|---|
| `tinystories_bpe8k/tokenizer.json` | Byte-level BPE tokenizer (`vocab_size=8192`, EOS id `0`), trained on 20,000 TinyStories training stories. |
| `tinystories_bpe8k/train.bin` | 24,000,000 `uint16` training tokens (109,568 stories). |
| `tinystories_bpe8k/val.bin` | 2,000,000 `uint16` validation tokens (10,240 stories). |
| `tinystories_bpe8k/metadata.json` | Source dataset, split names, seed, counts, dtypes, and SHA-256 hashes. |

The cache was built by `code/models/prepare_data.py` (streaming shuffle, seed
`1337`, shuffle buffer `10000`) from the Hugging Face dataset
[`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories).
The training runs consume 20,004,864 tokens (2,442 steps of 8,192 tokens) from
`train.bin` and evaluate on fixed batches from `val.bin`.

## Source, citation, and license

TinyStories is by Ronen Eldan and Yuanzhi Li, *TinyStories: How small can
language models be and still speak coherent English?* (arXiv:2305.07759,
2023). The upstream dataset is distributed under the Community Data License
Agreement - Sharing - Version 1.0 (CDLA-Sharing-1.0); the full license text
is included as `LICENSE` in this directory. The tokenizer and binary token
cache in `tinystories_bpe8k/` are derived from that dataset and are included
here under the same terms. The `metadata.json` hashes allow byte-level
verification of the snapshot.
