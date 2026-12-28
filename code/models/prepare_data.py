"""Deterministic TinyStories -> byte-level BPE token cache for LLM pilots.

This script downloads a deterministic slice of ``roneneldan/TinyStories`` via
the Hugging Face streaming API, trains a small byte-level BPE tokenizer on a
prefix of the training split, and writes flat ``uint16`` token arrays plus a
manifest to a reusable cache directory under ``data/``.

The cache is data, not an experiment run: it is written once and reused by all
matched training runs. Experiment outputs (metrics, summaries, logs) always go
to fresh timestamped directories under ``results/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = "roneneldan/TinyStories"
EOS_TOKEN = "<|endoftext|>"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_texts(
    dataset: str,
    split: str,
    *,
    shuffle: bool,
    seed: int,
    buffer_size: int,
):
    ds = load_dataset(dataset, split=split, streaming=True)
    if shuffle:
        ds = ds.shuffle(seed=seed, buffer_size=buffer_size)
    for row in ds:
        text = row.get("text")
        if text:
            yield text


def train_bpe_tokenizer(
    dataset: str,
    *,
    vocab_size: int,
    tokenizer_stories: int,
    seed: int,
    buffer_size: int,
    out_path: Path,
) -> Tokenizer:
    """Train a byte-level BPE tokenizer on a deterministic story prefix."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=[EOS_TOKEN],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )

    def batches():
        batch: list[str] = []
        seen = 0
        for text in iter_texts(
            dataset,
            "train",
            shuffle=True,
            seed=seed,
            buffer_size=buffer_size,
        ):
            batch.append(text)
            seen += 1
            if len(batch) >= 512:
                yield batch
                batch = []
                if seen >= tokenizer_stories:
                    break
        if batch and seen < tokenizer_stories + 512:
            yield batch

    t0 = time.time()
    tok.train_from_iterator(
        batches(),
        trainer=trainer,
        length=max(1, tokenizer_stories // 512),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_path))
    print(
        f"[tokenizer] vocab={tok.get_vocab_size()} stories<={tokenizer_stories} "
        f"time={time.time() - t0:.1f}s -> {out_path}"
    )
    return tok


def encode_split(
    tokenizer: Tokenizer,
    dataset: str,
    split: str,
    *,
    max_tokens: int,
    shuffle: bool,
    seed: int,
    buffer_size: int,
    batch_size: int = 1024,
) -> tuple[np.ndarray, int, int]:
    """Encode streamed stories, appending EOS after every story."""
    eos_id = tokenizer.token_to_id(EOS_TOKEN)
    if eos_id is None:
        raise ValueError("Tokenizer is missing the EOS token.")

    chunks: list[np.ndarray] = []
    total = 0
    stories = 0
    batch: list[str] = []
    t0 = time.time()

    def flush() -> bool:
        nonlocal total, stories
        if not batch:
            return total >= max_tokens
        encodings = tokenizer.encode_batch(batch, add_special_tokens=False)
        pieces: list[int] = []
        for enc in encodings:
            pieces.extend(enc.ids)
            pieces.append(eos_id)
        arr = np.asarray(pieces, dtype=np.uint16)
        chunks.append(arr)
        total += int(arr.size)
        stories += len(batch)
        batch.clear()
        return total >= max_tokens

    for text in iter_texts(
        dataset, split, shuffle=shuffle, seed=seed, buffer_size=buffer_size
    ):
        batch.append(text)
        if len(batch) >= batch_size:
            if total % (4 * 1024 * 1024) < 2 * 1024 * 1024:
                rate = total / max(time.time() - t0, 1e-9)
                print(
                    f"[encode:{split}] tokens={total:,} stories={stories:,} "
                    f"rate={rate:,.0f} tok/s",
                    flush=True,
                )
            if flush():
                break
    if total < max_tokens:
        flush()

    tokens = np.concatenate(chunks)[:max_tokens].astype(np.uint16, copy=False)
    dt = time.time() - t0
    print(
        f"[encode:{split}] kept={tokens.size:,} tokens from {stories:,} stories "
        f"in {dt:.1f}s ({tokens.size / max(dt, 1e-9):,.0f} tok/s)",
        flush=True,
    )
    return tokens, stories, eos_id


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--out-dir", type=Path, default=WORKSPACE_ROOT / "data" / "tinystories_bpe8k")
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--tokenizer-stories", type=int, default=20000)
    parser.add_argument("--train-tokens", type=int, default=24_000_000)
    parser.add_argument("--val-tokens", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--buffer-size", type=int, default=10_000)
    parser.add_argument("--no-shuffle", action="store_true", help="Disable streaming shuffle for train data.")
    parser.add_argument("--overwrite", action="store_true", help="Rebuild cache if it already exists.")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    manifest_path = out_dir / "metadata.json"
    if manifest_path.exists() and not args.overwrite:
        print(f"Cache already exists: {manifest_path} (use --overwrite to rebuild)")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_path = out_dir / "tokenizer.json"
    tokenizer = train_bpe_tokenizer(
        args.dataset,
        vocab_size=args.vocab_size,
        tokenizer_stories=args.tokenizer_stories,
        seed=args.seed,
        buffer_size=args.buffer_size,
        out_path=tokenizer_path,
    )

    train_tokens, train_stories, eos_id = encode_split(
        tokenizer,
        args.dataset,
        "train",
        max_tokens=args.train_tokens,
        shuffle=not args.no_shuffle,
        seed=args.seed,
        buffer_size=args.buffer_size,
    )
    val_tokens, val_stories, _ = encode_split(
        tokenizer,
        args.dataset,
        "validation",
        max_tokens=args.val_tokens,
        shuffle=False,
        seed=args.seed,
        buffer_size=args.buffer_size,
    )

    train_path = out_dir / "train.bin"
    val_path = out_dir / "val.bin"
    train_tokens.tofile(train_path)
    val_tokens.tofile(val_path)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": args.dataset,
        "splits": {"train": "train", "validation": "validation"},
        "seed": args.seed,
        "streaming_shuffle": not args.no_shuffle,
        "shuffle_buffer_size": None if args.no_shuffle else args.buffer_size,
        "tokenizer": {
            "type": "byte-level BPE (tokenizers BPE + ByteLevel)",
            "vocab_size": tokenizer.get_vocab_size(),
            "eos_token": EOS_TOKEN,
            "eos_id": eos_id,
            "training_stories": args.tokenizer_stories,
            "file": "tokenizer.json",
            "sha256": _sha256_file(tokenizer_path),
        },
        "train": {
            "file": "train.bin",
            "dtype": "uint16",
            "tokens": int(train_tokens.size),
            "stories": int(train_stories),
            "sha256": _sha256_file(train_path),
        },
        "validation": {
            "file": "val.bin",
            "dtype": "uint16",
            "tokens": int(val_tokens.size),
            "stories": int(val_stories),
            "sha256": _sha256_file(val_path),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote manifest: {manifest_path}")
    print(json.dumps(manifest, indent=2))
    # Hugging Face `datasets` streaming on Windows/Python 3.12 can raise in a
    # multiprocess.ResourceTracker finalizer after all outputs are flushed,
    # turning a successful build into exit code 1. All files are closed and the
    # manifest is written above, so exit cleanly without running that finalizer.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
