"""Sync benchmark code, data, results, figures, and environment into ``paper/``.

Run from anywhere:

    python paper/sync_artifact.py

The workspace root stays the source of truth (``results/`` is append-only), and
``paper/`` is a self-contained, structured snapshot for the manuscript. Copies
into ``paper/`` may be refreshed as new verified runs complete; original
timestamped run directories under ``results/`` are never modified.
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
DEST = WORKSPACE_ROOT / "paper"

CODE_FILES = [
    "AGENTS.md",
    "activations/__init__.py",
    "activations/crunchrelu.py",
    "activations/crunchrelu_variants.py",
    "activations/cubic_polyrelu.py",
    "models/__init__.py",
    "models/gpt.py",
    "models/prepare_data.py",
    "models/train_llm.py",
    "benchmarks/__init__.py",
    "benchmarks/verify_activation.py",
    "benchmarks/analyze_llm_runs.py",
    "benchmarks/plot_llm_runs.py",
    "benchmarks/paper_report.py",
    "benchmarks/plot_activation_shapes.py",
    "benchmarks/build_paper_assets.py",
]

POLYCRUNCH_FILES = [
    "pyproject.toml",
    "README.md",
    "CHANGELOG.md",
    "PROVENANCE.md",
    "LICENSE",
    ".gitignore",
]

DATA_FILES = [
    "tinystories_bpe8k/metadata.json",
    "tinystories_bpe8k/tokenizer.json",
    "tinystories_bpe8k/train.bin",
    "tinystories_bpe8k/val.bin",
]

IGNORE_NAMES = {"__pycache__", ".git", ".pytest_cache", ".mypy_cache"}
BINARY_SUFFIXES = {
    ".bin",
    ".png",
    ".jpg",
    ".jpeg",
    ".pdf",
    ".whl",
    ".gz",
    ".zip",
    ".npy",
    ".npz",
    ".pt",
    ".pth",
    ".ico",
    ".woff",
    ".woff2",
}


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def normalize_text_tree(root: Path) -> int:
    """Convert text files to LF so the SHA-256 manifest verifies on every OS.

    The live workspace under `results/` is append-only and untouched; only the
    snapshot copies in `paper/` are normalized for cross-platform checkout.
    """
    changed = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in IGNORE_NAMES for part in rel.parts):
            continue
        if path.name == "MANIFEST.sha256" or path.suffix.lower() in BINARY_SUFFIXES:
            continue
        data = path.read_bytes()
        if b"\x00" in data:
            continue
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            continue
        normalized = text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")
        if normalized != data:
            path.write_bytes(normalized)
            changed += 1
    return changed


def copy_filtered_tree(src: Path, dst: Path) -> None:
    for path in sorted(src.rglob("*")):
        if any(part in IGNORE_NAMES for part in path.parts):
            continue
        if path.is_dir():
            continue
        if path.suffix == ".pyc":
            continue
        copy_file(path, dst / path.relative_to(src))


def run(cmd: list[str], cwd: Path | None = None, timeout: int = 60) -> str:
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        return (proc.stdout or "") + (proc.stderr or "")
    except Exception as exc:  # pragma: no cover - environment dependent
        return f"ERROR: {type(exc).__name__}: {exc}\n"


def capture_environment() -> None:
    env_dir = DEST / "environment"
    env_dir.mkdir(parents=True, exist_ok=True)

    import torch

    info = {
        "captured": datetime.now().isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version()
        if torch.backends.cudnn.is_available()
        else None,
    }
    try:
        import triton

        info["triton"] = getattr(triton, "__version__", "unknown")
    except Exception as exc:
        info["triton"] = f"unavailable: {exc}"
    from importlib import metadata

    for mod in ("datasets", "tokenizers", "transformers", "numpy", "polycrunch", "matplotlib"):
        try:
            info[mod] = metadata.version(mod)
        except Exception as exc:
            info[mod] = f"unavailable: {exc}"
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu"] = {
            "name": props.name,
            "vram_gb": round(props.total_memory / (1024**3), 2),
            "compute_capability": list(torch.cuda.get_device_capability(0)),
            "bf16_supported": torch.cuda.is_bf16_supported(),
            "device_count": torch.cuda.device_count(),
        }
    info["nvidia_smi"] = run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,power.limit",
            "--format=csv",
        ]
    ).strip()
    (env_dir / "environment.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8", newline="\n"
    )

    freeze = run([sys.executable, "-m", "pip", "freeze"], timeout=120)
    (env_dir / "pip-freeze.txt").write_text(freeze, encoding="utf-8", newline="\n")

    git_lines = []
    for name in ("polycrunch", "CrunchReLU-Test-Suite"):
        repo = WORKSPACE_ROOT / name
        git_lines.append(f"== {name} ==")
        git_lines.append(run(["git", "log", "-1", "--oneline"], cwd=repo).strip())
        git_lines.append(run(["git", "status", "--short"], cwd=repo).strip() or "(clean)")
    git_lines.append("== workspace (not a git repo) ==")
    (env_dir / "git-info.txt").write_text(
        "\n".join(git_lines) + "\n", encoding="utf-8", newline="\n"
    )


def sync_code() -> None:
    code = DEST / "code"
    for rel in CODE_FILES:
        src = WORKSPACE_ROOT / rel
        if not src.exists():
            print(f"WARN: missing code file {src}")
            continue
        copy_file(src, code / rel)

    poly_src = WORKSPACE_ROOT / "polycrunch"
    poly_dst = code / "polycrunch-0.4.0"
    for rel in POLYCRUNCH_FILES:
        src = poly_src / rel
        if src.exists():
            copy_file(src, poly_dst / rel)
    copy_filtered_tree(poly_src / "src", poly_dst / "src")
    wheel = poly_src / "dist" / "polycrunch-0.4.0-py3-none-any.whl"
    if wheel.exists():
        copy_file(wheel, poly_dst / "dist" / wheel.name)

    data_dst = DEST / "data"
    for rel in DATA_FILES:
        src = WORKSPACE_ROOT / "data" / rel
        if src.exists():
            copy_file(src, data_dst / rel)


def sync_results() -> None:
    src_root = WORKSPACE_ROOT / "results"
    dst_root = DEST / "results"
    dst_root.mkdir(parents=True, exist_ok=True)
    for src in sorted(src_root.rglob("*")):
        if any(part in IGNORE_NAMES for part in src.parts):
            continue
        if src.is_dir():
            continue
        rel = src.relative_to(src_root)
        copy_file(src, dst_root / rel)

    # Refresh the PNG mirror under figures/<run_dir>/.
    fig_root = DEST / "figures"
    for src in sorted(src_root.rglob("*.png")):
        rel = src.relative_to(src_root)
        copy_file(src, fig_root / rel)

    # Machine-readable index of every copied run subdirectory.
    index = []
    for run_dir in sorted(p for p in src_root.iterdir() if p.is_dir()):
        subs = []
        for sub in sorted(p for p in run_dir.iterdir() if p.is_dir()):
            summary_path = sub / "summary.json"
            status = "incomplete"
            activation = None
            seed = None
            val_loss = None
            if summary_path.exists():
                try:
                    summary = json.loads(summary_path.read_text(encoding="utf-8"))
                    status = summary.get("status", "unknown")
                    activation = summary.get("config", {}).get("activation")
                    seed = summary.get("config", {}).get("seed")
                    val_loss = (
                        summary.get("validation", {}).get("final", {}).get("val_loss")
                    )
                except Exception:
                    status = "unreadable"
            subs.append(
                {
                    "subdir": sub.name,
                    "status": status,
                    "activation": activation,
                    "seed": seed,
                    "final_val_loss": val_loss,
                }
            )
        index.append({"run_dir": run_dir.name, "runs": subs})
    (DEST / "results_index.json").write_text(
        json.dumps(index, indent=2), encoding="utf-8", newline="\n"
    )


def write_manifest() -> None:
    manifest = DEST / "MANIFEST.sha256"
    lines = []
    for path in sorted(DEST.rglob("*")):
        if not path.is_file() or path.name == manifest.name:
            continue
        rel_path = path.relative_to(DEST)
        if any(part in IGNORE_NAMES for part in rel_path.parts):
            continue
        rel = rel_path.as_posix()
        h = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                h.update(chunk)
        lines.append(f"{h.hexdigest()}  {rel}")
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Manifest: {manifest} ({len(lines)} files)")


def main() -> int:
    (DEST / "manuscript").mkdir(parents=True, exist_ok=True)
    sync_code()
    sync_results()
    capture_environment()
    normalized = normalize_text_tree(DEST)
    if normalized:
        print(f"Normalized LF line endings in {normalized} text files")
    write_manifest()
    print(f"Synced artifact snapshot into {DEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
