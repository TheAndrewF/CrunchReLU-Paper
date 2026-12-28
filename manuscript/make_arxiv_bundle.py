"""Build the deterministic arXiv source archive for the manuscript.

Run from anywhere after ``fill_from_report.py`` and the LaTeX build have
produced ``main.tex`` and ``generated/``:

    python paper/manuscript/make_arxiv_bundle.py

The archive contains only files required by ``main.tex`` (plus the compiled
``main.pdf`` is intentionally left out; arXiv builds the PDF from source).
"""

from __future__ import annotations

import gzip
import io
import re
import tarfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERSION = "1.0.1"
OUTPUT = HERE / f"arxiv_source_v{VERSION}.tar.gz"
FIXED_MTIME = int(datetime(2026, 12, 28, tzinfo=timezone.utc).timestamp())


def collect_members() -> list[tuple[Path, str]]:
    tex = (HERE / "main.tex").read_text(encoding="utf-8")
    inputs = re.findall(r"\\input\{([^}]+)\}", tex)
    graphics = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    members: list[tuple[Path, str]] = [(HERE / "main.tex", "main.tex")]
    for rel in inputs:
        src = HERE / rel
        if not src.is_file():
            src = HERE / (rel if rel.endswith(".tex") else f"{rel}.tex")
        if not src.is_file():
            raise FileNotFoundError(f"missing \\input target: {rel}")
        arcname = src.relative_to(HERE).as_posix()
        members.append((src, arcname))
    for name in graphics:
        src = HERE / "generated" / "figures" / name
        if not src.is_file():
            raise FileNotFoundError(f"missing figure: {name}")
        members.append((src, f"generated/figures/{name}"))
    return sorted(members, key=lambda item: item[1])


def main() -> int:
    members = collect_members()
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for src, arcname in members:
                data = src.read_bytes()
                info = tarfile.TarInfo(arcname)
                info.size = len(data)
                info.mtime = FIXED_MTIME
                info.mode = 0o644
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                tar.addfile(info, io.BytesIO(data))
    OUTPUT.write_bytes(buffer.getvalue())
    print(f"Wrote {OUTPUT} ({OUTPUT.stat().st_size} bytes, {len(members)} files)")
    for _src, arcname in members:
        print(f"  {arcname}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
