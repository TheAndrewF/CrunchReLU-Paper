"""Build the deterministic Preprints.org LaTeX source archive.

Preprints.org accepts Microsoft Word or LaTeX. For LaTeX, all files needed to
recreate the PDF must be supplied in a zip archive. This script reuses the
source-file collection logic of ``make_arxiv_bundle.py`` and writes a
deterministic ``.zip`` with ``main.tex`` at the archive root.

The archive is version-neutral because the public artifact release remains
``v1.0.1``: the Preprints.org-ready manuscript is prepared on ``main`` without
creating a new artifact release.

Run after ``fill_from_report.py`` and the LaTeX build have produced
``main.tex`` and ``generated/``:

    python paper/manuscript/make_preprints_bundle.py
"""

from __future__ import annotations

import io
import zipfile
from datetime import datetime
from pathlib import Path

from make_arxiv_bundle import collect_members

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "preprints_source.zip"
FIXED_TIME = datetime(2026, 12, 29, 0, 0, 0).timetuple()[:6]


def main() -> int:
    members = collect_members()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for src, arcname in members:
            info = zipfile.ZipInfo(arcname, date_time=FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            info.create_system = 3
            zf.writestr(info, src.read_bytes(), compresslevel=9)
    OUTPUT.write_bytes(buffer.getvalue())
    print(f"Wrote {OUTPUT} ({OUTPUT.stat().st_size} bytes, {len(members)} files)")
    for _src, arcname in members:
        print(f"  {arcname}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
