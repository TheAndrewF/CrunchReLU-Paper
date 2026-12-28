"""Render the Markdown manuscript to a MathJax HTML page and optional PDF.

Requires ``markdown`` and ``pymdown-extensions``. PDF export additionally
requires Microsoft Edge (or Chrome) with headless print-to-pdf support and
internet access for the MathJax CDN. The LaTeX source (``main.tex``) remains
the arXiv-oriented source of record; this renderer is for a readable local
preprint.

Usage:
    python paper/manuscript/render_paper.py --pdf
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BROWSERS = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
]

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="author" content="Andrew Arrabal Ferreira">
<title>{title}</title>
<script>
window.MathJax = {{
  tex: {{ inlineMath: [['$', '$'], ['\\\\(', '\\\\)']], displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']], processEscapes: true }},
  options: {{ skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'] }}
}};
</script>
<script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
<style>
@page {{ size: A4; margin: 20mm 18mm; }}
body {{ font-family: Georgia, 'Times New Roman', serif; font-size: 10.5pt; line-height: 1.42; max-width: 820px; margin: 28px auto; color: #111; }}
h1 {{ font-size: 19pt; line-height: 1.2; margin-bottom: 6px; }}
h2 {{ font-size: 14pt; margin-top: 26px; border-bottom: 1px solid #ddd; padding-bottom: 3px; }}
h3 {{ font-size: 11.5pt; margin-top: 18px; }}
p {{ text-align: left; overflow-wrap: break-word; }}
table {{ border-collapse: collapse; margin: 14px auto; font-size: 8.6pt; width: 100%; }}
th, td {{ border-top: 1px solid #999; border-bottom: 1px solid #999; padding: 3px 5px; text-align: left; }}
th {{ background: #f5f5f5; }}
tr:last-child td {{ border-bottom: 1px solid #999; }}
code {{ font-family: Consolas, monospace; font-size: 8.8pt; background: #f5f5f5; padding: 1px 3px; overflow-wrap: anywhere; }}
pre {{ background: #f6f8fa; padding: 9px; overflow-x: auto; font-size: 8.5pt; }}
img {{ max-width: 84%; display: block; margin: 8px auto; }}
figure {{ margin: 18px 0; page-break-inside: avoid; }}
figcaption {{ font-size: 9pt; color: #333; text-align: justify; margin-top: 4px; }}
.math.display {{ overflow-x: auto; }}
.author {{ font-size: 10pt; color: #333; }}
hr {{ border: 0; border-top: 1px solid #ccc; margin: 22px 0; }}
</style>
</head>
<body>
{body}
</body>
</html>
"""


def markdown_to_html(md_text: str) -> str:
    import markdown

    return markdown.markdown(
        md_text,
        extensions=[
            "tables",
            "fenced_code",
            "sane_lists",
            "attr_list",
            "toc",
            "pymdownx.arithmatex",
        ],
        extension_configs={"pymdownx.arithmatex": {"generic": True}},
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--md", type=Path, default=HERE / "paper.md")
    parser.add_argument("--html", type=Path, default=HERE / "paper.html")
    parser.add_argument("--pdf", action="store_true")
    args = parser.parse_args()

    md_text = args.md.read_text(encoding="utf-8")
    # Resolve figures relative to the manuscript directory when copied to HTML.
    md_text = re.sub(r"\]\(generated/figures/", "](generated/figures/", md_text)
    body = markdown_to_html(md_text)
    title_match = re.search(r"^#\s+(.+)$", md_text, flags=re.MULTILINE)
    title = title_match.group(1) if title_match else "CrunchReLU paper"
    html = HTML_TEMPLATE.format(title=title, body=body)
    args.html.parent.mkdir(parents=True, exist_ok=True)
    args.html.write_text(html, encoding="utf-8", newline="\n")
    print(f"Wrote {args.html}")

    if args.pdf:
        browser = next((p for p in BROWSERS if p.exists()), None)
        if browser is None:
            print("No Edge/Chrome browser found; skipped PDF export.")
            return 1
        pdf_path = args.html.with_suffix(".pdf")
        profile = Path(tempfile.mkdtemp(prefix="paper_edge_"))
        try:
            cmd = [
                str(browser),
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                f"--user-data-dir={profile}",
                "--no-pdf-header-footer",
                "--virtual-time-budget=20000",
                f"--print-to-pdf={pdf_path}",
                args.html.resolve().as_uri(),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            if pdf_path.exists() and pdf_path.stat().st_size > 1000:
                print(f"Wrote {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")
            else:
                print("PDF export failed.")
                print(proc.stdout[-1000:])
                print(proc.stderr[-1000:])
                return 1
        finally:
            shutil.rmtree(profile, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
