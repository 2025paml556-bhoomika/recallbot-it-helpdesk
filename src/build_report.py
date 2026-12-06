"""Build report.md and report.pdf from docs/report/*.md.

Steps:
  1. Join the parts in file order.
  2. Replace each <<TABLE:name>> marker with a table from src/report_tables.py.
  3. Replace each <<PROMPT:...>> marker with the text of a skills file or a
     prompt constant, in a code block.
  4. Render docs/report/diagram.mmd to build/diagram_pipeline.png with Mermaid.
  5. Convert to HTML with pandoc, then print to PDF with Chrome (headless).
  6. Count the pages. The main body must be at most 8 pages.

    uv run python -m src.build_report            writes report.md and report.pdf
    uv run python -m src.build_report --md-only  writes report.md only
"""

from __future__ import annotations

import argparse
import importlib
import re
import subprocess
import sys
from pathlib import Path

from src.config import ROOT
from src.report_tables import TABLES

PARTS = ROOT / "docs" / "report"
BUILD = ROOT / "build"
REPORT_MD = ROOT / "report.md"
REPORT_PDF = ROOT / "report.pdf"
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
MAIN_BODY_LIMIT = 8
# Page 184 mm wide at 96 dpi is about 695 px. Mermaid labels are 16 px.
PAGE_WIDTH_PX = 695
DIAGRAM_FONT_PX = 16
MIN_LABEL_PT = 6.0

STYLE = """
@page { size: A4; margin: 12mm 13mm; }
body { font: 9pt/1.32 Calibri, 'Segoe UI', sans-serif; color: #111; }
h1 { font-size: 15pt; margin: 0 0 4px; }
h2 { font-size: 12pt; margin: 10px 0 3px; border-bottom: 1px solid #999; }
h3 { font-size: 10.5pt; margin: 8px 0 2px; }
p, li { margin: 2px 0; }
ul { margin: 2px 0; padding-left: 16px; }
table { border-collapse: collapse; margin: 4px 0; font-size: 7.6pt; width: 100%; }
th, td { border: 1px solid #888; padding: 1px 3px; vertical-align: top; }
th { background: #e8e8e8; }
code { font: 7.8pt Consolas, monospace; }
pre { font: 7pt/1.2 Consolas, monospace; white-space: pre-wrap; background: #f4f4f4; padding: 3px; margin: 3px 0; }
pre code { font-size: 7pt; }
img { max-width: 100%; }
img[alt="Input tokens per turn"] { display: block; margin: 0 auto; max-height: 230pt; width: auto; }
img[alt="Architecture"] { display: block; margin: 0 auto; max-height: 392pt; width: auto; }
.pb { page-break-before: always; }
"""


def _prompt_text(spec: str) -> str:
    """The text a <<PROMPT:...>> marker names. A path, or py:module:NAME."""
    if spec.startswith("py:"):
        _, module, name = spec.split(":")
        return str(getattr(importlib.import_module(module), name)).strip()
    return (ROOT / spec).read_text(encoding="utf-8").strip()


def expand(text: str) -> str:
    """Replace the table and prompt markers."""

    def table(match: re.Match) -> str:
        return TABLES[match.group(1)]()

    def prompt(match: re.Match) -> str:
        body = _prompt_text(match.group(1))
        fence = "~~~~" if "```" in body else "```"
        return f"{fence}text\n{body}\n{fence}"

    text = re.sub(r"<<TABLE:(\w+)>>", table, text)
    text = re.sub(r"<<PROMPT:([^>]+)>>", prompt, text)
    log_lines = sum(1 for _ in (ROOT / "logs" / "calls.jsonl").open(encoding="utf-8"))
    return text.replace("<<LOG_LINES>>", f"{log_lines:,}")


def _diagram_size(page: Path) -> tuple[int, int]:
    """The width and height of the rendered SVG, read from its viewBox."""
    dom = subprocess.run(
        [str(CHROME), "--headless=new", "--disable-gpu", "--no-sandbox", "--virtual-time-budget=20000",
         f"--user-data-dir={BUILD / 'profile'}", "--dump-dom", page.as_uri()],
        check=False, capture_output=True, timeout=120,
    ).stdout.decode("utf-8", errors="replace")
    if "Syntax error" in dom or "<svg" not in dom:
        raise SystemExit("Mermaid did not render docs/report/diagram.mmd. Check the syntax.")
    match = re.search(r'<svg[^>]*viewBox="[-\d.]+ [-\d.]+ ([\d.]+) ([\d.]+)"', dom)
    if not match:
        raise SystemExit("The rendered SVG has no viewBox.")
    return int(float(match.group(1))) + 20, int(float(match.group(2))) + 20


def _write_diagram_page() -> Path:
    BUILD.mkdir(exist_ok=True)
    source = (PARTS / "diagram.mmd").read_text(encoding="utf-8")
    page = BUILD / "diagram.html"
    page.write_text(
        '<!doctype html><meta charset="utf-8"><body style="margin:0;background:#fff">'
        f'<pre class="mermaid">{source}</pre><script src="mermaid.min.js"></script>'
        '<script>mermaid.initialize({startOnLoad:true,flowchart:{useMaxWidth:false,htmlLabels:true,nodeSpacing:20,rankSpacing:25,padding:6}});</script>',
        encoding="utf-8",
    )
    return page


def label_size_pt(width: int) -> float:
    """How big a 16 px Mermaid label prints once the PNG is fitted to the page."""
    return DIAGRAM_FONT_PX * min(1.0, PAGE_WIDTH_PX / width) * 0.75


def render_diagram() -> Path:
    """Render docs/report/diagram.mmd to a PNG with the local Mermaid script."""
    page = _write_diagram_page()
    width, height = _diagram_size(page)
    printed_pt = label_size_pt(width)
    print(f"diagram {width}x{height} px, labels print at about {printed_pt:.1f} pt")
    if printed_pt < MIN_LABEL_PT:
        raise SystemExit(f"Diagram labels would print at {printed_pt:.1f} pt. Narrow docs/report/diagram.mmd.")
    png = BUILD / "diagram_pipeline.png"
    png.unlink(missing_ok=True)
    subprocess.run(
        [str(CHROME), "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
         f"--window-size={width},{height}", "--force-device-scale-factor=1", "--virtual-time-budget=20000",
         f"--user-data-dir={BUILD / 'profile'}", f"--screenshot={png}", page.as_uri()],
        check=False, capture_output=True, timeout=120,
    )
    if not png.exists():
        raise SystemExit("The diagram was not rendered. Check build/diagram.html in Chrome.")
    return png


def assemble_markdown() -> str:
    names = sorted(p for p in PARTS.glob("0*.md"))
    joined = "\n\n".join(p.read_text(encoding="utf-8").strip() for p in names)
    # The appendices start on a new page.
    joined = joined.replace("## Appendix A.", '<div class="pb"></div>\n\n## Appendix A.', 1)
    joined = joined.replace("<<DIAGRAM>>", "![Architecture](build/diagram_pipeline.png)")
    return expand(joined)


def to_pdf(markdown: str) -> None:
    BUILD.mkdir(exist_ok=True)
    md_path = BUILD / "report_full.md"
    md_path.write_text(markdown, encoding="utf-8")
    style = BUILD / "style.css"
    style.write_text(STYLE, encoding="utf-8")
    html = BUILD / "report.html"
    subprocess.run(
        ["pandoc", str(md_path), "-f", "gfm+raw_html", "-t", "html5", "-s", "--metadata", "title=RecallBot V06",
         "-c", "style.css", "--resource-path", str(ROOT), "-o", str(html)],
        check=True, cwd=ROOT,
    )
    # pandoc adds a title block. The report has its own h1.
    text = html.read_text(encoding="utf-8")
    text = re.sub(r'<header id="title-block-header">.*?</header>', "", text, flags=re.S)
    # The HTML file is in build/. Chrome resolves image paths from that folder.
    # The report uses paths from the project root, so go up one folder.
    text = re.sub(r'(<img src=")(?!https?:|file:|data:|\.\./)', r"\1../", text)
    html.write_text(text, encoding="utf-8")
    REPORT_PDF.unlink(missing_ok=True)
    subprocess.run(
        [str(CHROME), "--headless=new", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer",
         "--virtual-time-budget=15000", f"--user-data-dir={BUILD / 'profile'}",
         f"--print-to-pdf={REPORT_PDF}", "--allow-file-access-from-files", html.as_uri()],
        check=False, capture_output=True, timeout=180,
    )
    if not REPORT_PDF.exists():
        raise SystemExit("Chrome wrote no PDF.")


def page_counts() -> tuple[int, int | None]:
    """(total pages, page where Appendix A starts)."""
    from pypdf import PdfReader

    reader = PdfReader(str(REPORT_PDF))
    start = None
    for number, page in enumerate(reader.pages, 1):
        if "Appendix A. AI-use declaration" in (page.extract_text() or ""):
            start = number
            break
    return len(reader.pages), start


def main() -> None:
    parser = argparse.ArgumentParser(description="Build report.md and report.pdf")
    parser.add_argument("--md-only", action="store_true")
    parser.add_argument("--measure", action="store_true", help="print the diagram size and stop")
    args = parser.parse_args()
    if args.measure:
        width, height = _diagram_size(_write_diagram_page())
        print(f"diagram {width}x{height} px, labels print at about {label_size_pt(width):.1f} pt")
        return
    if not args.md_only:
        render_diagram()
    markdown = assemble_markdown()
    REPORT_MD.write_text(markdown, encoding="utf-8")
    print(f"wrote {REPORT_MD.relative_to(ROOT)} ({len(markdown.split())} words)")
    if args.md_only:
        return
    to_pdf(markdown)
    total, appendix = page_counts()
    body = (appendix - 1) if appendix else total
    print(f"wrote {REPORT_PDF.relative_to(ROOT)}: {total} pages, main body {body} pages (limit {MAIN_BODY_LIMIT})")
    if body > MAIN_BODY_LIMIT:
        print("MAIN BODY IS TOO LONG", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
