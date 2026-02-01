"""
Pipeline script: download a hosted PDF from a URL, extract tables (tabula) and text content, save to file.

Requires: tabula-py (needs Java on PATH for table extraction), pdfplumber.
Usage:
  python -m pipeline.extract_pdf_content <url> [--output FILE]
"""

import argparse
import os
import sys
import tempfile
from contextlib import redirect_stderr
from pathlib import Path

import requests

# Optional deps: fail with clear message if missing (suppress jpype/subprocess noise)
try:
    with open(os.devnull, "w") as devnull:
        with redirect_stderr(devnull):
            import tabula
except ImportError:
    tabula = None
try:
    import pdfplumber
except ImportError:
    pdfplumber = None


def download_pdf(url: str, dest: Path, timeout: int = 60) -> None:
    """Download PDF from URL to dest path."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15",
        "Accept": "application/pdf,*/*",
    }
    r = requests.get(url, headers=headers, timeout=timeout, stream=True)
    r.raise_for_status()
    dest.write_bytes(r.content)


def extract_tables_tabula(pdf_path: Path) -> str:
    """Extract tables using tabula-py. Returns markdown-like text."""
    if tabula is None:
        return "# Tables (tabula-py not installed; pip install tabula-py)\n"
    try:
        with open(os.devnull, "w") as devnull:
            with redirect_stderr(devnull):
                dfs = tabula.read_pdf(str(pdf_path), pages="all", multiple_tables=True)
    except Exception as e:
        return f"# Tables (tabula error: {e})\n"
    if not dfs:
        return "# Tables\n(No tables detected.)\n\n"
    out = ["# Tables (tabula)\n"]
    for i, df in enumerate(dfs):
        out.append(f"## Table {i + 1}\n")
        try:
            out.append(df.to_markdown(index=False))
        except AttributeError:
            out.append(df.to_string())
        out.append("\n\n")
    return "\n".join(out)


def extract_text_pdfplumber(pdf_path: Path) -> str:
    """Extract plain text using pdfplumber."""
    if pdfplumber is None:
        return "# Text (pdfplumber not installed; pip install pdfplumber)\n"
    out = ["# Text content\n"]
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text()
                if text and text.strip():
                    out.append(f"## Page {i + 1}\n")
                    out.append(text.strip())
                    out.append("\n\n")
    except Exception as e:
        out.append(f"(Error: {e})\n")
    return "\n".join(out) if len(out) > 1 else "\n".join(out)


def extract_pdf_content_from_url(url: str, timeout: int = 60) -> str:
    """
    Download PDF from url, extract text (pdfplumber) and tables (tabula).
    Returns extracted content as string. Does not write to file.
    """
    if not url.strip().lower().startswith(("http://", "https://")):
        raise ValueError("URL must start with http:// or https://")

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        download_pdf(url, tmp_path)
        text_section = extract_text_pdfplumber(tmp_path)
        tables_section = extract_tables_tabula(tmp_path)
        return (text_section + "\n\n" + tables_section).strip()
    except Exception as e:
        return f"(PDF extraction error: {e})"
    finally:
        tmp_path.unlink(missing_ok=True)


def extract_pdf_from_url(url: str, output_path: Path | None = None) -> Path:
    """
    Download PDF from url, extract tables (tabula) and text (pdfplumber), write to file.
    Returns path to the written content file.
    """
    if not url.strip().lower().startswith(("http://", "https://")):
        raise ValueError("URL must start with http:// or https://")

    out_file = output_path or Path("pipeline/extracted_pdf_content.txt")
    out_file = out_file.resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)

    content = extract_pdf_content_from_url(url)
    out_file.write_text(content, encoding="utf-8")
    return out_file


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download a hosted PDF from URL, extract tables (tabula) and text, save to file."
    )
    parser.add_argument("url", help="URL of the hosted PDF")
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=None,
        help="Output file path (default: pipeline/extracted_pdf_content.txt)",
    )
    args = parser.parse_args()

    if pdfplumber is None:
        print("Missing dependency. Install with: pip install pdfplumber", file=sys.stderr)
        return 1

    try:
        path = extract_pdf_from_url(args.url, args.output)
        print(f"Content saved to: {path}")
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
