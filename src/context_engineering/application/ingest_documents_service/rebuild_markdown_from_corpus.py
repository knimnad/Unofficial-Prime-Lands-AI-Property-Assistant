"""Rebuild markdown pages from a JSONL crawl corpus.

Why this exists:
- Multiple crawl runs can leave duplicate markdown files for the same URL.
- Old files may contain weak extraction (e.g., nav-only content).
- This script writes exactly one markdown file per URL, deterministically.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import urlparse


def _slugify(value: str) -> str:
    text = re.sub(r"\s+", "-", (value or "").strip().lower())
    text = re.sub(r"[^a-z0-9._-]", "-", text)
    text = re.sub(r"-{2,}", "-", text).strip("-")
    return text or "page"


def _derive_filename(url: str, page_type: str, language: str) -> str:
    parsed = urlparse(url)
    path_parts = [p for p in parsed.path.split("/") if p]
    if path_parts:
        # Drop language suffix if present.
        if path_parts[-1] in {"en", "sin", "tam"}:
            path_parts = path_parts[:-1]
    core = "_".join(_slugify(p) for p in path_parts) if path_parts else "homepage"
    suffix = _slugify(language or "unknown")
    if page_type and page_type != "content_page":
        return f"{_slugify(page_type)}_{core}_{suffix}.md"
    return f"{core}_{suffix}.md"


def _doc_score(doc: Dict[str, Any]) -> int:
    content = str(doc.get("content", "") or "")
    links = doc.get("links", []) or []
    headings = doc.get("headings", []) or []
    score = len(content)
    score += len(links) * 5
    score += len(headings) * 3
    return score


def _render_markdown(doc: Dict[str, Any]) -> str:
    title = doc.get("title") or "Untitled"
    url = doc.get("url") or ""
    depth = doc.get("depth_level", "N/A")
    body = doc.get("content") or ""

    lines: List[str] = []
    lines.append(f"# {title}")
    lines.append("")
    lines.append(f"**URL**: {url}")
    lines.append("")
    lines.append(f"**Depth**: {depth}")
    lines.append("")

    if doc.get("property_id"):
        lines.append(f"**Property ID**: {doc['property_id']}")
        lines.append("")
    if doc.get("price"):
        lines.append(f"**Price**: {doc['price']}")
        lines.append("")
    if doc.get("address"):
        lines.append(f"**Address**: {doc['address']}")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append(str(body).rstrip())
    lines.append("")
    return "\n".join(lines)


def rebuild_markdown(corpus_path: Path, output_dir: Path, clean_output: bool = True) -> int:
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus file not found: {corpus_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    if clean_output:
        for existing in output_dir.glob("*.md"):
            existing.unlink()

    best_by_url: Dict[str, Dict[str, Any]] = {}
    with corpus_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                doc = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_no}: {exc}") from exc

            url = str(doc.get("url", "")).strip()
            if not url:
                continue

            prev = best_by_url.get(url)
            if prev is None or _doc_score(doc) > _doc_score(prev):
                best_by_url[url] = doc

    written = 0
    for url in sorted(best_by_url.keys()):
        doc = best_by_url[url]
        page_type = str(doc.get("page_type", "") or "")
        language = str(doc.get("language", "") or "")
        filename = _derive_filename(url, page_type, language)
        content = _render_markdown(doc)
        (output_dir / filename).write_text(content, encoding="utf-8")
        written += 1

    return written


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Rebuild markdown files from crawl corpus JSONL.")
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("data/primelands_corpus.jsonl"),
        help="Path to corpus JSONL file",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/primelands_markdown"),
        help="Output markdown directory",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Do not delete existing markdown files before writing",
    )
    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()
    count = rebuild_markdown(args.corpus, args.out, clean_output=not args.no_clean)
    print(f"Rebuilt {count} markdown files into {args.out}")


if __name__ == "__main__":
    main()

