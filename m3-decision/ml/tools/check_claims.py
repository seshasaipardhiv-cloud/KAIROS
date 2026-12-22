#!/usr/bin/env python3
"""Check generated model cards and docs: forbid 'guarantee*' and unqualified 'first' claims."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = [
    ("guarantee*", re.compile(r"\bguarante\w*\b", re.IGNORECASE)),
    ("first-claim", re.compile(r"\b(the first|is first|first ever|we are the first|first to|first-of-its-kind|novel first)\b", re.IGNORECASE)),
    ("overclaim", re.compile(r"\b(zero[- ]risk|no risk|always safe|100(%| percent) safe|field-ready|proven safe)\b", re.IGNORECASE)),
]
_CITATION_TITLE_RE = re.compile(r"^\s*\d+\.\s+.*(?<!\*)\*(?!\*)[^*]+\*(?!\*)")
_ITALIC_TITLE_RE = re.compile(r"(?<!\*)\*(?!\*)[^*]+\*(?!\*)")


def scan_paths(paths: list[Path]) -> list[tuple[str, int, str, str]]:
    violations: list[tuple[str, int, str, str]] = []
    for p in paths:
        if not p.is_file():
            continue
        is_prior_art = p.name == "PRIOR_ART.md"
        text = p.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), start=1):
            # In PRIOR_ART.md, mask only verbatim italicized paper titles inside numbered citations
            check_line = _ITALIC_TITLE_RE.sub("", line) if (is_prior_art and _CITATION_TITLE_RE.match(line)) else line
            for label, rx in PATTERNS:
                if rx.search(check_line):
                    violations.append((str(p), lineno, label, line.strip()))
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check markdown docs and model cards for forbidden claims.")
    parser.add_argument("--root", default=None)
    args = parser.parse_args(argv)
    if args.root is not None:
        base = Path(args.root)
        targets = sorted(base.rglob("*.md")) if base.is_dir() else [base]
    else:
        targets = sorted(
            {
                *[ROOT / f for f in ("README.md", "INTERFACE.md", "REPORT.md", "QUESTIONS.md", "KILL_CRITERIA.md", "PRIOR_ART.md")],
                *(list((ROOT / "artifacts").rglob("*.md")) if (ROOT / "artifacts").is_dir() else []),
                *(list((ROOT / "src").rglob("*.py")) if (ROOT / "src").is_dir() else []),
            }
        )
    violations = scan_paths(targets)
    if violations:
        print(f"FAIL: {len(violations)} forbidden claim(s) found:", file=sys.stderr)
        for path, ln, lbl, line in violations:
            print(f"  [{lbl}] {path}:{ln}: {line}", file=sys.stderr)
        return 1
    print(f"OK: Scanned {len(targets)} markdown file(s); zero forbidden claims.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
