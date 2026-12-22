#!/usr/bin/env python3
"""Grep-check forbidding 'guarantee*' overclaims in generated model cards and docs (S10)."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_PATTERNS = [
    ("guarantee*", re.compile(r"\bguarante\w*\b", re.IGNORECASE)),
    ("first-claim", re.compile(r"\b(the first|is first|first ever|we are the first|first to|first-of-its-kind|novel first)\b", re.IGNORECASE)),
    ("overclaim", re.compile(r"\b(zero[- ]risk|no risk|always safe|100(%| percent) safe|field-ready|proven safe)\b", re.IGNORECASE)),
]


def scan_paths(paths: list[Path]) -> list[tuple[str, int, str]]:
    violations: list[tuple[str, int, str]] = []
    for p in paths:
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), start=1):
            for label, rx in FORBIDDEN_PATTERNS:
                if rx.search(line):
                    violations.append((str(p), lineno, f"[{label}] {line.strip()}"))
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Forbid 'guarantee*' language in model cards and docs.")
    parser.add_argument("--root", default=None)
    args = parser.parse_args(argv)

    if args.root is not None:
        base = Path(args.root)
        targets = sorted([*base.rglob("*.md"), *base.rglob("*.html")]) if base.is_dir() else [base]
    else:
        targets = sorted(
            {
                *list((ROOT / "docs").rglob("*.md")),
                *list((ROOT / "docs").rglob("*.html")),
                *[ROOT / name for name in ("README.md", "INTERFACE.md", "REPORT.md", "QUESTIONS.md")],
                ROOT / "fixtures" / "README.md",
            }
        )
    violations = scan_paths(targets)
    if violations:
        print(f"FAIL: Found {len(violations)} forbidden claim(s):", file=sys.stderr)
        for path, ln, line in violations:
            print(f"  {path}:{ln}: {line}", file=sys.stderr)
        return 1
    print(f"OK: Scanned {len(targets)} markdown file(s); zero forbidden 'guarantee*' claims.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
