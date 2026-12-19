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
    ("first-claim", re.compile(r"\b(the first|is first|first ever|we are the first|first to)\b", re.IGNORECASE)),
]


def scan_paths(paths: list[Path]) -> list[tuple[str, int, str, str]]:
    violations: list[tuple[str, int, str, str]] = []
    for p in paths:
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), start=1):
            for label, rx in PATTERNS:
                if rx.search(line):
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
        # PRIOR_ART.md quotes exact published arXiv titles verbatim and is excluded from the claim-word scan.
        targets = sorted(
            {
                *[ROOT / f for f in ("README.md", "INTERFACE.md", "REPORT.md", "QUESTIONS.md", "KILL_CRITERIA.md")],
                *(list((ROOT / "artifacts").rglob("*.md")) if (ROOT / "artifacts").is_dir() else []),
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
