#!/usr/bin/env python3
"""Grep-check forbidding 'guarantee*' overclaims in generated model cards and docs (S10)."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_RE = re.compile(r"\bguarante\w*\b", re.IGNORECASE)


def scan_paths(paths: list[Path]) -> list[tuple[str, int, str]]:
    violations: list[tuple[str, int, str]] = []
    for p in paths:
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if FORBIDDEN_RE.search(line):
                violations.append((str(p), lineno, line.strip()))
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Forbid 'guarantee*' language in model cards and docs.")
    parser.add_argument("--root", default=str(ROOT / "docs"))
    args = parser.parse_args(argv)

    base = Path(args.root)
    targets = sorted(base.rglob("*.md")) if base.is_dir() else [base]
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
