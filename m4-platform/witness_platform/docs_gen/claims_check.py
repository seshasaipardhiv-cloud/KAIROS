"""S8: claims_check.py — fails if cited local paths are missing or forbidden overclaims appear."""

from __future__ import annotations

import re
from pathlib import Path

# Match explicit inline code citations like `results/eval_summary.json` or `docs/TOOLCHAIN_SPIKE.md`
CITE_RE = re.compile(
    r"`((?:results|docs|tools|ui|fixtures|witness_platform|contracts|vendor|m1-data|m2-physics|m3-decision)/[A-Za-z0-9_./\-]+\.[A-Za-z0-9]+)`"
)
SIBLING_PREFIXES = ("contracts/", "m1-data/", "m2-physics/", "m3-decision/")
PENDING_RE = re.compile(r"\bpending\b", re.IGNORECASE)
FORBIDDEN_CLAIM_RE = re.compile(
    r"\b(?:guarantees?|guaranteed|zero[- ]risk|always\s+safe)\b",
    re.IGNORECASE,
)
FIRST_CLAIM_RE = re.compile(r"\bfirst\b", re.IGNORECASE)
NEGATION_RE = re.compile(r"\b(?:not|never|no|without|neither|nor|cannot|forbids?)\b", re.IGNORECASE)


def check_cited_paths(root: Path, docs: list[Path] | None = None) -> list[str]:
    root = root.resolve()
    targets = docs if docs is not None else sorted((root / "docs").glob("*.md"))
    issues: list[str] = []
    for doc in targets:
        if not doc.is_file():
            issues.append(f"Doc file missing: {doc}")
            continue
        text = doc.read_text(encoding="utf-8")
        try:
            label = str(doc.relative_to(root))
        except ValueError:
            label = str(doc)
        for lineno, line in enumerate(text.splitlines(), 1):
            is_pending = bool(PENDING_RE.search(line))
            for match in CITE_RE.finditer(line):
                rel = match.group(1)
                # Skip wildcard/placeholder patterns and pending teammate deliverables
                if "*" in rel or "<" in rel:
                    candidate = None
                elif rel.startswith(SIBLING_PREFIXES):
                    candidate = None if (is_pending and not rel.startswith("contracts/")) else (root.parent / rel)
                else:
                    candidate = root / rel
                if candidate is not None and not candidate.exists():
                    issues.append(f"{label}:{lineno}: missing cited path `{rel}`")
            if FORBIDDEN_CLAIM_RE.search(line):
                issues.append(f"{label}:{lineno}: forbidden overclaim term in: {line.strip()}")
            if FIRST_CLAIM_RE.search(line) and not NEGATION_RE.search(line):
                issues.append(f"{label}:{lineno}: unqualified 'first' claim in: {line.strip()}")
    return issues
