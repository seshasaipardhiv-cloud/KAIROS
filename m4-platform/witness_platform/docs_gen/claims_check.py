"""S8: claims_check.py — fails if any cited local file path in markdown docs is missing."""

from __future__ import annotations

import re
from pathlib import Path

# Match explicit inline code citations like `results/eval_summary.json` or `docs/TOOLCHAIN_SPIKE.md`
CITE_RE = re.compile(
    r"`((?:results|docs|tools|ui|fixtures|witness_platform|contracts|vendor)/[A-Za-z0-9_./\-]+\.[A-Za-z0-9]+)`"
)


def check_cited_paths(root: Path, docs: list[Path] | None = None) -> list[str]:
    root = root.resolve()
    targets = docs if docs is not None else sorted((root / "docs").glob("*.md"))
    missing: list[str] = []
    for doc in targets:
        if not doc.is_file():
            missing.append(f"Doc file missing: {doc}")
            continue
        text = doc.read_text(encoding="utf-8")
        for match in CITE_RE.finditer(text):
            rel = match.group(1)
            # Skip wildcard/placeholder patterns and cross-repo sibling references
            if "*" in rel or "<" in rel or rel.startswith("contracts/"):
                candidate = root.parent / rel if rel.startswith("contracts/") else None
            else:
                candidate = root / rel
            if candidate is not None and not candidate.exists():
                try:
                    label = str(doc.relative_to(root))
                except ValueError:
                    label = str(doc)
                missing.append(f"{label}: missing cited path `{rel}`")
    return missing
