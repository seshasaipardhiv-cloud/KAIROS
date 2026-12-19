#!/usr/bin/env python3
"""Static offline enforcement check: ensure m1-data runtime code contains no network/LLM/CDN calls."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_IMPORTS = {
    "requests",
    "urllib",
    "http",
    "httpx",
    "aiohttp",
    "socket",
    "openai",
    "anthropic",
    "boto3",
    "ftplib",
    "paramiko",
}


def check_source_tree(src_dir: Path) -> list[str]:
    issues: list[str] = []
    for py_file in sorted(src_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in FORBIDDEN_IMPORTS:
                        issues.append(f"{py_file}:{node.lineno}: forbidden import '{alias.name}'")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in FORBIDDEN_IMPORTS:
                    issues.append(f"{py_file}:{node.lineno}: forbidden import from '{node.module}'")
    return issues


def main() -> int:
    issues = check_source_tree(ROOT / "src")
    if issues:
        for msg in issues:
            print(msg, file=sys.stderr)
        return 1
    print("OK: Zero network/LLM imports found in src/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
