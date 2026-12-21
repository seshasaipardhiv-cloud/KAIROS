#!/usr/bin/env python3
"""Static offline enforcement check: zero network/download/LLM imports in m3-decision/ml."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_IMPORTS = {
    "requests",
    "urllib",
    "urllib3",
    "http",
    "httpx",
    "aiohttp",
    "socket",
    "ssl",
    "websocket",
    "websockets",
    "grpc",
    "xmlrpc",
    "openai",
    "anthropic",
    "huggingface_hub",
    "transformers",
    "boto3",
    "ftplib",
}


def check_source_tree(dirs: Path | list[Path]) -> list[str]:
    targets = [dirs] if isinstance(dirs, Path) else list(dirs)
    issues: list[str] = []
    for base in targets:
        if not base.exists():
            continue
        for py_file in sorted(base.rglob("*.py")):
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
    issues = check_source_tree([ROOT / "src", ROOT / "tools", ROOT / "tests"])
    if issues:
        for msg in issues:
            print(msg, file=sys.stderr)
        return 1
    print("OK: Zero network/download/LLM imports found in src/, tools/, and tests/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
