#!/usr/bin/env python3
"""Static offline enforcement check: ensure m1-data code contains no network/LLM/CDN calls."""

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
    "boto3",
    "ftplib",
    "paramiko",
    "webbrowser",
    "poplib",
    "imaplib",
    "smtplib",
    "telnetlib",
    "pycurl",
    "dns",
    "ctypes",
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
                elif isinstance(node, ast.Call):
                    fn = node.func
                    fn_name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                    if fn_name in ("__import__", "import_module") and node.args:
                        arg0 = node.args[0]
                        if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                            top = arg0.value.split(".")[0]
                            if top in FORBIDDEN_IMPORTS:
                                issues.append(f"{py_file}:{node.lineno}: forbidden dynamic import '{arg0.value}'")
                    if fn_name in ("eval", "exec", "getattr") and node.args:
                        a0 = node.args[0]
                        if isinstance(a0, ast.Constant) and isinstance(a0.value, str):
                            if any(tok in a0.value.lower() for tok in ("http://", "https://", "requests", "urllib", "socket")):
                                issues.append(f"{py_file}:{node.lineno}: forbidden dynamic eval/exec/getattr '{a0.value}'")
                    if fn_name in ("read_csv", "read_parquet", "read_json", "execute") and node.args:
                        a0 = node.args[0]
                        if isinstance(a0, ast.Constant) and isinstance(a0.value, str):
                            low_a = a0.value.lower()
                            if "http://" in low_a or "https://" in low_a or "httpfs" in low_a:
                                issues.append(f"{py_file}:{node.lineno}: forbidden remote IO/extension '{a0.value}'")
                    if fn_name in ("run", "Popen", "check_output", "check_call", "call", "system"):
                        for arg in node.args:
                            if isinstance(arg, (ast.List, ast.Tuple)):
                                joined = " ".join(str(el.value) for el in arg.elts if isinstance(el, ast.Constant) and isinstance(el.value, str)).lower()
                            elif isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                                joined = arg.value.lower()
                            else:
                                joined = ""
                            if any(tok in joined for tok in ("curl ", "wget ", "http://", "https://")):
                                issues.append(f"{py_file}:{node.lineno}: forbidden shell network call")
    return issues


def main() -> int:
    scan_dirs = [ROOT / "src", ROOT / "tools", ROOT / "fixtures"]
    issues = check_source_tree(scan_dirs)
    if issues:
        for msg in issues:
            print(msg, file=sys.stderr)
        return 1
    print("OK: Zero network/LLM imports found in src/, tools/, and fixtures/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
