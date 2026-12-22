"""Verify or populate offline toolchain manifest for m4-platform."""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

M4_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_PY_PACKAGES = ("numpy", "scipy", "matplotlib", "jsonschema", "pyarrow", "pytest")
OPTIONAL_PY_PACKAGES = ("pandas", "PyYAML")
EXTERNAL_TOOLS = ("node", "npm", "cargo", "rustc", "julia", "zig", "mojo", "make", "tsc", "esbuild")
NATIVE_COMPILERS = ("cargo", "rustc", "julia", "zig", "mojo")


def collect_manifest() -> dict:
    py_pkgs: dict[str, str | None] = {}
    for pkg in REQUIRED_PY_PACKAGES:
        try:
            py_pkgs[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            py_pkgs[pkg] = None
    opt_pkgs: dict[str, str | None] = {}
    for pkg in OPTIONAL_PY_PACKAGES:
        try:
            opt_pkgs[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            opt_pkgs[pkg] = None

    # Record availability without leaking machine-specific absolute user paths
    tools: dict[str, str | None] = {t: ("available" if shutil.which(t) else None) for t in EXTERNAL_TOOLS}
    python_ui_ok = all(v is not None for v in py_pkgs.values()) and tools["node"] is not None
    compilers_ok = all(tools[t] is not None for t in NATIVE_COMPILERS)
    return {
        "platform": platform.system(),
        "python_version": sys.version.split()[0],
        "python_executable": Path(sys.executable).name,
        "python_packages": py_pkgs,
        "optional_python_packages": opt_pkgs,
        "external_tools": tools,
        "python_ui_offline_ok": python_ui_ok,
        "compiled_toolchains_available": compilers_ok,
        "offline_runtime_ok": python_ui_ok,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify offline toolchain or download Python wheelhouse.")
    parser.add_argument("--verify-only", action="store_true", help="Check installed offline dependencies only.")
    parser.add_argument("--download-wheels", action="store_true", help="Download wheelhouse (requires network).")
    parser.add_argument("--manifest", default=str(M4_ROOT / "vendor" / "MANIFEST.json"))
    args = parser.parse_args(argv)

    manifest = collect_manifest()
    mp = Path(args.manifest)
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if args.download_wheels:
        wh = M4_ROOT / "vendor" / "wheelhouse"
        wh.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "pip", "download", "-d", str(wh), "-r", str(M4_ROOT / "requirements.txt")]
        return subprocess.call(cmd)

    missing_py = [k for k, v in manifest["python_packages"].items() if v is None]
    if missing_py:
        print(f"FAIL: missing Python packages: {missing_py}")
        return 1
    if manifest["external_tools"]["node"] is None:
        print("FAIL: node is missing")
        return 1
    print(f"OK: offline toolchain verified -> {mp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
