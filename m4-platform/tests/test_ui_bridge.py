from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

M4_ROOT = Path(__file__).resolve().parents[1]
UI_ROOT = M4_ROOT / "ui"


def test_ui_zero_network_static_audit() -> None:
    forbidden = re.compile(
        r"(https?://|wss?://|ftp://|cdn\.|fonts\.googleapis|unpkg\.com|jsdelivr|XMLHttpRequest|fetch\s*\(\s*[\"'](?:https?:|wss?:|ftp:|//))",
        re.IGNORECASE,
    )
    for file in list(UI_ROOT.glob("index.html")) + list((UI_ROOT / "src").glob("*.ts")):
        text = file.read_text(encoding="utf-8")
        # Allow the explicit offline-policy rejection regex literal in engine_bridge.ts
        for lineno, line in enumerate(text.splitlines(), 1):
            if "Offline policy violation" in line or "https?:" in line:
                continue
            if forbidden.search(line):
                raise AssertionError(f"Potential network URL in {file}:{lineno}: {line}")


def test_ui_build_and_wasm_bridge_swap_in() -> None:
    build = subprocess.run(["node", str(UI_ROOT / "build.mjs")], capture_output=True, text=True, check=False)
    assert build.returncode == 0, build.stdout + build.stderr
    bundle = UI_ROOT / "dist" / "app.js"
    assert bundle.is_file()

    forbidden = re.compile(
        r"(https?://|wss?://|ftp://|cdn\.|fonts\.googleapis|unpkg\.com|jsdelivr|XMLHttpRequest)",
        re.IGNORECASE,
    )
    for lineno, line in enumerate(bundle.read_text(encoding="utf-8").splitlines(), 1):
        if "Offline policy violation" in line or "https?:" in line:
            continue
        assert not forbidden.search(line), f"Network reference in built bundle {bundle}:{lineno}: {line}"

    t = subprocess.run(
        ["node", "--test", str(UI_ROOT / "tests" / "bridge.test.mjs")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert t.returncode == 0, t.stdout + t.stderr
