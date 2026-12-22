"""S9: Airplane-mode gate script.

Clones the local repository (no network), regenerates fixtures/UI/replay/docs,
runs all offline tests + conformance + claims check + twist drills, and verifies
dist/replay.html contains zero external URLs.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

M4_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = M4_ROOT.parent

EXTERNAL_URL_RE = re.compile(
    r"(https?://|wss?://|ftp://|cdn\.|fonts\.googleapis|unpkg\.com|jsdelivr|XMLHttpRequest|fetch\s*\(\s*[\"'](?:https?:|wss?:|ftp:|//))",
    re.IGNORECASE,
)


def scan_html_no_external_urls(html_path: Path) -> list[str]:
    text = html_path.read_text(encoding="utf-8", errors="ignore")
    hits: list[str] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if "Offline policy violation" in line:
            continue
        if "opt-in-online" in line or "KAIROS_OPT_IN_ONLINE" in line:
            continue
        for m in EXTERNAL_URL_RE.finditer(line):
            hits.append(f"{html_path.name}:{lineno}: forbidden reference '{m.group(0)}'")
    return hits


def scan_dist_no_external_urls(dist_dir: Path) -> list[str]:
    """Scan all HTML and JS assets in dist/ for unguarded external URLs."""
    hits: list[str] = []
    for p in sorted(dist_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in {".html", ".js"}:
            hits.extend(scan_html_no_external_urls(p))
    return hits


def _run(cmd: list[str], cwd: Path) -> None:
    print(f"[gate] ({cwd.name}) {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=cwd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="witness_airplane_") as tmp:
        clone_dir = Path(tmp) / "KAIROS"
        _run(["git", "clone", "--local", "--no-hardlinks", str(REPO_ROOT), str(clone_dir)], cwd=Path(tmp))
        m4 = clone_dir / "m4-platform"
        py = sys.executable
        _run([py, "fixtures/generate_fixtures.py", "--out", "fixtures/out"], cwd=m4)
        _run([py, "-m", "unittest", "discover", "-s", "tests", "-p", "test_conformance.py", "-v"], cwd=m4)
        _run([py, "tools/mock_runs.py", "--out", "work/mock_runs", "--scenarios", "6", "--seeds", "101,102", "--rows", "16", "--cols", "20", "--t-steps", "12"], cwd=m4)
        _run(["node", "ui/build.mjs"], cwd=m4)
        _run([py, "tools/build_replay.py", "--results", "results", "--mock", "work/mock_runs", "--ui", "ui/dist/app.js", "--out", "dist/replay.html"], cwd=m4)
        url_hits = scan_dist_no_external_urls(m4 / "dist")
        if url_hits:
            raise RuntimeError("External URL/network reference found in dist/:\n" + "\n".join(url_hits))
        _run([py, "tools/claims_check.py", "--root", "."], cwd=m4)
        _run([py, "tools/twist_drill.py", "--out", "work/twist", "--golden", "results/twist_golden.json"], cwd=m4)
        _run([py, "-m", "pytest", "-q"], cwd=m4)
    print("AIRPLANE-MODE GATE: PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
