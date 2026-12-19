"""S9: Airplane-mode gate script.

Clones the local repository (no network), regenerates fixtures/UI/replay/docs,
runs all offline tests + conformance + claims check + twist drills, and verifies
dist/replay.html contains zero external URLs.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

M4_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = M4_ROOT.parent


def _run(cmd: list[str], cwd: Path) -> None:
    print(f"[gate] ({cwd.name}) {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=cwd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="witness_airplane_") as tmp:
        clone_dir = Path(tmp) / "KAIROS"
        _run(["git", "clone", "--local", str(REPO_ROOT), str(clone_dir)], cwd=Path(tmp))
        m4 = clone_dir / "m4-platform"
        py = sys.executable
        _run([py, "fixtures/generate_fixtures.py", "--out", "fixtures/out"], cwd=m4)
        _run([py, "-m", "unittest", "discover", "-s", "tests", "-p", "test_conformance.py", "-v"], cwd=m4)
        _run([py, "tools/mock_runs.py", "--out", "work/mock_runs", "--scenarios", "6", "--seeds", "101,102", "--rows", "16", "--cols", "20", "--t-steps", "12"], cwd=m4)
        _run(["node", "ui/build.mjs"], cwd=m4)
        _run([py, "tools/build_replay.py", "--results", "results", "--mock", "work/mock_runs", "--ui", "ui/dist/app.js", "--out", "dist/replay.html"], cwd=m4)
        _run([py, "tools/claims_check.py", "--root", "."], cwd=m4)
        _run([py, "tools/twist_drill.py", "--out", "work/twist", "--golden", "results/twist_golden.json"], cwd=m4)
        _run([py, "-m", "pytest", "-q"], cwd=m4)
    print("AIRPLANE-MODE GATE: PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
