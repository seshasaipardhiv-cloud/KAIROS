from __future__ import annotations

import json
import sys
from pathlib import Path

M4_ROOT = Path(__file__).resolve().parents[1]
if str(M4_ROOT) not in sys.path:
    sys.path.insert(0, str(M4_ROOT))

from witness_platform.twist.twist_drill import TWIST_SCENARIOS, compare_golden, run_twist_drills


def test_twist_drills_deterministic_and_golden_check(tmp_path: Path) -> None:
    r1 = run_twist_drills(seed=2026)
    r2 = run_twist_drills(seed=2026)
    assert set(r1["drills"].keys()) == set(TWIST_SCENARIOS.keys())
    assert r1 == r2

    gp = tmp_path / "golden.json"
    gp.write_text(json.dumps(r1), encoding="utf-8")
    assert compare_golden(r2, gp) == []

    # Mutated golden must fail
    bad = json.loads(json.dumps(r1))
    bad["drills"]["wind_shift"]["golden_digest"] = "0" * 64
    assert len(compare_golden(bad, gp)) == 1
