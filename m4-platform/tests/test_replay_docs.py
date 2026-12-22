from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

M4_ROOT = Path(__file__).resolve().parents[1]
if str(M4_ROOT) not in sys.path:
    sys.path.insert(0, str(M4_ROOT))

from witness_platform.docs_gen.build_replay import build_replay_html
from witness_platform.docs_gen.claims_check import check_cited_paths
from witness_platform.docs_gen.generate_docs import generate_docs
from witness_platform.mocks.mock_runs import generate_mock_dataset


def test_docs_generation_and_claims_check(tmp_path: Path) -> None:
    paths = generate_docs(M4_ROOT / "results", tmp_path / "docs")
    jg = paths["judges_guide"].read_text(encoding="utf-8")
    assert "No real 100m / 10-min ground truth" in jg
    assert "Simulated response gains aren't real effectiveness" in jg
    assert "No operational safety certification" in jg
    assert "Conformal coverage is conditional" in jg
    assert "not found in reviewed sources" in jg

    # Missing cited path must fail claims_check
    bad_doc = tmp_path / "bad.md"
    bad_doc.write_text("See `results/does_not_exist.json` for proof.\n", encoding="utf-8")
    errs = check_cited_paths(M4_ROOT, docs=[bad_doc])
    assert len(errs) == 1 and "does_not_exist.json" in errs[0]


def test_replay_html_self_contained_zero_external(tmp_path: Path) -> None:
    # Ensure UI bundle exists and generate standalone mock runs in tmp_path
    mock_dir = tmp_path / "mock_runs"
    generate_mock_dataset(
        out_dir=mock_dir,
        n_scenarios=2,
        seeds=(101,),
        strategies=("B0", "O-full"),
        grid={"rows": 10, "cols": 12, "cell_m": 45.0, "dt_min": 5.0, "t_steps": 6},
    )
    subprocess.run(["node", str(M4_ROOT / "ui" / "build.mjs")], check=True)
    out = build_replay_html(
        M4_ROOT / "results",
        mock_dir,
        M4_ROOT / "ui" / "dist" / "app.js",
        M4_ROOT / "ui" / "index.html",
        tmp_path / "replay.html",
    )
    html = out.read_text(encoding="utf-8")
    assert "__WITNESS_REPLAY__" in html
    assert '<script src="dist/app.js">' not in html
    # Zero external URLs or network calls (allow explicit offline-policy error guard)
    forbidden = re.compile(r"(https?://|wss?://|ftp://|cdn\.|fonts\.googleapis|unpkg\.com|jsdelivr|XMLHttpRequest)", re.IGNORECASE)
    for lineno, line in enumerate(html.splitlines(), 1):
        if "Offline policy violation" in line:
            continue
        assert not forbidden.search(line), f"External URL found at line {lineno}: {line[:120]}"
