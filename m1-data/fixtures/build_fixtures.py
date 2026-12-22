#!/usr/bin/env python3
"""Regenerate deterministic clean and defect-injected standalone fixtures for m1-data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from witness_data.audit import audit_directory
from witness_data.hashing import sha256_file, write_json_canonical
from witness_data.synthetic import make_synthetic

CLEAN_CONFIG = {
    "seed": 1001,
    "rows": 24,
    "cols": 32,
    "cell_m": 50.0,
    "dt_min": 15.0,
    "duration_steps": 48,
    "crs": "EPSG:32610",
    "scenario_id": "fixture_clean_24x32",
}

DEFECT_CONFIG = {
    "seed": 2002,
    "rows": 24,
    "cols": 32,
    "cell_m": 50.0,
    "dt_min": 15.0,
    "duration_steps": 64,
    "crs": "EPSG:32610",
    "scenario_id": "fixture_defects_24x32",
}

ALL_DEFECTS = {
    "sentinels": True,
    "duplicates": True,
    "unit_errors": True,
    "wind_from": True,
    "time_gaps": True,
    "mixed_crs_res": True,
    "missing_layers": True,
}


def build_fixtures(out_dir: str | Path) -> dict[str, Path]:
    base = Path(out_dir)
    clean_dir = base / "clean"
    defect_dir = base / "defects"

    make_synthetic(out_dir=clean_dir, **CLEAN_CONFIG)
    make_synthetic(out_dir=defect_dir, defects=ALL_DEFECTS, **DEFECT_CONFIG)
    audit_directory(
        defect_dir,
        base / "defects_audit",
        expected_crs=DEFECT_CONFIG["crs"],
        expected_res_m=DEFECT_CONFIG["cell_m"],
        expected_dt_min=DEFECT_CONFIG["dt_min"],
    )

    entries = []
    for p in sorted(base.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.json":
            entries.append(
                {
                    "path": p.relative_to(base).as_posix(),
                    "size_bytes": int(p.stat().st_size),
                    "sha256": sha256_file(p),
                }
            )
    manifest = write_json_canonical(
        base / "MANIFEST.json",
        {
            "schema": "witness_m1_fixtures_manifest_v1",
            "clean_config": CLEAN_CONFIG,
            "defect_config": DEFECT_CONFIG,
            "defects": ALL_DEFECTS,
            "files": entries,
        },
    )
    return {"clean_dir": clean_dir, "defect_dir": defect_dir, "manifest": manifest}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build standalone clean + defect-injected fixtures.")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "out"))
    args = parser.parse_args(argv)
    res = build_fixtures(args.out)
    print(f"Built fixtures in {args.out}; manifest={res['manifest']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
