#!/usr/bin/env python3
"""Deterministic fixture generator for m3-decision standalone offline runs.

Per repo policy (no large binaries / *.npz in git), this script regenerates
stub Trace.npz, ArrivalFields.npz, Actions.json, and Metrics.json on demand
and records SHA-256 digests + provenance in `fixtures/manifest.json`.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

M3_ROOT = Path(__file__).resolve().parents[1]
if str(M3_ROOT) not in sys.path:
    sys.path.insert(0, str(M3_ROOT))

from witness_m3.baselines import B0NonePolicy, B3HumanHeuristicPolicy  # noqa: E402
from witness_m3.config import CONFIGS_DIR, load_scenario  # noqa: E402
from witness_m3.provenance import make_provenance  # noqa: E402
from witness_m3.simulator import run_episode  # noqa: E402
from witness_m3.stubs import StubArrivalFields, StubEngine  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def deterministic_metrics_sha256(metrics_payload: dict) -> str:
    """Hash canonical metrics JSON excluding wall-clock runtime_ms."""
    clean = json.loads(json.dumps(metrics_payload))
    clean.get("metrics", {}).pop("runtime_ms", None)
    return hashlib.sha256(
        json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def generate_all(out_dir: Path | None = None, *, write_manifest: bool = True) -> dict:
    cfg = load_scenario(CONFIGS_DIR / "scenario_small.yaml")
    target = out_dir if out_dir is not None else M3_ROOT / "fixtures" / "generated"
    target.mkdir(parents=True, exist_ok=True)

    # 1. Stub engine trace (no-intervention baseline)
    trace = StubEngine().run_trace(cfg, seed=101)
    trace_path = trace.save_npz(target / "stub_trace_small.npz")

    # 2. Stub ArrivalFields ensemble
    af = StubArrivalFields(ensemble_size=8).generate(cfg, seed=101)
    af_path = target / "stub_arrival_fields_small.npz"
    np.savez_compressed(
        af_path,
        p20=af.p20,
        p50=af.p50,
        p80=af.p80,
        burn_prob=af.burn_prob,
        meta_json=np.array(json.dumps(af.metadata, sort_keys=True)),
    )

    # 3. Deterministic sample plan (B3 heuristic + B0 none)
    ep_b0 = run_episode(cfg, seed=101, policy=B0NonePolicy())
    ep_b3 = run_episode(cfg, seed=101, policy=B3HumanHeuristicPolicy())
    b3_actions_path = ep_b3.save_actions_json(target / "b3_actions_small.json")
    b3_metrics_path = target / "b3_metrics_small.json"
    b3_metrics_path.write_text(json.dumps(ep_b3.metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    b0_metrics_path = target / "b0_metrics_small.json"
    b0_metrics_path.write_text(json.dumps(ep_b0.metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Exclude wall-clock runtime_ms from manifest digest determinism note
    manifest = {
        "provenance": make_provenance(
            data_tag="simulated",
            source="fixtures/generate_fixtures.py",
            generator="m3-decision/fixtures/generate_fixtures.py",
            seed=101,
            config=cfg,
            notes=[
                "[ASSUMPTION] Regenerated locally offline; *.npz binaries are gitignored.",
            ],
        ),
        "artifacts": {
            "stub_trace_small.npz": {
                "path": str(trace_path.relative_to(M3_ROOT)) if out_dir is None else trace_path.name,
                "data_tag": "simulated",
                "sha256": sha256_file(trace_path),
            },
            "stub_arrival_fields_small.npz": {
                "path": str(af_path.relative_to(M3_ROOT)) if out_dir is None else af_path.name,
                "data_tag": "simulated",
                "sha256": sha256_file(af_path),
            },
            "b3_actions_small.json": {
                "path": str(b3_actions_path.relative_to(M3_ROOT)) if out_dir is None else b3_actions_path.name,
                "data_tag": "simulated",
                "sha256": sha256_file(b3_actions_path),
            },
            "b3_metrics_small.json": {
                "path": str(b3_metrics_path.relative_to(M3_ROOT)) if out_dir is None else b3_metrics_path.name,
                "data_tag": "simulated",
                "sha256": sha256_file(b3_metrics_path),
                "deterministic_content_sha256": deterministic_metrics_sha256(ep_b3.metrics),
            },
            "b0_metrics_small.json": {
                "path": str(b0_metrics_path.relative_to(M3_ROOT)) if out_dir is None else b0_metrics_path.name,
                "data_tag": "simulated",
                "sha256": sha256_file(b0_metrics_path),
                "deterministic_content_sha256": deterministic_metrics_sha256(ep_b0.metrics),
            },
        },
    }
    if write_manifest:
        manifest_path = (out_dir or (M3_ROOT / "fixtures")) / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = generate_all()
    print(f"Generated {len(m['artifacts'])} fixture artifacts offline.")
