"""Automated tests for KAIROS Wildfire Intelligence Application:
API contracts, data provenance, scenario determinism, planner safety gating,
report path-traversal protection, and Python-vs-Browser-JS Rothermel parity.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "m2-physics" / "py"))

import physics as m2_physics  # noqa: E402
from kairos_app.server import app  # noqa: E402

client = TestClient(app)


def test_health_and_catalog_counts() -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "ok"
    assert d["events_count"] == 373
    assert "Research Prototype" in d["disclaimer"]

    ev = client.get("/api/events")
    assert ev.status_code == 200
    rows = ev.json()["events"]
    assert len(rows) == 373
    assert sum(1 for x in rows if x["dataset_id"] == "pt_firesprd_v2") == 155
    assert sum(1 for x in rows if x["dataset_id"] == "nwe_fire_perimeters") == 206
    assert sum(1 for x in rows if x["dataset_id"] == "phase5_synthetic") == 12


def test_pt_and_nwe_provenance_and_timeline() -> None:
    pt_id = "PT_091_CasteloBranco_04082023"
    nwe_id = "NWE_Fir_9"
    rp = client.get(f"/api/events/{pt_id}/timeline")
    rn = client.get(f"/api/events/{nwe_id}/timeline")
    assert rp.status_code == 200 and rn.status_code == 200
    assert rp.json()["geo"]["evidence_class"] == "RECONSTRUCTED"
    assert rn.json()["geo"]["evidence_class"] == "OBSERVED"
    assert len(rp.json()["geo"]["steps"]) >= 2
    assert len(rn.json()["geo"]["steps"]) >= 2
    assert rp.json()["weather"]["provenance"] == "FORECAST_RETROSPECTIVE_ERA5"

    # Predictions clearly labelled precomputed
    pr = client.get(f"/api/events/{pt_id}/predictions").json()
    assert pr["available"] is True
    assert pr["prediction"]["provenance"] == "PRECOMPUTED_RETROSPECTIVE_ERA5"


def test_forecast_run_real_event() -> None:
    r = client.post("/api/forecast/run", json={
        "event_id": "PT_091_CasteloBranco_04082023",
        "model_id": "rothermel_ens24_pt_cal_k040",
        "n_steps": 4,
        "n_members": 8,
        "seed": 42,
    })
    assert r.status_code == 200
    d = r.json()
    assert d["provenance"] == "RUNTIME_EXECUTED_RETROSPECTIVE_ERA5"
    assert d["area_q05_ha"] <= d["area_q50_ha"] <= d["area_q95_ha"]
    assert len(d["burn_prob"]) == d["rows"] * d["cols"]


def test_scenario_determinism_and_monotonic_wind_effect() -> None:
    base = {
        "rows": 20, "cols": 20, "cell_m": 100.0, "dt_min": 10.0, "n_steps": 6,
        "wind_speed_ms": 2.0, "wind_to_deg": 90.0, "temp_c": 28.0, "rh_pct": 25.0,
        "fuel_id": 2, "fuel_load_kgm2": 0.85, "slope_deg": 4.0, "aspect_deg": 0.0,
        "ign_r": 10, "ign_c": 6, "seed": 1234,
    }
    r1 = client.post("/api/scenario/run", json=base).json()
    r2 = client.post("/api/scenario/run", json=base).json()
    assert r1["run_hash"] == r2["run_hash"]
    assert r1["provenance"] == "SYNTHETIC_SIMULATION"

    hi = dict(base, wind_speed_ms=11.0)
    r_hi = client.post("/api/scenario/run", json=hi).json()
    assert r_hi["area_q50_ha"] > r1["area_q50_ha"]


def test_planner_mincut_and_byram_safety_gate() -> None:
    burning = [[r, c] for r in range(7, 10) for c in range(4, 7)]
    assets = [[5, 13], [11, 13]]
    r_low = client.post("/api/planner/run", json={
        "rows": 16, "cols": 16, "burning_cells": burning, "assets": assets,
        "max_byram_kw_m": 220.0, "n_crews": 2, "crew_capacity": 8,
        "n_engines": 1, "n_air_drops": 1, "safety_margin_frac": 0.25,
    })
    assert r_low.status_code == 200
    d_low = r_low.json()
    assert d_low["provenance"] == "SIMULATED_PLANNING_NOT_LIVE_DISPATCH"
    assert d_low["byram_regime"] == "low"
    assert "direct_attack" in d_low["allowed_tactics"]
    assert d_low["min_cut_size"] > 0

    r_ext = client.post("/api/planner/run", json={
        "rows": 16, "cols": 16, "burning_cells": burning, "assets": assets,
        "max_byram_kw_m": 2500.0, "n_crews": 2, "crew_capacity": 8,
        "n_engines": 1, "n_air_drops": 1, "safety_margin_frac": 0.25,
    }).json()
    assert r_ext["byram_regime"] == "extreme"
    assert "direct_attack" not in r_ext["allowed_tactics"]


def test_reports_and_traversal_blocked() -> None:
    rep = client.get("/api/reports").json()
    assert rep["count"] >= 40
    bad = client.get("/api/reports/..__..__secret")
    assert bad.status_code == 404


def test_python_vs_browser_js_rothermel_parity() -> None:
    js_path = ROOT / "m4-platform" / "dist" / "app_engine.js"
    cases = [
        (1, 0.35, 0.08, 4.5, 110.0, 0.08, 0.2),
        (2, 0.85, 0.12, 7.2, 240.0, 0.15, 1.1),
        (3, 1.40, 0.09, 3.0, 45.0, 0.02, 0.0),
    ]
    script = (
        f"const vm=require('vm'),fs=require('fs');"
        f"const w={{window:{{}}}};w.window=w;vm.runInNewContext(fs.readFileSync({json.dumps(str(js_path))},'utf8'),w);"
        f"const cases={json.dumps(cases)};"
        f"console.log(JSON.stringify(cases.map(c=>w.KAIROSEngine.headSpread(...c))));"
    )
    out = subprocess.check_output(["node", "-e", script], text=True)
    js_res = json.loads(out)
    for c, jr in zip(cases, js_res):
        py_rate, py_hdg = m2_physics.head_spread(*c)
        assert abs(py_rate - jr["rate"]) < 1e-6, (c, py_rate, jr["rate"])
        assert abs(py_hdg - jr["heading"]) < 1e-5, (c, py_hdg, jr["heading"])
