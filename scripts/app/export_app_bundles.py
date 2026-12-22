"""Export compact, Git-safe, real-data GeoJSON, ERA5 weather, predictions,
model capability, and categorized research-report bundles for the KAIROS
Wildfire Intelligence & Decision-Support Application.

Read-only sources:
  - KAIROS_REAL_DATA_DIR/extracted/ (default: <repo>/data/real_progression/extracted/)
  - KAIROS_REAL_DATA_DIR/weather_cache/ (74 ERA5 archive JSONs)
  - experiments/phase5_2/metrics/real_events_catalog.csv & real_event_eval_per_event.csv
  - experiments/phase6/metrics/pt_eval_per_event_phase6.csv & nwe_eval_per_event_phase6.csv
  - m4-platform/dist/phase5_master_data.json & KAIROS_UNIFIED_MODEL_REGISTRY_V2.json
  - docs/**/*.md

Strictly zero fabrication: missing attributes remain null; reconstructed vs
observed vs derived vs forecast vs synthetic provenance is preserved verbatim.
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from kairos_phase5_2.geo_io import (  # noqa: E402
    crs_to_wgs84,
    multipolygon_area_and_centroid,
    read_kml_features,
    read_shapefile,
    wgs84_to_local_m,
)
from kairos_phase5_2.real_event_contract import parse_iso_utc  # noqa: E402

MAIN_DATA = Path(os.environ.get("KAIROS_REAL_DATA_DIR", str(ROOT / "data" / "real_progression")))
PT_ROOT = MAIN_DATA / "extracted" / "pt_firesprd_v2" / "ZENODO_PT-FireSprd_v2.0"
NWE_ROOT = MAIN_DATA / "extracted" / "nwe_fire_perimeters"
WX_CACHE = MAIN_DATA / "weather_cache"
OUT_DIR = ROOT / "m4-platform" / "dist" / "app_data"


def _clean_ts(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in ("na", "n/a", "nan", "none", "null", "uncertain", "unk", "unknown", "-1"):
        return None
    dt = parse_iso_utc(s)
    return dt.replace(tzinfo=None).isoformat() if dt is not None else None


def _clean_float(val: Any, allow_zero: bool = True) -> float | None:
    if val is None:
        return None
    try:
        v = float(val)
    except (ValueError, TypeError):
        return None
    if not math.isfinite(v) or v < 0.0 or (not allow_zero and v == 0.0):
        return None
    return v


def _rdp_simplify(pts: list[tuple[float, float]], eps: float) -> list[tuple[float, float]]:
    if len(pts) <= 4 or eps <= 0:
        return pts
    # Iterative Ramer-Douglas-Peucker to avoid recursion limits on dense rings
    keep = [False] * len(pts)
    keep[0] = True
    keep[-1] = True
    stack = [(0, len(pts) - 1)]
    eps2 = eps * eps
    while stack:
        a, b = stack.pop()
        if b - a <= 1:
            continue
        ax, ay = pts[a]
        bx, by = pts[b]
        dx, dy = bx - ax, by - ay
        denom = dx * dx + dy * dy
        best_i, best_d2 = a, -1.0
        for i in range(a + 1, b):
            px, py = pts[i]
            if denom < 1e-18:
                d2 = (px - ax) ** 2 + (py - ay) ** 2
            else:
                t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / denom))
                qx, qy = ax + t * dx, ay + t * dy
                d2 = (px - qx) ** 2 + (py - qy) ** 2
            if d2 > best_d2:
                best_d2 = d2
                best_i = i
        if best_d2 > eps2:
            keep[best_i] = True
            stack.append((a, best_i))
            stack.append((best_i, b))
    return [pts[i] for i, k in enumerate(keep) if k]


def _simplify_ring_wgs84(ring: list[tuple[float, float]], max_pts: int, dec: int = 5) -> list[list[float]]:
    if len(ring) < 4:
        return []
    # Adaptive tolerance targeting <= max_pts vertices
    xs = [p[0] for p in ring]
    ys = [p[1] for p in ring]
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1e-6)
    simp = ring
    for factor in (0.002, 0.004, 0.008, 0.014, 0.024, 0.04):
        if len(simp) <= max_pts:
            break
        simp = _rdp_simplify(ring, span * factor)
    if len(simp) > max_pts:
        step = max(1, len(simp) // (max_pts - 1))
        simp = simp[::step] + [simp[-1]]
    if simp[0] != simp[-1]:
        simp.append(simp[0])
    if len(simp) < 4:
        return []
    return [[round(p[0], dec), round(p[1], dec)] for p in simp]


def _subsample_steps(steps: list[dict[str, Any]], max_steps: int) -> list[dict[str, Any]]:
    if len(steps) <= max_steps:
        return steps
    idxs = sorted({round(i * (len(steps) - 1) / (max_steps - 1)) for i in range(max_steps)})
    return [steps[i] for i in idxs]


def _export_pt_geometries(cat_df: pd.DataFrame, eval_ids: set[str], tc_ids: set[str]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    pt_df = cat_df[cat_df["dataset_id"] == "pt_firesprd_v2"]
    cat_by_id = {r["event_id"]: r for _, r in pt_df.iterrows()}
    fid_to_evid: dict[int, str] = {}
    for evid in cat_by_id:
        parts = evid.split("_")
        if len(parts) >= 2 and parts[1].isdigit():
            fid_to_evid[int(parts[1])] = evid

    l2_path = PT_ROOT / "L2_FireBehavior" / "PT-FireProg_v2.0_L2.shp"
    crs2, feats2 = read_shapefile(l2_path)
    by_fid: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for f in feats2:
        fid = f["props"].get("fid")
        if fid is not None:
            by_fid[int(fid)].append(f)

    pack_eval24: dict[str, Any] = {}
    pack_tc26: dict[str, Any] = {}
    pack_other: dict[str, Any] = {}
    extra_meta: dict[str, dict[str, Any]] = {}

    for fid, rows in sorted(by_fid.items()):
        evid = fid_to_evid.get(fid)
        if not evid:
            continue
        is_aligned = (evid in eval_ids) or (evid in tc_ids)
        max_steps = 36 if is_aligned else 10
        max_pts = 72 if is_aligned else 36

        steps: list[dict[str, Any]] = []
        src_counter: Counter[str] = Counter()
        max_int_p: float | None = None
        max_ros_p: float | None = None
        min_ts: str | None = None
        max_ts: str | None = None
        has_missing_ts = 0

        for idx, r in enumerate(rows):
            p = r["props"]
            polys_nat = r["polygons"]
            if not polys_nat:
                continue
            ts = _clean_ts(p.get("sdate"))
            te = _clean_ts(p.get("edate"))
            if ts is None:
                has_missing_ts += 1
            else:
                if min_ts is None or ts < min_ts:
                    min_ts = ts
                if max_ts is None or ts > max_ts:
                    max_ts = ts
            src = str(p.get("source") or "unknown").strip().lower()
            for tok in [t.strip() for t in src.replace("|", ",").split(",") if t.strip()]:
                src_counter[tok] += 1
            int_p = _clean_float(p.get("int_p"))
            ros_p = _clean_float(p.get("ros_p"))
            spdir_p = _clean_float(p.get("spdir_p"))
            dur_p = _clean_float(p.get("duration_p"))
            qc = _clean_float(p.get("qc"))
            if int_p is not None:
                max_int_p = int_p if max_int_p is None else max(max_int_p, int_p)
            if ros_p is not None:
                max_ros_p = ros_p if max_ros_p is None else max(max_ros_p, ros_p)

            is_geo = "4326" in crs2 or "4258" in crs2
            area_nat, cent_nat, _ = multipolygon_area_and_centroid(polys_nat)
            if is_geo:
                area_m2 = 0.0
                if cent_nat is not None:
                    lon0, lat0 = cent_nat
                    polys_m = [
                        ([wgs84_to_local_m(x, y, lon0, lat0) for x, y in o], [[wgs84_to_local_m(x, y, lon0, lat0) for x, y in h] for h in hs])
                        for o, hs in polys_nat
                    ]
                    area_m2, _, _ = multipolygon_area_and_centroid(polys_m)
                cent_wgs = cent_nat
                polys_wgs = polys_nat
            else:
                area_m2 = area_nat
                cent_wgs = crs_to_wgs84(cent_nat[0], cent_nat[1], crs2) if cent_nat is not None else None
                polys_wgs = [
                    ([crs_to_wgs84(x, y, crs2) for x, y in o], [[crs_to_wgs84(x, y, crs2) for x, y in h] for h in hs])
                    for o, hs in polys_nat
                ]

            rings_out = []
            # Keep up to 4 largest outer polygons per timestep for compactness
            polys_sorted = sorted(polys_wgs, key=lambda oh: len(oh[0]), reverse=True)[:4]
            for outer, _holes in polys_sorted:
                sr = _simplify_ring_wgs84(outer, max_pts=max_pts, dec=5)
                if sr:
                    rings_out.append(sr)
            if not rings_out:
                continue

            steps.append({
                "idx": idx,
                "t_utc": ts,
                "t_end_utc": te,
                "type": str(p.get("type") or "").strip() or None,
                "source": src,
                "qc": int(qc) if qc is not None else None,
                "area_ha": round(area_m2 / 10000.0, 2),
                "centroid": [round(cent_wgs[0], 5), round(cent_wgs[1], 5)] if cent_wgs else None,
                "ros_p_m_min": round(ros_p, 2) if ros_p is not None else None,
                "spdir_p_deg": round(spdir_p, 1) if spdir_p is not None else None,
                "int_p_kw_m": round(int_p, 1) if int_p is not None else None,
                "dur_p_min": round(dur_p, 1) if dur_p is not None else None,
                "rings": rings_out,
            })

        steps.sort(key=lambda s: (s["t_utc"] is None, s["t_utc"] or "", s["idx"]))
        total_raw_steps = len(steps)
        sampled = _subsample_steps(steps, max_steps)

        ev_obj = {
            "event_id": evid,
            "evidence_class": "RECONSTRUCTED",
            "native_crs": crs2,
            "total_polygons_raw": total_raw_steps,
            "polygons_exported": len(sampled),
            "subsampled": total_raw_steps > len(sampled),
            "source_mix": dict(src_counter.most_common()),
            "steps": sampled,
        }
        if evid in eval_ids:
            pack_eval24[evid] = ev_obj
        elif evid in tc_ids:
            pack_tc26[evid] = ev_obj
        else:
            pack_other[evid] = ev_obj

        extra_meta[evid] = {
            "source_mix": dict(src_counter.most_common()),
            "max_int_p_kw_m": round(max_int_p, 1) if max_int_p is not None else None,
            "max_ros_p_m_min": round(max_ros_p, 2) if max_ros_p is not None else None,
            "first_obs_utc": min_ts,
            "last_obs_utc": max_ts,
            "missing_ts_obs": has_missing_ts,
            "total_polygons_raw": total_raw_steps,
        }
    return pack_eval24, pack_tc26, pack_other, extra_meta


def _export_nwe_geometries(cat_df: pd.DataFrame, nwe_eval_ids: set[str]) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    nwe_df = cat_df[cat_df["dataset_id"] == "nwe_fire_perimeters"]
    valid_ids = set(nwe_df["event_id"])
    pack_eval24: dict[str, Any] = {}
    pack_other: dict[str, Any] = {}
    extra_meta: dict[str, dict[str, Any]] = {}

    kml_files = sorted(NWE_ROOT.rglob("*_Polygon.kml"))
    seen_evids: set[str] = set()
    for kp in kml_files:
        stem = kp.stem.replace("_Polygon", "")
        if "Fire_Progression_Polygons" in str(kp):
            evid = f"NWE_Fir_{stem}"
            src_lbl = "Fire_Progression_Polygons"
        else:
            evid = f"NWE_NWE_{stem}"
            src_lbl = "NWE_FIRE_PERIMETERS"
        if evid not in valid_ids or evid in seen_evids:
            continue
        seen_evids.add(evid)
        try:
            feats = read_kml_features(kp.read_bytes(), source_name=kp.name)
        except Exception:
            continue
        is_aligned = evid in nwe_eval_ids
        max_steps = 36 if is_aligned else 10
        max_pts = 72 if is_aligned else 36

        steps: list[dict[str, Any]] = []
        min_ts: str | None = None
        max_ts: str | None = None
        has_missing_ts = 0
        for idx, f in enumerate(feats):
            polys = f.get("polygons") or []
            if not polys:
                continue
            ts = _clean_ts(f.get("begin") or f.get("when") or f.get("end"))
            te = _clean_ts(f.get("end"))
            if ts is None:
                has_missing_ts += 1
            else:
                if min_ts is None or ts < min_ts:
                    min_ts = ts
                if max_ts is None or ts > max_ts:
                    max_ts = ts
            _, cent_wgs, _ = multipolygon_area_and_centroid(polys)
            area_m2 = 0.0
            if cent_wgs is not None:
                lon0, lat0 = cent_wgs
                polys_m = [
                    ([wgs84_to_local_m(x, y, lon0, lat0) for x, y in o], [[wgs84_to_local_m(x, y, lon0, lat0) for x, y in h] for h in hs])
                    for o, hs in polys
                ]
                area_m2, _, _ = multipolygon_area_and_centroid(polys_m)
            rings_out = []
            for outer, _holes in sorted(polys, key=lambda oh: len(oh[0]), reverse=True)[:4]:
                sr = _simplify_ring_wgs84(outer, max_pts=max_pts, dec=5)
                if sr:
                    rings_out.append(sr)
            if not rings_out:
                continue
            steps.append({
                "idx": idx,
                "t_utc": ts,
                "t_end_utc": te,
                "type": "viirs_overpass",
                "source": "viirs",
                "qc": None,
                "area_ha": round(area_m2 / 10000.0, 2),
                "centroid": [round(cent_wgs[0], 5), round(cent_wgs[1], 5)] if cent_wgs else None,
                "ros_p_m_min": None,
                "spdir_p_deg": None,
                "int_p_kw_m": None,
                "dur_p_min": None,
                "rings": rings_out,
            })

        steps.sort(key=lambda s: (s["t_utc"] is None, s["t_utc"] or "", s["idx"]))
        total_raw = len(steps)
        sampled = _subsample_steps(steps, max_steps)
        ev_obj = {
            "event_id": evid,
            "evidence_class": "OBSERVED",
            "native_crs": "EPSG:4326",
            "total_polygons_raw": total_raw,
            "polygons_exported": len(sampled),
            "subsampled": total_raw > len(sampled),
            "source_mix": {"viirs": total_raw},
            "steps": sampled,
        }
        if is_aligned:
            pack_eval24[evid] = ev_obj
        else:
            pack_other[evid] = ev_obj
        extra_meta[evid] = {
            "source_mix": {"viirs": total_raw},
            "max_int_p_kw_m": None,
            "max_ros_p_m_min": None,
            "first_obs_utc": min_ts,
            "last_obs_utc": max_ts,
            "missing_ts_obs": has_missing_ts,
            "total_polygons_raw": total_raw,
            "dataset_subset": src_lbl,
        }
    return pack_eval24, pack_other, extra_meta


def _export_weather(aligned_ids: set[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for evid in sorted(aligned_ids):
        safe = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in evid)[:80]
        p = WX_CACHE / f"{safe}.json"
        if not p.exists():
            continue
        raw = json.loads(p.read_text(encoding="utf-8"))
        hr = raw.get("hourly") or {}
        times = hr.get("time") or []
        if not times:
            continue
        ws = hr.get("wind_speed_10m") or []
        wd = hr.get("wind_direction_10m") or []
        tp = hr.get("temperature_2m") or []
        rh = hr.get("relative_humidity_2m") or []
        pr = hr.get("precipitation") or []
        rows = []
        for i, t in enumerate(times):
            w_from = wd[i] if i < len(wd) and wd[i] is not None else None
            w_from_r = (round(float(w_from) % 360.0, 1) % 360.0) if w_from is not None else None
            w_to = (round((float(w_from) + 180.0) % 360.0, 1) % 360.0) if w_from is not None else None
            rows.append([
                t,
                round(float(ws[i]), 2) if i < len(ws) and ws[i] is not None else None,
                w_from_r,
                w_to,
                round(float(tp[i]), 1) if i < len(tp) and tp[i] is not None else None,
                round(float(rh[i]), 1) if i < len(rh) and rh[i] is not None else None,
                round(float(pr[i]), 2) if i < len(pr) and pr[i] is not None else None,
            ])
        out[evid] = {
            "source": "Open-Meteo ERA5 Reanalysis Archive",
            "provenance": "FORECAST_RETROSPECTIVE_ERA5",
            "wind_convention": "wind_to_deg = (wind_from_deg + 180) mod 360",
            "cols": ["t_utc", "ws_ms", "wfrom_deg", "wto_deg", "temp_c", "rh_pct", "precip_mm"],
            "lat": raw.get("latitude"),
            "lon": raw.get("longitude"),
            "rows": rows,
        }
    return out


def _categorize_doc(rel_path: str) -> str:
    lp = rel_path.lower()
    if "claim_boundaries" in lp or "external_dataset_reservation" in lp:
        return "Scientific Claim Boundaries"
    if "cross_region" in lp:
        return "Cross-Region Generalisation"
    if "posterior" in lp or "particle_filter" in lp or "conformal" in lp or "reliability" in lp:
        return "Posterior Calibration"
    if "failure" in lp or "limitation" in lp or "inverse_crime" in lp:
        return "Failure Analysis"
    if "provenance" in lp or "ingestion" in lp or "audit" in lp or "instruction_dataset" in lp or "preprocessing" in lp or "acquisition" in lp:
        return "Data Provenance"
    if "robust" in lp or "ablation" in lp or "kill_criteria" in lp or "survival" in lp or "comparison" in lp:
        return "Ablations & Robustness"
    if "real_event" in lp or "portugal" in lp or "northwest_europe" in lp or "pt_firesprd" in lp or "nw_europe" in lp:
        return "Real-Event Evaluation"
    if "synthetic" in lp or "closed_loop" in lp or "phase5_completion" in lp or "gap_gate" in lp:
        return "Synthetic Evaluation"
    if "methodology" in lp or "contract" in lp or "architecture" in lp or "compute" in lp or "gpu" in lp or "reproduc" in lp:
        return "Scientific Methodology"
    return "Model Validation"


def _export_reports() -> tuple[list[dict[str, Any]], dict[str, str]]:
    docs_root = ROOT / "docs"
    catalog: list[dict[str, Any]] = []
    bodies: dict[str, str] = {}
    for p in sorted(docs_root.rglob("*.md")):
        rel = p.relative_to(ROOT).as_posix()
        doc_id = rel.replace("/", "__").replace(".md", "")
        text = p.read_text(encoding="utf-8", errors="replace")
        title = p.stem.replace("_", " ")
        for line in text.splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
                break
        phase = p.relative_to(docs_root).parts[0] if len(p.relative_to(docs_root).parts) > 1 else "root"
        catalog.append({
            "doc_id": doc_id,
            "title": title,
            "category": _categorize_doc(rel),
            "phase": phase,
            "path": rel,
            "bytes": len(text.encode("utf-8")),
        })
        bodies[doc_id] = text
    return catalog, bodies


def _export_models_capability() -> dict[str, Any]:
    reg = json.loads((ROOT / "KAIROS_UNIFIED_MODEL_REGISTRY_V2.json").read_text(encoding="utf-8"))
    runtime_caps = [
        {
            "id": "rothermel_ens24_pt_cal_k040",
            "name": "Rothermel-Matched Ens24 (PT-Cal k=0.40, σ=0.35)",
            "kind": "physics_ensemble",
            "version": "6.0.0",
            "provenance": "REAL_DATA_CALIBRATED_TRAIN_ONLY",
            "runtime_browser": True,
            "runtime_api": True,
            "weights_in_deploy_repo": True,
            "inputs": ["initial_perimeter_geojson_or_grid", "era5_weather_window", "fuel_biome_prior"],
            "outputs": ["burn_prob_grid", "q05_q50_q95_ha", "arrival_field_min", "uncertainty_map"],
            "note": "k_ros=0.40 fit on PT train (n=16); σ=0.35 is a fixed/uncalibrated prior (not swept on PT cal). Zero-shot on NWE (+42.9% IoU vs frozen, still < B0).",
        },
        {
            "id": "rothermel_ens24_frozen_k1",
            "name": "Rothermel-Matched Ens24 (Frozen k=1.00, σ=0.18)",
            "kind": "physics_ensemble",
            "version": "5.1.0",
            "provenance": "SIMULATED_EVALUATED",
            "runtime_browser": True,
            "runtime_api": True,
            "weights_in_deploy_repo": True,
            "inputs": ["initial_perimeter_geojson_or_grid", "era5_weather_window", "fuel_biome_prior"],
            "outputs": ["burn_prob_grid", "q05_q50_q95_ha", "arrival_field_min", "uncertainty_map"],
            "note": "Exact 0.0 m/min parity with m2-physics/py/physics.py. Overpredicts PT eval (+222.4% median area error).",
        },
        {
            "id": "m2_authoritative_engine",
            "name": "M2 Authoritative Reference Engine (CONTRACT_v0.1)",
            "kind": "physics_reference_engine",
            "version": "0.1.0",
            "provenance": "SYNTHETIC_SIMULATION",
            "runtime_browser": True,
            "runtime_api": True,
            "weights_in_deploy_repo": True,
            "inputs": ["landscape_grid", "weather_series", "ignitions", "fuel_params", "seed"],
            "outputs": ["state_t", "arrival_min", "burned_ha", "run_hash_sha256"],
            "note": "Browser executes ported JS Rothermel 16-neighbor kernel; local FastAPI runs exact m2-physics/py/engine.py.",
        },
        {
            "id": "persistence_b0",
            "name": "B0 Persistence Baseline",
            "kind": "reference_baseline",
            "version": "5.2.0",
            "provenance": "BASELINE",
            "runtime_browser": True,
            "runtime_api": True,
            "weights_in_deploy_repo": True,
            "inputs": ["initial_perimeter_geojson"],
            "outputs": ["predicted_perimeter_unchanged", "area_ha"],
            "note": "Best overall model on NW Europe (Soft IoU 0.5004 vs T1 0.4550 / T2b_cal 0.4012).",
        },
        {
            "id": "primal_vertex_cut_response_planner",
            "name": "Primal s-t Vertex-Cut Bottleneck & Byram Safety Planner",
            "kind": "optimization_planner",
            "version": "6.0.0",
            "provenance": "SIMULATED_PLANNING_NOT_LIVE_DISPATCH",
            "runtime_browser": True,
            "runtime_api": True,
            "weights_in_deploy_repo": True,
            "inputs": ["arrival_field_min", "burning_mask", "protected_assets", "unit_specs", "safety_margin"],
            "outputs": ["containment_cut_cells", "unit_assignments", "byram_safety_flags", "expected_loss_J", "voi_scout_cells"],
            "note": "FastAPI uses SciPy maximum_flow primal node-split s-t vertex-cut; browser uses JS Dinic max-flow + M3 safety rules.",
        },
        {
            "id": "track_b_pf_recovery_py",
            "name": "Track B Particle Filter (Tempered + Rejuvenated M=64)",
            "kind": "statistical_inference",
            "version": "6.0.0",
            "provenance": "SIMULATED_PYTHON_NUMPY_MIRROR",
            "runtime_browser": False,
            "runtime_api": True,
            "weights_in_deploy_repo": True,
            "inputs": ["synthetic_track_b_config", "obs_sigma", "resample_thr", "rejuv_std"],
            "outputs": ["active_iou", "brier", "arrival_mae", "ess_min", "diversity"],
            "note": "Precomputed 5-arm ablation (96 runs/arm) available offline; Rust Track B binary requires Linux/cargo.",
        },
        {
            "id": "phase5_convlstm_4head_t3",
            "name": "Phase 5 ConvLSTM 4-Head (T3)",
            "kind": "trained_dl_model",
            "version": "5.0.0",
            "provenance": "SIMULATED_TRAINED",
            "runtime_browser": False,
            "runtime_api": False,
            "weights_in_deploy_repo": False,
            "inputs": ["32x32_temporal_tensor", "weather_sequence"],
            "outputs": ["burning_now", "affected_now", "new_30m", "new_60m"],
            "note": "Git-ignored .pt weights exist only in local research checkout; precomputed zero-shot real-event predictions shown.",
        },
        {
            "id": "phase4_segformer_mit_b0",
            "name": "Phase 4 SegFormer-MiT-B0 (Sen2Fire / EO4Wildfires)",
            "kind": "trained_dl_model",
            "version": "4.0.0",
            "provenance": "PUBLIC_DATA_TRAINED_STATIC_ONLY",
            "runtime_browser": False,
            "runtime_api": False,
            "weights_in_deploy_repo": False,
            "inputs": ["satellite_13ch_patch"],
            "outputs": ["static_active_fire_or_burned_mask"],
            "note": "Static patch models only; not dynamic spread forecasters; checkpoints git-ignored.",
        },
    ]
    return {
        "schema": "kairos_model_capability_map_v1",
        "runtime_capabilities": runtime_caps,
        "registry_summary": {
            "preserved_v1_count": len(reg.get("preserved_v1_models", [])),
            "phase5_count": len(reg.get("phase5_models", [])),
            "phase5_1_count": len(reg.get("phase5_1_components", [])),
            "phase6_gates": reg.get("phase6_scientific_recovery", {}).get("gates", {}),
            "gpu_audit": reg.get("phase6_scientific_recovery", {}).get("gpu_audit", {}),
        },
        "full_registry": reg,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cat_df = pd.read_csv(ROOT / "experiments" / "phase5_2" / "metrics" / "real_events_catalog.csv")
    eval52_df = pd.read_csv(ROOT / "experiments" / "phase5_2" / "metrics" / "real_event_eval_per_event.csv")
    pt6_df = pd.read_csv(ROOT / "experiments" / "phase6" / "metrics" / "pt_eval_per_event_phase6.csv")
    nwe6_df = pd.read_csv(ROOT / "experiments" / "phase6" / "metrics" / "nwe_eval_per_event_phase6.csv")
    p5_master = json.loads((ROOT / "m4-platform" / "dist" / "phase5_master_data.json").read_text(encoding="utf-8"))

    eval52_ids = set(eval52_df["event_id"])
    pt_eval_ids = set(eval52_df[(eval52_df["dataset_id"] == "pt_firesprd_v2") & (eval52_df["split"] == "eval")]["event_id"])
    pt_tc_ids = set(eval52_df[(eval52_df["dataset_id"] == "pt_firesprd_v2") & (eval52_df["split"].isin(["train", "cal"]))]["event_id"])
    nwe_eval_ids = set(eval52_df[eval52_df["dataset_id"] == "nwe_fire_perimeters"]["event_id"])

    print("Exporting PT-FireSprd v2.0 geometries...")
    g_pt_ev, g_pt_tc, g_pt_oth, pt_meta = _export_pt_geometries(cat_df, pt_eval_ids, pt_tc_ids)
    print(f"  PT packs: eval24={len(g_pt_ev)}, tc26={len(g_pt_tc)}, other={len(g_pt_oth)}")

    print("Exporting NW Europe KML geometries...")
    g_nwe_ev, g_nwe_oth, nwe_meta = _export_nwe_geometries(cat_df, nwe_eval_ids)
    print(f"  NWE packs: eval24={len(g_nwe_ev)}, other={len(g_nwe_oth)}")

    print("Exporting 74 ERA5 weather archives...")
    wx_74 = _export_weather(eval52_ids)
    print(f"  Weather events exported: {len(wx_74)}")

    # Build predictions_74.json combining Phase 5.2 + Phase 6 per-event metrics
    pt6_by_id = {r["event_id"]: r.to_dict() for _, r in pt6_df.iterrows()}
    nwe6_by_id = {r["event_id"]: r.to_dict() for _, r in nwe6_df.iterrows()}
    preds_74: dict[str, Any] = {}
    for _, row in eval52_df.iterrows():
        evid = str(row["event_id"])
        rec = {k: (None if (isinstance(v, float) and not math.isfinite(v)) else v) for k, v in row.to_dict().items()}
        p6r = pt6_by_id.get(evid) or nwe6_by_id.get(evid)
        if p6r is not None:
            rec["phase6_ros_cal"] = {
                k: (None if (isinstance(v, float) and not math.isfinite(v)) else v)
                for k, v in p6r.items()
                if k not in ("event_id", "dataset_id", "split")
            }
        rec["provenance"] = "PRECOMPUTED_RETROSPECTIVE_ERA5"
        preds_74[evid] = rec

    # Build unified events_catalog.json (361 real + 12 synthetic Phase 5)
    catalog_rows: list[dict[str, Any]] = []
    for _, r in cat_df.iterrows():
        evid = str(r["event_id"])
        ds = str(r["dataset_id"])
        is_pt = ds == "pt_firesprd_v2"
        em = pt_meta.get(evid, {}) if is_pt else nwe_meta.get(evid, {})
        if evid in pt_eval_ids:
            gpack = "geo_pt_eval24.json"
        elif evid in pt_tc_ids:
            gpack = "geo_pt_tc26.json"
        elif is_pt:
            gpack = "geo_pt_other.json"
        elif evid in nwe_eval_ids:
            gpack = "geo_nwe_eval24.json"
        else:
            gpack = "geo_nwe_other.json"
        catalog_rows.append({
            "event_id": evid,
            "display_name": evid.replace("_", " "),
            "dataset_id": ds,
            "region": "Portugal (Mediterranean)" if is_pt else "Northwest Europe (Temperate)",
            "split": str(r["split"]),
            "year": int(r["year"]) if pd.notna(r["year"]) else None,
            "native_crs": str(r["native_crs"]),
            "lon": round(float(r["lon_wgs84"]), 5) if pd.notna(r["lon_wgs84"]) else None,
            "lat": round(float(r["lat_wgs84"]), 5) if pd.notna(r["lat_wgs84"]) else None,
            "n_obs": int(r["n_obs"]) if pd.notna(r["n_obs"]) else 0,
            "n_dated_obs": int(r["n_dated_obs"]) if pd.notna(r["n_dated_obs"]) else 0,
            "ignition_utc": None if pd.isna(r["ignition_utc"]) else str(r["ignition_utc"]),
            "first_obs_utc": em.get("first_obs_utc"),
            "last_obs_utc": em.get("last_obs_utc"),
            "area_ha_summary": round(float(r["area_ha_summary"]), 2) if pd.notna(r["area_ha_summary"]) else None,
            "sources": "" if pd.isna(r["sources"]) else str(r["sources"]),
            "source_mix": em.get("source_mix", {}),
            "evidence_class": "RECONSTRUCTED" if is_pt else "OBSERVED",
            "has_era5_wx": evid in wx_74,
            "has_eval": evid in preds_74,
            "geo_pack": gpack,
            "max_int_p_kw_m": em.get("max_int_p_kw_m"),
            "max_ros_p_m_min": em.get("max_ros_p_m_min"),
            "missing_ts_obs": em.get("missing_ts_obs", 0),
            "jump_gt15km_flag": int(r["jump_gt15km_flag"]) if pd.notna(r["jump_gt15km_flag"]) else 0,
        })

    for sid, sev in p5_master["events"].items():
        catalog_rows.append({
            "event_id": sid,
            "display_name": f"{sid} ({sev['regime']})",
            "dataset_id": "phase5_synthetic",
            "region": "Synthetic 32×32 Grid",
            "split": str(sev["split"]),
            "year": None,
            "native_crs": "LOCAL_GRID_100M",
            "lon": None,
            "lat": None,
            "n_obs": 1,
            "n_dated_obs": 1,
            "ignition_utc": None,
            "first_obs_utc": None,
            "last_obs_utc": None,
            "area_ha_summary": round(float(sev["policies"]["P3_RiskAware_CVaR_VOI"]["burned_ha"]), 2),
            "sources": "m2_engine_py_simulated",
            "source_mix": {"simulated": 1},
            "evidence_class": "SYNTHETIC",
            "has_era5_wx": False,
            "has_eval": True,
            "geo_pack": "phase5_master_data.json",
            "max_int_p_kw_m": None,
            "max_ros_p_m_min": None,
            "missing_ts_obs": 0,
            "jump_gt15km_flag": 0,
            "regime": sev["regime"],
            "wind_fcst_to_deg": sev["wind_fcst_to_deg"],
            "wind_true_to_deg": sev["wind_true_to_deg"],
        })

    reports_cat, reports_body = _export_reports()
    models_cap = _export_models_capability()

    def _dump(name: str, obj: Any) -> int:
        p = OUT_DIR / name
        txt = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
        p.write_text(txt, encoding="utf-8")
        sz = len(txt.encode("utf-8"))
        print(f"  wrote {name}: {sz / 1024:.1f} KiB")
        return sz

    print("Writing bundles to m4-platform/dist/app_data/...")
    total = 0
    total += _dump("events_catalog.json", {"schema": "kairos_events_catalog_v1", "generated_utc": datetime.now(timezone.utc).isoformat(), "count": len(catalog_rows), "events": catalog_rows})
    total += _dump("geo_pt_eval24.json", g_pt_ev)
    total += _dump("geo_pt_tc26.json", g_pt_tc)
    total += _dump("geo_pt_other.json", g_pt_oth)
    total += _dump("geo_nwe_eval24.json", g_nwe_ev)
    total += _dump("geo_nwe_other.json", g_nwe_oth)
    total += _dump("era5_weather.json", wx_74)
    total += _dump("predictions_74.json", preds_74)
    total += _dump("models_capability.json", models_cap)
    total += _dump("reports_catalog.json", {"schema": "kairos_reports_catalog_v1", "count": len(reports_cat), "reports": reports_cat})
    total += _dump("reports_body.json", reports_body)
    print(f"TOTAL app_data size: {total / (1024 * 1024):.2f} MiB")


if __name__ == "__main__":
    main()
