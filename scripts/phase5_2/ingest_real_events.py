"""Phase 5.2 — Full Auditable Ingestion of PT-FireSprd v2.0 (L2+L3) & NW Europe KML Polygons.

Produces:
  - experiments/phase5_2/metrics/pt_firesprd_audit.json
  - experiments/phase5_2/metrics/nwe_audit.json
  - experiments/phase5_2/metrics/real_events_catalog.csv  (event-level compact catalog, Git-safe!)
  - experiments/phase5_2/metrics/real_ingestion_validation.json

Preserves:
  - Native CRS (`EPSG:4326` in L2/L3 & KML; also audits L1 `EPSG:32629` counts)
  - Strict provenance types (`RECONSTRUCTED` for PT-FireSprd L2, `DERIVED` for L3 descriptors,
    `OBSERVED` for VIIRS overpass KML footprints — explicitly noting overpass != active flaming!)
  - Interval-censored timing (NEVER fabricates `last_known_unburned_utc` when absent!)
  - Event-disjoint forward-time splits for Portugal (`2015-2021` train, `2022` cal, `2023-2024` eval)
    and `external_region_test` for ALL NW Europe events!
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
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
from kairos_phase5_2.real_event_contract import (  # noqa: E402
    IntervalCensoredTiming,
    RealPolygonGeometry,
    RealProgressionObservation,
    RealWildfireEvent,
    assert_event_disjoint_splits,
    parse_iso_utc,
    validate_real_events,
)

PT_ROOT = ROOT / "data" / "real_progression" / "extracted" / "pt_firesprd_v2" / "ZENODO_PT-FireSprd_v2.0"
NWE_ROOT = ROOT / "data" / "real_progression" / "extracted" / "nwe_fire_perimeters"
OUT_DIR = ROOT / "experiments" / "phase5_2" / "metrics"


def _poly_to_metric_geom(polys_nat: list[tuple[list[tuple[float, float]], list[list[tuple[float, float]]]]], crs: str) -> RealPolygonGeometry:
    """Compute native bbox/centroid, exact metric area (m^2), AND true WGS84 centroid."""
    area_nat, cent_nat, bbox = multipolygon_area_and_centroid(polys_nat)
    is_geo = "4326" in crs or "4258" in crs or "CRS84" in crs.upper()
    if is_geo:
        cent_wgs = cent_nat
        area_m2 = 0.0
        if cent_wgs is not None:
            lon0, lat0 = cent_wgs
            polys_m = [
                (
                    [wgs84_to_local_m(x, y, lon0, lat0) for x, y in outer],
                    [[wgs84_to_local_m(x, y, lon0, lat0) for x, y in hr] for hr in holes],
                )
                for outer, holes in polys_nat
            ]
            area_m2, _, _ = multipolygon_area_and_centroid(polys_m)
    else:
        # Projected metric CRS (e.g., EPSG:32629 UTM 29N / EPSG:3763 PT-TM06): native area IS m^2!
        area_m2 = area_nat
        cent_wgs = crs_to_wgs84(cent_nat[0], cent_nat[1], crs) if cent_nat is not None else None
    return RealPolygonGeometry(
        geom_type="MultiPolygon" if len(polys_nat) > 1 else "Polygon",
        polygons=polys_nat,
        bbox=bbox,
        area_native=area_nat,
        area_m2=area_m2,
        centroid_native=cent_nat,
        centroid_wgs84=cent_wgs,
    )


def _clean_ts(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in ("na", "n/a", "nan", "none", "null", "uncertain", "unk", "unknown", "-1"):
        return None
    dt = parse_iso_utc(s)
    return dt.replace(tzinfo=None).isoformat() if dt is not None else None


def _clean_pos_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        v = float(val)
    except (ValueError, TypeError):
        return None
    if not math.isfinite(v) or v < 0.0:
        return None
    return v


def ingest_pt_firesprd() -> tuple[list[RealWildfireEvent], dict[str, Any]]:
    print("[1/2] Ingesting PT-FireSprd v2.0 (L2 progression polygons + L3 descriptors)...")
    l2_path = PT_ROOT / "L2_FireBehavior" / "PT-FireProg_v2.0_L2.shp"
    l3_path = PT_ROOT / "L3_Simplied_FireBehavior" / "PT-FireProg_v2.0_L3.shp"
    crs2, feats2 = read_shapefile(l2_path)
    crs3, feats3 = read_shapefile(l3_path)

    by_fid: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for fi, f in enumerate(feats2):
        fid = f["props"].get("fid")
        if fid is None:
            continue
        by_fid[int(fid)].append({"idx": fi, **f})

    l3_by_fid: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for f in feats3:
        fid = f["props"].get("fid")
        if fid is not None:
            l3_by_fid[int(fid)].append(f["props"])

    # Also tally L1 inventory counts (including 2022-2024 auxiliary airborne/geostationary folders)
    l1_shps = sorted((PT_ROOT / "L1_FireProgressions").rglob("*.shp"))
    l1_by_yr = Counter(s.relative_to(PT_ROOT / "L1_FireProgressions").parts[0] for s in l1_shps)

    src_counts = Counter()
    qc_counts = Counter()
    type_counts = Counter()
    year_event_counts = Counter()
    events_with_airb_or_geo = 0
    uncertain_ts_count = 0
    has_edate_count = 0
    has_both_interval_count = 0
    interval_durations_min: list[float] = []
    missing_ros_i = 0
    missing_ros_p = 0
    missing_geom = 0
    events_by_split = Counter()

    events: list[RealWildfireEvent] = []
    for fid in sorted(by_fid.keys()):
        rows = by_fid[fid]
        fname = str(rows[0]["props"].get("fname") or f"PT_{fid}")
        yr_raw = rows[0]["props"].get("year")
        yr = int(yr_raw) if yr_raw is not None and str(yr_raw).isdigit() else None
        if yr is not None:
            year_event_counts[yr] += 1

        # Strict forward-time event-disjoint split (no fire ever in two splits!)
        if yr is None or yr <= 2021:
            split = "train"
        elif yr == 2022:
            split = "cal"
        else:
            split = "eval"
        events_by_split[split] += 1

        obs_list: list[RealProgressionObservation] = []
        ev_sources: set[str] = set()
        ign_utc = None
        ign_wgs = None
        ign_basis = "unknown"

        for r in rows:
            p = r["props"]
            polys = r["polygons"]
            if not polys:
                missing_geom += 1
                geom = None
            else:
                geom = _poly_to_metric_geom(polys, crs2)

            src_raw = str(p.get("source") or "unknown").strip().lower()
            ev_sources.add(src_raw)
            src_counts[src_raw] += 1
            qc_raw = p.get("qc")
            qc_counts[str(qc_raw)] += 1
            typ_raw = str(p.get("type") or "unknown").strip().lower()
            type_counts[typ_raw] += 1

            sdate = _clean_ts(p.get("sdate"))
            edate = _clean_ts(p.get("edate"))
            if sdate is None and edate is None:
                uncertain_ts_count += 1
            if edate is not None:
                has_edate_count += 1

            # Careful interval-censored semantics:
            # In PT-FireSprd L2, `sdate` = start of interval / approx time, `edate` = end of interval (when known!).
            # We do NOT invent `sdate` or `edate` when missing/'na'/'uncertain'!
            dt_s = parse_iso_utc(sdate)
            dt_e = parse_iso_utc(edate)
            dur_min = None
            if dt_s is not None and dt_e is not None and dt_e >= dt_s:
                dur_min = round((dt_e - dt_s).total_seconds() / 60.0, 2)
                interval_durations_min.append(dur_min)
                has_both_interval_count += 1
            elif _clean_pos_float(p.get("duration_p")) is not None:
                dur_min = round(float(p["duration_p"]) * 60.0, 2)

            # Observation timestamp = edate if known else sdate; NEVER invent if absent!
            obs_ts = edate if edate is not None else sdate
            timing = IntervalCensoredTiming(
                last_known_unburned_utc=sdate if (sdate is not None and edate is not None) else None,
                first_known_burned_utc=edate if edate is not None else sdate,
                source_estimated_time_utc=sdate,
                timing_uncertainty_min=(dur_min * 0.5) if dur_min is not None else None,
                interval_duration_min=dur_min,
                timing_basis="L2_sdate_edate" if (sdate and edate) else ("L2_sdate_only" if sdate else "uncertain_missing"),
            )

            # Track ignition zone (type == 'z')
            if typ_raw == "z" and ign_utc is None:
                if sdate is not None:
                    ign_utc = sdate
                if geom is not None and geom.centroid_wgs84 is not None:
                    ign_wgs = geom.centroid_wgs84
                    ign_basis = "source_reported_ignition_zone"

            # Record missing derived behaviour descriptors (kept separate from polygon geometry targets!)
            ros_i = _clean_pos_float(p.get("ros_i"))
            ros_p = _clean_pos_float(p.get("ros_p"))
            if ros_i is None:
                missing_ros_i += 1
            if ros_p is None:
                missing_ros_p += 1

            # QC score -> explicit quality_flag string (do NOT invent arbitrary numeric confidence!)
            qflag = f"qc_{qc_raw}" if qc_raw is not None else "qc_unknown"
            obs_list.append(RealProgressionObservation(
                event_id=f"PT_{fid:03d}_{fname}",
                dataset_id="pt_firesprd_v2",
                geographic_region="Portugal_Mediterranean",
                native_crs=crs2,
                native_spatial_scale="L2_reconstructed_polygon (converging sat/airb/fops/fserv)",
                observation_time=obs_ts,
                availability_time=obs_ts,  # retrospective reconstructed archive; no archived real-time delivery delay!
                source_time_uncertainty=(dur_min * 0.5) if dur_min is not None else None,
                geometry=geom,
                observation_type="ignition_zone" if typ_raw == "z" else "progression_polygon",
                quality_flag=qflag,
                evidence_provenance="RECONSTRUCTED",
                derivation_method=f"PT-FireSprd_v2_L2_source={src_raw}",
                confidence=None,  # source supplies ordinal qc code, not calibrated [0,1] prob!
                source_feature_id=f"L2_{fid}_{r['idx']}",
                timing=timing,
                attributes={
                    "l2_id": p.get("id"),
                    "type": typ_raw,
                    "source": src_raw,
                    "zp_link": p.get("zp_link"),
                    "burn_period": p.get("burn_period"),
                    "qc": qc_raw,
                    "area_src_ha": _clean_pos_float(p.get("area")),
                    "growth_rate_ha_h": _clean_pos_float(p.get("growth_rate")),
                    "ros_i_m_h": ros_i,
                    "ros_p_m_h": ros_p,
                    "spdir_i_deg": _clean_pos_float(p.get("spdir_i")),
                    "spdir_p_deg": _clean_pos_float(p.get("spdir_p")),
                    "fli_i_kw_m": _clean_pos_float(p.get("int_i")),
                    "fli_p_kw_m": _clean_pos_float(p.get("int_p")),
                    "duration_p_h": _clean_pos_float(p.get("duration_p")),
                },
            ))

        # Check 2022-2024 airborne/geostationary presence
        has_airb_geo = any(any(tok in s for tok in ("airb", "geo", "mtg", "msg", "seviri", "hel", "uav", "drone")) for s in ev_sources)
        if has_airb_geo:
            events_with_airb_or_geo += 1

        # Clean L3 descriptors kept strictly separate!
        descs = []
        for lp in l3_by_fid.get(fid, []):
            descs.append({
                "burn_period": lp.get("burn_period"),
                "sdate": _clean_ts(lp.get("sdate")),
                "edate": _clean_ts(lp.get("edate")),
                "duration_h": _clean_pos_float(lp.get("duration")),
                "area_ha": _clean_pos_float(lp.get("area")),
                "growth_rate_ha_h": _clean_pos_float(lp.get("growth_rate")),
                "ros_m_h": _clean_pos_float(lp.get("ros")),
                "spdir_deg": _clean_pos_float(lp.get("spdir")),
                "max_ros_m_h": _clean_pos_float(lp.get("max_ros")),
                "fli_kw_m": _clean_pos_float(lp.get("fli")),
                "fre_mj": _clean_pos_float(lp.get("FRE")),
                "qc": lp.get("qc"),
                "evidence_provenance": "DERIVED",
            })

        # Fallback ignition proxy ONLY if no type=='z' had centroid
        if ign_wgs is None:
            for ob in obs_list:
                if ob.geometry and ob.geometry.centroid_wgs84:
                    ign_wgs = ob.geometry.centroid_wgs84
                    ign_basis = "earliest_polygon_centroid_proxy"
                    break

        total_area_ha = round(sum((o.geometry.area_m2 if o.geometry else 0.0) for o in obs_list if o.observation_type == "progression_polygon") / 10_000.0, 2)
        dated_obs = sum(1 for o in obs_list if o.observation_time is not None)
        events.append(RealWildfireEvent(
            event_id=f"PT_{fid:03d}_{fname}",
            dataset_id="pt_firesprd_v2",
            geographic_region="Portugal_Mediterranean",
            native_crs=crs2,
            fire_name=fname,
            ignition_utc=ign_utc,
            ignition_wgs84=ign_wgs,
            ignition_basis=ign_basis,
            year=yr,
            observations=obs_list,
            descriptors=descs,
            split=split,
            meta={
                "fid": fid,
                "n_obs": len(obs_list),
                "n_dated_obs": dated_obs,
                "n_l3_periods": len(descs),
                "sources": sorted(ev_sources),
                "has_airborne_or_geo": has_airb_geo,
                "sum_polygon_area_ha": total_area_ha,
            },
        ))

    int_sorted = sorted(interval_durations_min)
    def _pct(arr: list[float], q: float) -> float | None:
        return round(arr[min(len(arr) - 1, int(q * len(arr)))], 1) if arr else None

    audit = {
        "dataset_id": "pt_firesprd_v2",
        "doi": "10.5281/zenodo.16279793",
        "license": "cc-by-4.0",
        "l1_raw_shp_files": len(l1_shps),
        "l1_shp_by_year": dict(sorted(l1_by_yr.items())),
        "l2_crs": crs2,
        "l2_total_features": len(feats2),
        "l3_crs": crs3,
        "l3_total_features": len(feats3),
        "unique_events_ingested": len(events),
        "events_by_year": {str(k): v for k, v in sorted(year_event_counts.items())},
        "events_by_split_forward_time": dict(events_by_split),
        "events_with_airborne_or_geo_sources": events_with_airb_or_geo,
        "source_feature_counts": dict(src_counts.most_common()),
        "qc_feature_counts": dict(sorted(qc_counts.items())),
        "type_feature_counts": dict(type_counts.most_common()),
        "features_missing_geometry": missing_geom,
        "features_uncertain_or_missing_timestamp": uncertain_ts_count,
        "features_with_edate": has_edate_count,
        "features_with_both_sdate_edate_interval": has_both_interval_count,
        "interval_duration_min_p10_p50_p90": [_pct(int_sorted, 0.10), _pct(int_sorted, 0.50), _pct(int_sorted, 0.90)],
        "features_missing_ros_i": missing_ros_i,
        "features_missing_ros_p": missing_ros_p,
        "timing_warning": (
            "L2 timestamps represent reconstructed polygon interval boundaries (sdate/edate) from converging "
            "satellite/airborne/ground reports — NOT exact per-pixel ignition instants! Features with 'na'/'uncertain' "
            "retain None explicitly."
        ),
    }
    print(f"    PT-FireSprd v2.0: {len(events)} unique events, {len(feats2)} L2 polygons, {len(feats3)} L3 periods, splits={dict(events_by_split)}, airb/geo_events={events_with_airb_or_geo}")
    return events, audit


def ingest_nwe_perimeters() -> tuple[list[RealWildfireEvent], dict[str, Any]]:
    print("[2/2] Ingesting NW Europe Wildfire Perimeter Polygons (both ZIPs, duplicate-checked)...")
    dir1 = NWE_ROOT / "NWE_FIRE_PERIMETERS" / "NWE_FIRE_PERIMETERS"
    dir2 = NWE_ROOT / "Fire_Progression_Polygons" / "Fire Progression Polygons"
    files_d1 = sorted(dir1.glob("*_Polygon.kml"))
    files_d2 = sorted(dir2.glob("*_Polygon.kml"))
    vec_d1 = sorted(dir1.glob("*_Vector.kml"))

    events: list[RealWildfireEvent] = []
    # Deduplicate by (rounded start timestamp, rounded first centroid) across dir1 & dir2!
    seen_fingerprints: dict[str, str] = {}
    dup_across_archives = 0
    total_placemarks = 0
    total_valid_polys = 0
    years_cnt = Counter()
    span_durations_min: list[float] = []
    max_step_jump_flagged = 0
    n_multi_step_events = 0
    parse_errors: list[str] = []

    for archive_tag, flist in [("NWE_FIRE_PERIMETERS", files_d1), ("Fire_Progression_Polygons", files_d2)]:
        for fp in flist:
            raw_id = fp.stem.replace("_Polygon", "")
            try:
                pms = read_kml_features(fp.read_bytes(), fp.name)
            except Exception as exc:
                parse_errors.append(f"{archive_tag}/{fp.name}: {exc}")
                continue
            total_placemarks += len(pms)
            poly_pms = [pm for pm in pms if pm["polygons"]]
            if not poly_pms:
                continue

            # Fingerprint to catch renamed duplicates across the two archives
            first_pm = poly_pms[0]
            g0 = _poly_to_metric_geom(first_pm["polygons"], "EPSG:4326")
            if g0.centroid_wgs84 is None:
                continue
            fprint = f"{first_pm.get('begin')}|{round(g0.centroid_wgs84[0], 3)}|{round(g0.centroid_wgs84[1], 3)}|{len(poly_pms)}"
            if fprint in seen_fingerprints:
                dup_across_archives += 1
                continue
            seen_fingerprints[fprint] = f"{archive_tag}:{raw_id}"

            obs_list: list[RealProgressionObservation] = []
            prev_cent: tuple[float, float] | None = None
            has_jump = False
            ev_year = None
            first_ts = None

            # Sort chronologically by (end or begin or when)
            def _sort_key(pm: dict[str, Any]) -> str:
                return str(pm.get("end") or pm.get("begin") or pm.get("when") or "9999")

            for pi, pm in enumerate(sorted(poly_pms, key=_sort_key)):
                geom = _poly_to_metric_geom(pm["polygons"], "EPSG:4326")
                total_valid_polys += 1
                t_beg = _clean_ts(pm.get("begin"))
                t_end = _clean_ts(pm.get("end"))
                t_whn = _clean_ts(pm.get("when"))
                obs_t = t_end or t_whn or t_beg
                if first_ts is None and (t_beg or obs_t):
                    first_ts = t_beg or obs_t
                    dt0 = parse_iso_utc(first_ts)
                    if dt0 is not None:
                        ev_year = dt0.year

                dt_b = parse_iso_utc(t_beg)
                dt_e = parse_iso_utc(t_end)
                span_min = None
                if dt_b is not None and dt_e is not None and dt_e >= dt_b:
                    span_min = round((dt_e - dt_b).total_seconds() / 60.0, 2)
                    span_durations_min.append(span_min)

                # Check successive polygons belong to same fire (<15 km centroid jump!)
                if prev_cent is not None and geom.centroid_wgs84 is not None:
                    dx, dy = wgs84_to_local_m(geom.centroid_wgs84[0], geom.centroid_wgs84[1], prev_cent[0], prev_cent[1])
                    if math.hypot(dx, dy) > 15_000.0:
                        has_jump = True
                if geom.centroid_wgs84 is not None:
                    prev_cent = geom.centroid_wgs84

                timing = IntervalCensoredTiming(
                    last_known_unburned_utc=t_beg if (t_beg and t_end) else None,
                    first_known_burned_utc=t_end or t_whn or t_beg,
                    source_estimated_time_utc=obs_t,
                    timing_uncertainty_min=(span_min * 0.5) if span_min is not None else None,
                    interval_duration_min=span_min,
                    timing_basis="KML_TimeSpan_begin_end" if (t_beg and t_end) else ("KML_TimeStamp" if t_whn else "missing"),
                )
                obs_list.append(RealProgressionObservation(
                    event_id=f"NWE_{archive_tag[:3]}_{raw_id}",
                    dataset_id="nwe_fire_perimeters",
                    geographic_region="Northwestern_Europe_Temperate",
                    native_crs="EPSG:4326",
                    native_spatial_scale="VIIRS_375m_overpass_KML_polygon",
                    observation_time=obs_t,
                    availability_time=obs_t,
                    source_time_uncertainty=(span_min * 0.5) if span_min is not None else None,
                    geometry=geom,
                    observation_type="progression_polygon",
                    quality_flag="jump_flagged_gt15km" if has_jump else "viirs_overpass_polygon",
                    evidence_provenance="OBSERVED",
                    derivation_method=f"VIIRS_KML_{archive_tag}",
                    confidence=None,
                    source_feature_id=f"{archive_tag}_{raw_id}_pm{pi}",
                    timing=timing,
                    attributes={"archive": archive_tag, "raw_file": fp.name},
                ))

            if has_jump:
                max_step_jump_flagged += 1
            if len(obs_list) >= 2:
                n_multi_step_events += 1
            if ev_year is not None:
                years_cnt[ev_year] += 1

            # Final/max polygon area for catalog
            max_area_ha = round(max((o.geometry.area_m2 for o in obs_list if o.geometry), default=0.0) / 10_000.0, 2)
            events.append(RealWildfireEvent(
                event_id=f"NWE_{archive_tag[:3]}_{raw_id}",
                dataset_id="nwe_fire_perimeters",
                geographic_region="Northwestern_Europe_Temperate",
                native_crs="EPSG:4326",
                fire_name=fp.stem,
                ignition_utc=first_ts,
                ignition_wgs84=obs_list[0].geometry.centroid_wgs84 if obs_list[0].geometry else None,
                ignition_basis="earliest_overpass_centroid_proxy",
                year=ev_year,
                observations=obs_list,
                descriptors=[],
                split="external_region_test",  # STRICTLY independent external geographic test!
                meta={
                    "archive": archive_tag,
                    "n_obs": len(obs_list),
                    "n_dated_obs": sum(1 for o in obs_list if o.observation_time is not None),
                    "centroid_jump_gt15km_flag": has_jump,
                    "max_polygon_area_ha": max_area_ha,
                },
            ))

    sp_sorted = sorted(span_durations_min)
    def _pct(arr: list[float], q: float) -> float | None:
        return round(arr[min(len(arr) - 1, int(q * len(arr)))], 1) if arr else None

    audit = {
        "dataset_id": "nwe_fire_perimeters",
        "doi": "10.5281/zenodo.7019770",
        "license": "cc-by-4.0",
        "archive1_polygon_kmls": len(files_d1),
        "archive1_vector_kmls": len(vec_d1),
        "archive2_progression_kmls": len(files_d2),
        "duplicates_deduped_across_archives": dup_across_archives,
        "parse_errors": parse_errors,
        "total_placemarks_scanned": total_placemarks,
        "total_valid_polygons": total_valid_polys,
        "unique_events_ingested": len(events),
        "multi_step_events_ge2_polys": n_multi_step_events,
        "events_flagged_centroid_jump_gt15km": max_step_jump_flagged,
        "events_by_year": {str(k): v for k, v in sorted(years_cnt.items())},
        "timespan_duration_min_p10_p50_p90": [_pct(sp_sorted, 0.10), _pct(sp_sorted, 0.50), _pct(sp_sorted, 0.90)],
        "observation_model_note": (
            "VIIRS satellite-overpass polygons capture cumulative/overpass footprints — NOT proof that every interior "
            "point was actively flaming at acquisition time. Lacks bundled weather, fuel, DEM, cloud masks, and suppression logs."
        ),
    }
    print(f"    NW Europe: {len(events)} unique events ({n_multi_step_events} multi-step >=2 polys), {dup_across_archives} cross-archive dups removed, jump_flagged={max_step_jump_flagged}, errors={len(parse_errors)}")
    return events, audit


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pt_events, pt_audit = ingest_pt_firesprd()
    nwe_events, nwe_audit = ingest_nwe_perimeters()
    all_events = pt_events + nwe_events

    val_errs = validate_real_events(all_events)
    assert_event_disjoint_splits(all_events)
    print(f"Contract validation errors: {len(val_errs)}")
    if val_errs:
        for e in val_errs[:10]:
            print("  ERR:", e)

    # Save compact Git-safe event catalog CSV
    cat_rows = []
    for ev in all_events:
        lon, lat = ev.ignition_wgs84 if ev.ignition_wgs84 else (None, None)
        cat_rows.append({
            "dataset_id": ev.dataset_id,
            "event_id": ev.event_id,
            "geographic_region": ev.geographic_region,
            "split": ev.split,
            "year": ev.year,
            "native_crs": ev.native_crs,
            "n_obs": ev.meta.get("n_obs"),
            "n_dated_obs": ev.meta.get("n_dated_obs"),
            "n_l3_periods": ev.meta.get("n_l3_periods", 0),
            "ignition_utc": ev.ignition_utc,
            "ignition_basis": ev.ignition_basis,
            "lon_wgs84": round(lon, 5) if lon is not None else None,
            "lat_wgs84": round(lat, 5) if lat is not None else None,
            "area_ha_summary": ev.meta.get("sum_polygon_area_ha", ev.meta.get("max_polygon_area_ha")),
            "sources": "|".join(ev.meta.get("sources", [ev.meta.get("archive", "")])),
            "has_airb_or_geo": int(ev.meta.get("has_airborne_or_geo", False)),
            "jump_gt15km_flag": int(ev.meta.get("centroid_jump_gt15km_flag", False)),
        })
    cat_df = pd.DataFrame(cat_rows)
    cat_df.to_csv(OUT_DIR / "real_events_catalog.csv", index=False)

    (OUT_DIR / "pt_firesprd_audit.json").write_text(json.dumps(pt_audit, indent=2), encoding="utf-8")
    (OUT_DIR / "nwe_audit.json").write_text(json.dumps(nwe_audit, indent=2), encoding="utf-8")
    val_summary = {
        "schema": "kairos_phase5_2_ingestion_validation_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "pt_unique_events": len(pt_events),
        "nwe_unique_events": len(nwe_events),
        "total_unique_events": len(all_events),
        "contract_validation_error_count": len(val_errs),
        "contract_validation_sample_errors": val_errs[:25],
        "event_disjoint_splits_verified": True,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "real_ingestion_validation.json").write_text(json.dumps(val_summary, indent=2), encoding="utf-8")
    print(f"DONE in {time.perf_counter()-t0:.1f}s -> catalog ({len(cat_df)} events), audit JSONs written.")


if __name__ == "__main__":
    main()
