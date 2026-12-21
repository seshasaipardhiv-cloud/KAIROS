"""Phase 5.2 Unit Tests: Real-Event Contract, CRS/Geometry, Scale-Bridge Operator,
Interval-Censored Timing, Leakage Guards & Inverse-Crime OOF Perturbations.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from kairos_phase5_2.geo_io import (  # noqa: E402
    close_ring,
    crs_to_wgs84,
    group_shp_rings,
    multipolygon_area_and_centroid,
    ring_signed_area,
    wgs84_to_local_m,
)
from kairos_phase5_2.inverse_crime_audit import generate_oof_perturbed_event  # noqa: E402
from kairos_phase5_2.real_event_contract import (  # noqa: E402
    IntervalCensoredTiming,
    RealPolygonGeometry,
    RealProgressionObservation,
    RealWildfireEvent,
    assert_event_disjoint_splits,
    validate_real_events,
    validate_real_observation,
)
from kairos_phase5_2.scale_bridge import (  # noqa: E402
    evaluate_grid_against_native_polygon,
    interval_censored_arrival_score,
    rasterize_polygon_fraction,
)


def test_pt_tm06_epsg3763_origin_inverse():
    """EPSG:3763 (0, 0) must map back to exact PT-TM06 origin (-8.1331083, 39.6682583)."""
    lon, lat = crs_to_wgs84(0.0, 0.0, "EPSG:3763")
    assert abs(lon - (-8.1331083333)) < 1e-6
    assert abs(lat - 39.6682583333) < 1e-6
    # Lisbon area sanity (-9.14, 38.72 approx -> x ~ -87 km, y ~ -105 km)
    lon2, lat2 = crs_to_wgs84(-87000.0, -105000.0, "EPSG:3763")
    assert -9.3 < lon2 < -9.0 and 38.6 < lat2 < 38.9


def test_utm29n_roundtrip_sanity():
    from kairos_phase5_2.geo_io import detect_crs_from_prj
    # Central meridian zone 29N = -9 deg, equator (500000, 0) -> (-9.0, 0.0)
    lon, lat = crs_to_wgs84(500000.0, 0.0, "EPSG:32629")
    assert abs(lon - (-9.0)) < 1e-6 and abs(lat - 0.0) < 1e-6
    # Regression test for PROJCS embedding nested GEOGCS["WGS 84"...AUTHORITY["EPSG","4326"]]
    wkt = 'PROJCS["WGS 84 / UTM zone 29N",GEOGCS["WGS 84",AUTHORITY["EPSG","4326"]],AUTHORITY["EPSG","32629"]]'
    assert detect_crs_from_prj(wkt) == "EPSG:32629"


def test_scale_bridge_analytical_square_and_hole():
    """Analytical square 400x400 m with 200x200 m hole => net area = 120,000 m^2 = 12.0 ha."""
    outer = close_ring([(-200.0, -200.0), (200.0, -200.0), (200.0, 200.0), (-200.0, 200.0)])
    hole = close_ring([(-100.0, -100.0), (-100.0, 100.0), (100.0, 100.0), (100.0, -100.0)])
    polys = [(outer, [hole])]
    area, cent, bbox = multipolygon_area_and_centroid(polys)
    assert abs(area - 120_000.0) < 1e-3
    assert bbox == (-200.0, -200.0, 200.0, 200.0)

    x_edges = np.linspace(-500.0, 500.0, 11)  # 100 m cells
    y_edges = np.linspace(500.0, -500.0, 11)  # row 0 = North!
    frac = rasterize_polygon_fraction(polys, x_edges, y_edges, sub_n=5)
    assert abs(float(frac.sum()) * 10_000.0 - 120_000.0) < 1e-3

    # Perfect prediction == frac => IoU=1.0, Dice=1.0, area_rel_error=0.0
    ev_m = evaluate_grid_against_native_polygon(frac, polys, x_edges, y_edges, cell_m=100.0, sub_n=5)
    assert abs(ev_m["soft_iou"] - 1.0) < 1e-4
    assert abs(ev_m["binary_iou_05"] - 1.0) < 1e-4
    assert abs(ev_m["area_rel_error"]) < 1e-4
    assert abs(ev_m["rasterization_area_diff_pct"]) < 0.05


def test_interval_censored_arrival_score():
    prev = np.zeros((4, 4), dtype=np.float32)
    curr = np.zeros((4, 4), dtype=np.float32)
    curr[1:3, 1:3] = 1.0
    arr_mem = np.full((10, 4, 4), 500.0, dtype=np.float32)
    arr_mem[:8, 1:3, 1:3] = 90.0  # 8/10 inside (60, 120]
    arr_mem[8:, 1:3, 1:3] = 150.0
    sc = interval_censored_arrival_score(arr_mem, prev, curr, 60.0, 120.0)
    assert sc["n_ring_cells"] == 4 and sc["has_lower_bound"] is True
    assert abs(sc["mean_prob_in_interval"] - 0.8) < 1e-4
    assert abs(sc["interval_brier"] - 0.04) < 1e-4


def test_contract_validation_and_leakage_guards():
    sq = close_ring([(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)])
    geom = RealPolygonGeometry("Polygon", [(sq, [])], (0, 0, 100, 100), 10000.0, 10000.0, (50, 50), (-8.0, 40.0))
    bad_ts = RealProgressionObservation(
        event_id="E1", dataset_id="PT", geographic_region="Portugal", native_crs="EPSG:3763",
        native_spatial_scale="L1", observation_time="2020-08-01T12:00:00",
        availability_time="2020-08-01T10:00:00",  # INVALID: avail < obs!
        source_time_uncertainty=60.0, geometry=geom, observation_type="progression_polygon",
        quality_flag="reconstructed", evidence_provenance="RECONSTRUCTED",
        derivation_method="test", confidence=None, source_feature_id="F1",
        timing=IntervalCensoredTiming("2020-08-01T15:00:00", "2020-08-01T12:00:00"),  # INVALID: first < last!
    )
    errs = validate_real_observation(bad_ts)
    assert any("availability_time < observation_time" in e for e in errs)
    assert any("first_known_burned < last_known_unburned" in e for e in errs)

    bad_inst = RealProgressionObservation(
        event_id="E1", dataset_id="PT", geographic_region="Portugal", native_crs="EPSG:3763",
        native_spatial_scale="N/A", observation_time=None, availability_time=None, source_time_uncertainty=None,
        geometry=None, observation_type="text", quality_flag="low", evidence_provenance="INSTRUCTIONAL TEXT",
        derivation_method="llm", confidence=None, source_feature_id="F2",
    )
    assert any("instructional text" in e for e in validate_real_observation(bad_inst))

    # Duplicate event + split leakage checks
    e_a = RealWildfireEvent("E1", "PT", "Portugal", "EPSG:3763", "A", None, None, "unknown", 2020, split="train")
    e_b = RealWildfireEvent("E1", "PT", "Portugal", "EPSG:3763", "A", None, None, "unknown", 2020, split="eval")
    assert any("Duplicate event" in e for e in validate_real_events([e_a, e_b]))
    with pytest.raises(ValueError, match="Event leakage"):
        assert_event_disjoint_splits([e_a, e_b])


def test_group_shp_rings_handles_hole():
    cw_outer = [(0, 0), (0, 10), (10, 10), (10, 0), (0, 0)]  # negative signed area (ESRI outer)
    ccw_hole = [(2, 2), (8, 2), (8, 8), (2, 8), (2, 2)]      # positive signed area (ESRI hole)
    assert ring_signed_area(cw_outer) < 0 and ring_signed_area(ccw_hole) > 0
    grouped = group_shp_rings([cw_outer, ccw_hole])
    assert len(grouped) == 1 and len(grouped[0][1]) == 1
    area, _, _ = multipolygon_area_and_centroid(grouped)
    assert abs(area - 64.0) < 1e-6


def test_local_metric_tangent_plane():
    ex, ny = wgs84_to_local_m(-8.0, 40.01, -8.0, 40.0)
    assert abs(ex) < 1e-6 and 1100.0 < ny < 1120.0


def test_inverse_crime_oof_generator_hides_perturbation():
    ev_oof, spec = generate_oof_perturbed_event("OOF_TEST", "R1_grass_windy", 777111, "spotting_enabled_hidden")
    assert spec["hidden_from_forecaster"] is True
    assert ev_oof.split == "oof_stress"
    assert ev_oof.truth_state_t is not None and ev_oof.truth_state_t.shape == (32, 32, 32)
    assert len(ev_oof.packets) > 100
