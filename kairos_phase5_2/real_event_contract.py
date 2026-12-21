"""Unified Real-Event Progression Contract (Phase 5.2).

Extends Phase 5 without breaking `THE BLACKOUT` or `CONTRACT_v0.1` compatibility.
Enforces:
  - Explicit 6-class provenance typing:
      OBSERVED | RECONSTRUCTED | DERIVED | FORECAST | SIMULATED | INSTRUCTIONAL TEXT
  - Native CRS & spatial scale preservation (never forces external polygons onto 100 m!)
  - Interval-censored progression timing (NEVER fabricates last_known_unburned if absent!)
  - Strict validation of timestamp order, geometry validity, duplicates, and event isolation.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Literal

ObservationProvenance = Literal[
    "OBSERVED",
    "RECONSTRUCTED",
    "DERIVED",
    "FORECAST",
    "SIMULATED",
    "INSTRUCTIONAL TEXT",
]

VALID_PROVENANCE_TYPES: frozenset[str] = frozenset({
    "OBSERVED",
    "RECONSTRUCTED",
    "DERIVED",
    "FORECAST",
    "SIMULATED",
    "INSTRUCTIONAL TEXT",
})


@dataclass
class RealPolygonGeometry:
    """Multi-polygon geometry stored in native CRS coordinates (no resampling loss!).

    Each polygon is `(outer_ring, [hole_ring_1, ...])` where each ring is a list of `(x, y)` floats.
    """
    geom_type: str  # "Polygon" | "MultiPolygon" | "Point" | "LineString"
    polygons: list[tuple[list[tuple[float, float]], list[list[tuple[float, float]]]]] = field(default_factory=list)
    bbox: tuple[float, float, float, float] | None = None  # (xmin, ymin, xmax, ymax)
    area_native: float = 0.0  # in native CRS squared units (m^2 if projected, deg^2 if 4326)
    area_m2: float = 0.0      # metric area (always computed in local equal-area/projected m^2!)
    centroid_native: tuple[float, float] | None = None
    centroid_wgs84: tuple[float, float] | None = None  # (lon, lat)


@dataclass
class IntervalCensoredTiming:
    """Interval-censored burn-timing semantics (NEVER invents missing bounds!)."""
    last_known_unburned_utc: str | None = None   # None when dataset provides no prior clear pass!
    first_known_burned_utc: str | None = None    # First overpass / reconstruction showing burned
    source_estimated_time_utc: str | None = None # Source-reported timestamp (e.g., TimeSpan end / L1 dt)
    timing_uncertainty_min: float | None = None  # Half-width or explicit span duration if known
    interval_duration_min: float | None = None   # first_burned - last_unburned (ONLY if both exist!)
    timing_basis: str = "unspecified"


@dataclass
class RealProgressionObservation:
    """One canonical external wildfire observation/perimeter/descriptor record."""
    event_id: str
    dataset_id: str
    geographic_region: str
    native_crs: str
    native_spatial_scale: str                    # e.g. "VIIRS 375 m overpass polygon" or "L1 reconstructed polygon"
    observation_time: str | None                 # ISO-8601 UTC string when observed/reconstructed
    availability_time: str | None                # ISO-8601 UTC when available for forecasting (>= obs_time)
    source_time_uncertainty: float | None        # minutes (None if unstated)
    geometry: RealPolygonGeometry | None
    observation_type: str                        # e.g. "progression_polygon" | "final_perimeter" | "behaviour_descriptor"
    quality_flag: str                            # e.g. "high" | "medium" | "low" | "unknown" | "reconstructed"
    evidence_provenance: ObservationProvenance
    derivation_method: str
    confidence: float | None                     # [0, 1] ONLY if source provides numeric confidence; else None!
    source_feature_id: str
    timing: IntervalCensoredTiming = field(default_factory=IntervalCensoredTiming)
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class RealWildfireEvent:
    """Event-level container keeping ALL progression records of a single fire together (zero leakage!)."""
    event_id: str
    dataset_id: str
    geographic_region: str
    native_crs: str
    fire_name: str | None
    ignition_utc: str | None
    ignition_wgs84: tuple[float, float] | None  # (lon, lat) ONLY if supplied or explicitly derived
    ignition_basis: str                         # "source_reported" | "earliest_centroid_proxy" | "unknown"
    year: int | None
    observations: list[RealProgressionObservation] = field(default_factory=list)
    descriptors: list[dict[str, Any]] = field(default_factory=list)  # L2/L3 derived descriptors (kept separate!)
    split: str = "unassigned"  # "train" | "cal" | "eval" | "external_region_test"
    meta: dict[str, Any] = field(default_factory=dict)


def parse_iso_utc(ts: str | None) -> datetime | None:
    if ts is None:
        return None
    s = str(ts).strip()
    if not s:
        return None
    # Handle common variants ("Z", space separator, slash date)
    s = s.replace("Z", "+00:00").replace("/", "-")
    if " " in s and "T" not in s:
        s = s.replace(" ", "T", 1)
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d", "%Y%m%d%H%M", "%Y%m%d"):
            try:
                return datetime.strptime(s.split("+")[0], fmt)
            except ValueError:
                continue
        return None


def validate_real_observation(obs: RealProgressionObservation) -> list[str]:
    errs: list[str] = []
    if not obs.event_id or not str(obs.event_id).strip():
        errs.append("Missing event_id")
    if not obs.dataset_id:
        errs.append("Missing dataset_id")
    if not obs.native_crs:
        errs.append(f"{obs.event_id}/{obs.source_feature_id}: missing native_crs")
    if obs.evidence_provenance not in VALID_PROVENANCE_TYPES:
        errs.append(f"{obs.event_id}/{obs.source_feature_id}: invalid provenance {obs.evidence_provenance!r}")
    if obs.evidence_provenance == "INSTRUCTIONAL TEXT":
        errs.append(f"{obs.event_id}/{obs.source_feature_id}: instructional text cannot be a real observation")
    if obs.confidence is not None and not (0.0 <= obs.confidence <= 1.0 and math.isfinite(obs.confidence)):
        errs.append(f"{obs.event_id}/{obs.source_feature_id}: invalid confidence {obs.confidence}")
    if obs.source_time_uncertainty is not None and (not math.isfinite(obs.source_time_uncertainty) or obs.source_time_uncertainty < 0.0):
        errs.append(f"{obs.event_id}/{obs.source_feature_id}: invalid source_time_uncertainty")

    t_obs = parse_iso_utc(obs.observation_time)
    t_avail = parse_iso_utc(obs.availability_time)
    if obs.observation_time is not None and t_obs is None:
        errs.append(f"{obs.event_id}/{obs.source_feature_id}: unparseable observation_time={obs.observation_time!r}")
    if obs.availability_time is not None and t_avail is None:
        errs.append(f"{obs.event_id}/{obs.source_feature_id}: unparseable availability_time={obs.availability_time!r}")
    if t_obs is not None and t_avail is not None:
        if t_avail.replace(tzinfo=None) < t_obs.replace(tzinfo=None):
            errs.append(f"{obs.event_id}/{obs.source_feature_id}: availability_time < observation_time")

    t_lo = parse_iso_utc(obs.timing.last_known_unburned_utc)
    t_hi = parse_iso_utc(obs.timing.first_known_burned_utc)
    if t_lo is not None and t_hi is not None:
        if t_hi.replace(tzinfo=None) < t_lo.replace(tzinfo=None):
            errs.append(f"{obs.event_id}/{obs.source_feature_id}: first_known_burned < last_known_unburned")

    if obs.observation_type in ("progression_polygon", "final_perimeter"):
        if obs.geometry is None or not obs.geometry.polygons:
            errs.append(f"{obs.event_id}/{obs.source_feature_id}: missing polygon geometry")
        else:
            for pi, (outer, _) in enumerate(obs.geometry.polygons):
                if len(outer) < 4:
                    errs.append(f"{obs.event_id}/{obs.source_feature_id}: polygon[{pi}] has <4 vertices")
                elif any(not (math.isfinite(x) and math.isfinite(y)) for x, y in outer):
                    errs.append(f"{obs.event_id}/{obs.source_feature_id}: polygon[{pi}] has non-finite coords")
            if obs.geometry.area_m2 < 0.0 or not math.isfinite(obs.geometry.area_m2):
                errs.append(f"{obs.event_id}/{obs.source_feature_id}: invalid area_m2={obs.geometry.area_m2}")
    return errs


def validate_real_events(events: list[RealWildfireEvent]) -> list[str]:
    errs: list[str] = []
    seen_keys: set[tuple[str, str]] = set()
    for ev in events:
        key = (ev.dataset_id, ev.event_id)
        if key in seen_keys:
            errs.append(f"Duplicate event: {key}")
        seen_keys.add(key)
        seen_feats: set[str] = set()
        for obs in ev.observations:
            if obs.event_id != ev.event_id:
                errs.append(f"Event mismatch: obs.event_id={obs.event_id} inside ev.event_id={ev.event_id}")
            if obs.source_feature_id in seen_feats:
                errs.append(f"Duplicate feature_id {obs.source_feature_id} in event {ev.event_id}")
            seen_feats.add(obs.source_feature_id)
            errs.extend(validate_real_observation(obs))
    return errs


def assert_event_disjoint_splits(events: list[RealWildfireEvent]) -> None:
    """Guarantee zero event-ID overlap across partitions."""
    by_split: dict[str, set[tuple[str, str]]] = {}
    for ev in events:
        if ev.split == "unassigned":
            continue
        by_split.setdefault(ev.split, set()).add((ev.dataset_id, ev.event_id))
    names = sorted(by_split.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ov = by_split[names[i]] & by_split[names[j]]
            if ov:
                raise ValueError(f"Event leakage between {names[i]} and {names[j]}: {sorted(ov)[:5]}")


def obs_summary_dict(obs: RealProgressionObservation) -> dict[str, Any]:
    return {
        "event_id": obs.event_id,
        "dataset_id": obs.dataset_id,
        "geographic_region": obs.geographic_region,
        "native_crs": obs.native_crs,
        "native_spatial_scale": obs.native_spatial_scale,
        "observation_time": obs.observation_time,
        "availability_time": obs.availability_time,
        "source_time_uncertainty_min": obs.source_time_uncertainty,
        "observation_type": obs.observation_type,
        "quality_flag": obs.quality_flag,
        "evidence_provenance": obs.evidence_provenance,
        "derivation_method": obs.derivation_method,
        "confidence": obs.confidence,
        "source_feature_id": obs.source_feature_id,
        "area_m2": round(obs.geometry.area_m2, 1) if obs.geometry else 0.0,
        "centroid_wgs84": [round(x, 6) for x in obs.geometry.centroid_wgs84] if (obs.geometry and obs.geometry.centroid_wgs84) else None,
        "timing": asdict(obs.timing),
        "attributes": obs.attributes,
    }
